"""Run the frozen Fresh detector on a folder of photos, with optional YOLO labels."""

import argparse
import hashlib
import io
import json
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from fruit_data import write_json
from fruit_metrics import MIN_SCORE
from fruit_model_catalog import Variant
from fruit_server import CONFIDENCE, DENSE_LABEL, DENSE_MODEL, FRAME_SIZE, NAMES, Predictor, decode_photo


CONFIG = Path(__file__).with_name("submission.json")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def detected_objects(predictor, variant, frame, confidence):
    _, masks, boxes = predictor.infer(frame, variant, confidence=confidence)
    return sorted([*masks, *(item for item in boxes if not item.area)], key=lambda item: -item.score)


def detection_rows(objects, image_id, original_size, frame_size, category_ids):
    scale_x, scale_y = (original / resized for original, resized in zip(original_size, frame_size, strict=True))
    rows = []
    for item in objects:
        x1, y1, x2, y2 = item.display_box
        rows.append({
            "image_id": image_id,
            "category_id": category_ids[NAMES[item.class_id]],
            "bbox": [x1 * scale_x, y1 * scale_y, (x2 - x1) * scale_x, (y2 - y1) * scale_y],
            "score": item.score,
        })
    return rows


def label_boxes(path, width, height, class_names, category_ids):
    boxes = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        raw_class, *values = line.split()
        try:
            name = class_names[int(raw_class)]
            coordinates = np.asarray(values, dtype=float)
            if not np.isfinite(coordinates).all():
                raise ValueError
            if len(coordinates) == 4:
                x, y, w, h = coordinates
                x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
            elif len(coordinates) >= 6 and len(coordinates) % 2 == 0:
                points = coordinates.reshape(-1, 2)
                x1, y1 = points.min(axis=0)
                x2, y2 = points.max(axis=0)
            else:
                raise ValueError
        except (ValueError, KeyError) as error:
            raise ValueError(f"Некорректная YOLO-разметка в {path}, строка {number}.") from error
        if name not in category_ids:
            continue
        x1, y1, x2, y2 = np.clip([x1, y1, x2, y2], 0, 1) * [width, height, width, height]
        if x2 > x1 and y2 > y1:
            boxes.append((category_ids[name], [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]))
    return boxes


def coco_eval(dataset, rows):
    with redirect_stdout(io.StringIO()):
        ground_truth = COCO()
        ground_truth.dataset = {"info": {}, **dataset}
        ground_truth.createIndex()
        if rows:
            predictions = ground_truth.loadRes([row.copy() for row in rows])
        else:
            predictions = COCO()
            predictions.dataset = {**ground_truth.dataset, "annotations": []}
            predictions.createIndex()
        evaluation = COCOeval(ground_truth, predictions, "bbox")
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    return evaluation


def summarize(dataset, candidates, working, iou):
    ranked = coco_eval(dataset, candidates)
    matched = coco_eval(dataset, working)
    iou_index = int(np.flatnonzero(np.isclose(matched.params.iouThrs, iou))[0])
    counts = {category["id"]: Counter() for category in dataset["categories"]}
    for item in matched.evalImgs:
        if item is None or item["aRng"] != matched.params.areaRng[0]:
            continue
        valid = ~item["dtIgnore"][iou_index]
        tp = int(np.count_nonzero(valid & (item["dtMatches"][iou_index] > 0)))
        counts[item["category_id"]].update({
            "tp": tp,
            "fp": int(np.count_nonzero(valid)) - tp,
            "fn": int(np.count_nonzero(~item["gtIgnore"].astype(bool))) - tp,
        })

    expected = Counter((item["image_id"], item["category_id"]) for item in dataset["annotations"])
    predicted = Counter((item["image_id"], item["category_id"]) for item in working)
    image_ids = [item["id"] for item in dataset["images"]]
    categories = [item["id"] for item in dataset["categories"]]
    per_class = {}
    for category in dataset["categories"]:
        key = category["id"]
        tp, fp, fn = (counts[key][name] for name in ("tp", "fp", "fn"))
        per_class[category["name"]] = {
            "objects": tp + fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
            "count_mae": sum(abs(predicted[i, key] - expected[i, key]) for i in image_ids) / len(image_ids),
        }

    errors = []
    for image in dataset["images"]:
        image_id = image["id"]
        target = sum(expected[image_id, key] for key in categories)
        actual = sum(predicted[image_id, key] for key in categories)
        errors.append({"file": image["file_name"], "expected": target, "predicted": actual, "absolute_error": abs(target - actual)})
    return {
        "photos": len(image_ids),
        "negative_photos": sum(row["expected"] == 0 for row in errors),
        "mAP50": float(ranked.stats[1]) if ranked.stats[1] >= 0 else None,
        "mAP50_95": float(ranked.stats[0]) if ranked.stats[0] >= 0 else None,
        "macro_f1": sum(row["f1"] for row in per_class.values()) / len(categories),
        "count_mae": sum(row["absolute_error"] for row in errors) / len(image_ids),
        "per_class": per_class,
        "largest_count_errors": sorted(errors, key=lambda row: -row["absolute_error"])[:5],
    }


def run(args):
    settings = json.loads(CONFIG.read_text())
    with args.weights.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if (digest != settings["sha256"] or settings["confidence"] != CONFIDENCE
            or settings["max_side"] != FRAME_SIZE or set(settings["classes"]) != set(NAMES)):
        raise ValueError("Веса или настройки отличаются от зафиксированной конфигурации сдачи.")
    category_ids = {name: index for index, name in enumerate(settings["classes"], start=1)}
    categories = [{"id": index, "name": name} for name, index in category_ids.items()]
    confidence = settings["confidence"]
    paths = sorted(path for path in args.images.rglob("*") if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f"В папке {args.images} нет фото.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.labels:
        names = yaml.safe_load(args.data_yaml.read_text(encoding="utf-8"))["names"]
        indexed_names = names.items() if isinstance(names, dict) else enumerate(names)
        class_names = {int(index): name.strip().casefold() for index, name in indexed_names}
        if not category_ids.keys() <= set(class_names.values()):
            raise ValueError("В data.yaml должны быть все четыре зачётных класса.")

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    variant = Variant("medium-new", DENSE_LABEL, "Веса сдачи", DENSE_MODEL, args.weights)
    predictor = Predictor(args.device, None, media_variant=variant)
    images, annotations, working, ranked, durations = [], [], [], [], []
    for image_id, path in enumerate(paths, start=1):
        started = perf_counter()
        relative = path.relative_to(args.images)
        with Image.open(path) as photo:
            width, height = photo.size
            if photo.getexif().get(274) in (5, 6, 7, 8):
                width, height = height, width
        frame = decode_photo(path.read_bytes())
        resized = (frame.shape[1], frame.shape[0])
        visible = detected_objects(predictor, variant, frame, confidence)
        rows = detection_rows(visible, image_id, (width, height), resized, category_ids)
        working.extend(rows)
        durations.append((perf_counter() - started) * 1000)
        images.append({"id": image_id, "file_name": relative.as_posix(), "width": width, "height": height})
        if args.labels:
            reference = args.labels / relative.with_suffix(".txt")
            for class_id, bbox in label_boxes(reference, width, height, class_names, category_ids):
                annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": class_id,
                                    "bbox": bbox, "area": bbox[2] * bbox[3], "iscrowd": 0})
            candidates = detected_objects(predictor, variant, frame, MIN_SCORE)
            ranked.extend(detection_rows(candidates, image_id, (width, height), resized, category_ids))
        if image_id % 50 == 0 or image_id == len(paths):
            print(f"{args.dataset} · {image_id}/{len(paths)} фото", flush=True)

    device = torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else "CPU"
    context = {"dataset": args.dataset, "settings": settings, "device": device, "median_ms_per_photo": median(durations)}
    write_json(args.output / "predictions.json", {**context, "images": images, "categories": categories, "detections": working})
    if args.labels:
        dataset = {"images": images, "categories": categories, "annotations": annotations}
        write_json(args.output / "metrics.json", {**context, **summarize(dataset, ranked, working, settings["working_iou"])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, help="Параллельная папка YOLO .txt, включая пустые файлы для негативов")
    parser.add_argument("--data-yaml", type=Path, help="Порядок классов разметки YOLO")
    parser.add_argument("--dataset", required=True, help="Имя выборки для отчёта")
    parser.add_argument("--weights", type=Path, default=CONFIG.parent / "weights/fresh-medium.pth")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.labels) != bool(args.data_yaml):
        parser.error("--labels и --data-yaml указываются вместе.")
    run(args)

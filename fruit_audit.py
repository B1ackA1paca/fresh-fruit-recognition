"""Проверка сегментационной разметки по сохранённой RF-DETR-Seg Nano."""

import csv
import fcntl
import io
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import cv2
import numpy as np
import yaml
from pycocotools import mask as coco_mask
from scipy.optimize import linear_sum_assignment

from benchmark_noise import Prediction, encode_mask
from download_open_images import FOUR_CLASSES, file_stamp, write_atomic
from fruit_data import existing_stamp, fingerprint, read_json, read_samples, write_json
from fruit_metrics import Segmenter, annotate, read_frame
from fruit_progress import report
from fruit_training import MODELS


MODEL = "RF-DETR-Seg-N"
NAMES = list(FOUR_CLASSES.values())
SPLITS = ("train", "val")
AUDIT_VERSION = 2
CSV_COLUMNS = (
    "photo", "split", "mask_loss", "review", "gt", "pred", "matches_50", "missed", "extra",
    "label_classes", "pred_classes", "max_confidence", "other_classes", "background_confidence",
    "unexplained_confidence", "other_class_matches", "issue", "label",
)
CURATION_COLUMNS = (
    "photo", "split", "label", "action", "reason",
    "other_classes", "background_confidence", "unexplained_confidence",
)


def completed_rf_checkpoint(runs, model):
    markers = sorted(
        (runs / "four" / model).glob("aug-*/completed.json"),
        key=lambda marker: marker.stat().st_mtime_ns, reverse=True,
    )
    for marker in markers:
        info = read_json(marker, {})
        weights = marker.parent / "fit/checkpoint_best_total.pth"
        stamp = existing_stamp(weights)
        if stamp is not None and info.get("best") == "fit/checkpoint_best_total.pth" and stamp == info.get("stamp"):
            return weights
    raise FileNotFoundError(f"Не найден готовый чекпоинт {model} для four.")


def nano_checkpoint(runs):
    try:
        return completed_rf_checkpoint(runs, MODEL)
    except FileNotFoundError:
        raise FileNotFoundError(
            "Не найден готовый чекпоинт дообученной Nano для four. Укажи AUDIT_CHECKPOINT."
        ) from None


def source_photos(root, splits=SPLITS):
    config = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    names = config["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    mapping = {int(category): NAMES.index(name.casefold()) for category, name in names.items()}
    if sorted(mapping.values()) != list(range(len(NAMES))):
        raise ValueError("Разметка должна содержать apple, banana, orange и pear.")
    photos = []
    for split in splits:
        image_dir = root / "images" / split
        images = sorted(
            path for path in image_dir.rglob("*")
            if path.suffix.casefold() in {".jpg", ".jpeg", ".png", ".webp"} and path.is_file()
        )
        if not images:
            raise ValueError(f"В {image_dir} нет фото.")
        for image in images:
            label = root / "labels" / split / image.relative_to(image_dir).with_suffix(".txt")
            photos.append((split, image, label))
    return config, mapping, photos


def training_references(view, full_view, splits):
    """Find other-class polygons on the same photos in a prepared full-class view."""
    names = yaml.safe_load((full_view / "data.yaml").read_text(encoding="utf-8"))["names"]
    references = {}
    for split, image, _ in source_photos(view, splits)[2]:
        relative = image.relative_to(view)
        full_image = full_view / relative
        clean_image = view.parent / "clean" / relative
        if not full_image.is_file() or full_image.resolve() != clean_image.resolve():
            continue
        label = full_view / "labels" / split / image.with_suffix(".txt").name
        objects = []
        for line in label.read_text(encoding="utf-8").splitlines():
            if line.strip():
                category, *coords = line.split()
                name = names[int(category)]
                if name not in NAMES:
                    objects.append({"class": name, "polygon": list(map(float, coords))})
        if objects:
            references[relative.as_posix()] = {"objects": objects, "stamp": file_stamp(label)}
    return references


def polygon_object(class_id, coordinates, shape):
    height, width = shape[:2]
    points = np.asarray(coordinates, dtype=np.float64).reshape(-1, 2)
    if len(points) < 3 or not np.isfinite(points).all() or np.any((points < 0) | (points > 1)):
        raise ValueError("Некорректный полигон.")
    rle = coco_mask.frPyObjects([(points * [width, height]).ravel().tolist()], height, width)[0]
    if not coco_mask.area(rle):
        raise ValueError("Пустая маска.")
    box = coco_mask.toBbox(rle)
    box[2:] += box[:2]
    return Prediction(class_id, 1.0, box, coco_mask.decode(rle))


def read_polygons(path, mapping, shape):
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return [], "Файл разметки отсутствует или не читается."
    objects, issues = [], []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            category, *coords = line.split()
            objects.append(polygon_object(mapping[int(category)], coords, shape))
        except (ValueError, KeyError):
            issues.append(number)
    issue = f"Некорректные полигоны в строках {', '.join(map(str, issues[:8]))}" if issues else ""
    if len(issues) > 8:
        issue += f" и ещё в {len(issues) - 8}"
    return objects, issue


def background_objects(annotations, shape):
    height, width = shape[:2]
    objects, names = [], []
    for annotation in annotations:
        name = annotation["class"]
        if name in NAMES:
            continue
        if annotation.get("polygon"):
            try:
                objects.append(polygon_object(len(names), annotation["polygon"], shape))
            except ValueError:
                pass
            else:
                names.append(name)
                continue
        box = np.asarray(annotation.get("box"), dtype=np.float64)
        if box.shape == (4,) and np.isfinite(box).all() and np.all(box[2:] > box[:2]):
            box = np.clip(box, 0, 1) * [width, height, width, height]
            if np.all(box[2:] > box[:2]):
                objects.append(Prediction(len(names), 1.0, box, np.zeros((height, width), dtype=bool)))
                names.append(f"{name} (box)")
    return objects, names


def background_confidences(predicted, background, shape):
    if not predicted:
        return 0.0, 0.0
    polygons = np.zeros(shape[:2], dtype=bool)
    boxes = []
    for obj in background:
        if np.any(obj.mask):
            polygons |= obj.mask.astype(bool)
        else:
            boxes.append([*obj.box[:2], *(obj.box[2:] - obj.box[:2])])
    matched, unexplained = 0.0, 0.0
    for pred in predicted:
        area = np.count_nonzero(pred.mask)
        overlaps_polygon = area > 0 and np.count_nonzero(polygons & pred.mask.astype(bool)) >= 0.5 * area
        overlaps_box = boxes and np.any(coco_mask.iou(
            [[*map(float, pred.box[:2]), *map(float, pred.box[2:] - pred.box[:2])]], boxes, [0] * len(boxes),
        ) >= 0.5)
        if overlaps_polygon or overlaps_box:
            matched = max(matched, pred.score)
        else:
            unexplained = max(unexplained, pred.score)
    return matched, unexplained


def mask_disagreement(ground_truth, predicted):
    """Compare masks with one-to-one, same-class matching."""
    ious = np.empty(0)
    rows, cols = (), ()
    if ground_truth and predicted:
        overlaps = coco_mask.iou(
            [encode_mask(obj.mask) for obj in ground_truth],
            [encode_mask(obj.mask) for obj in predicted],
            [0] * len(predicted),
        )
        overlaps *= np.equal.outer([obj.class_id for obj in ground_truth], [obj.class_id for obj in predicted])
        rows, cols = linear_sum_assignment(overlaps, maximize=True)
        ious = overlaps[rows, cols]
    total = len(ground_truth) + len(predicted)
    loss = float(np.clip(1 - 2 * ious.sum() / total, 0, 1)) if total else 0.0
    gt = Counter(obj.class_id for obj in ground_truth)
    pred = Counter(obj.class_id for obj in predicted)
    matches = Counter(ground_truth[index].class_id for index, iou in zip(rows, ious) if iou >= 0.5)
    counts = {NAMES[category]: [gt[category], pred[category], matches[category]] for category in gt.keys() | pred.keys()}
    matched_predictions = {index for index, iou in zip(cols, ious) if iou >= 0.5}
    return loss, counts, matched_predictions


def other_class_matches(predicted, known, names):
    if not predicted or not known:
        return []
    overlaps = coco_mask.iou(
        [encode_mask(obj.mask) for obj in predicted], [encode_mask(obj.mask) for obj in known], [0] * len(known),
    )
    rows, cols = linear_sum_assignment(overlaps, maximize=True)
    return [
        {
            "label": names[known[col].class_id], "prediction": NAMES[predicted[row].class_id],
            "confidence": predicted[row].score, "iou": float(overlaps[row, col]),
        }
        for row, col in zip(rows, cols) if overlaps[row, col] >= 0.5
    ]


def save_preview(destination, image, objects, names, *, show_scores):
    overlay = annotate(image, objects, names, show_scores=show_scores)
    ok, jpeg = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError(f"Не удалось сохранить превью {destination}")
    write_atomic(destination, jpeg.tobytes())


def review_photo(root, output, photo, mapping, segmenter, confidence, threshold, frame_size, manifest):
    split, path, label = photo
    relative = path.relative_to(root).as_posix()
    row = dict(photo=relative, split=split, label=label.relative_to(root).as_posix())
    try:
        frame = read_frame(path, frame_size)
    except (ValueError, cv2.error):
        return {**row, "issue": "Фото не читается.", "review": True}

    gt, issue = read_polygons(label, mapping, frame.shape)
    predicted = segmenter.predict(frame, threshold=confidence)
    loss, counts, matched_predictions = mask_disagreement(gt, predicted) if not issue else (None, {}, set())
    matched = len(matched_predictions) if not issue else None
    annotations = manifest.get(relative, {}).get("objects", ())
    known, known_names = background_objects(annotations, frame.shape)
    reference_counts = Counter(obj["class"] for obj in annotations if obj["class"] not in NAMES)
    confusions = []
    if not gt and not issue:
        background, unexplained = background_confidences(predicted, known, frame.shape)
        row.update(background_confidence=background, unexplained_confidence=unexplained)
    elif known and not issue:
        extras = [prediction for index, prediction in enumerate(predicted) if index not in matched_predictions]
        confusions = other_class_matches(extras, known, known_names)
    flagged = bool(issue) or loss > threshold or bool(confusions)
    row.update(
        mask_loss=loss, gt=len(gt), pred=len(predicted), matches_50=matched,
        missed=len(gt) - matched if matched is not None else None,
        extra=len(predicted) - matched if matched is not None else None,
        label_classes=", ".join(sorted({NAMES[obj.class_id] for obj in gt})),
        pred_classes=", ".join(sorted({NAMES[obj.class_id] for obj in predicted})),
        class_counts=counts, max_confidence=max((obj.score for obj in predicted), default=0.0),
        other_classes=", ".join(sorted(reference_counts)), reference_counts=dict(reference_counts),
        other_class_matches=confusions, issue=issue, review=flagged,
    )
    if flagged:
        preview = f"previews/{fingerprint(relative)}"
        row["overlays"] = [f"{preview}-label.jpg", f"{preview}-nano.jpg"]
        additional = [Prediction(len(NAMES) + obj.class_id, obj.score, obj.box, obj.mask) for obj in known]
        save_preview(
            output / row["overlays"][0], frame, gt + additional, NAMES + known_names, show_scores=False,
        )
        save_preview(output / row["overlays"][1], frame, predicted, NAMES, show_scores=True)
    return row


def curation_decision(row, manual, confidence):
    if row["issue"]:
        return "drop", "file_error"
    if manual:
        return manual, "manual"
    if row["gt"]:
        return "keep", "labeled"
    if confidence is not None:
        if row.get("unexplained_confidence", 0) >= confidence:
            return ("drop", "unexplained") if row["split"] == "train" else ("keep", "review_val")
        if row.get("background_confidence", 0) >= confidence:
            return "keep", "hard_negative"
    return "keep", "background"


def reference_metrics(rows):
    support, photos, predictions = Counter(), Counter(), Counter()
    for row in rows:
        if row["issue"]:
            continue
        split = row["split"]
        for name, count in row.get("reference_counts", {}).items():
            support[split, name] += count
            photos[split, name] += 1
        for match in row.get("other_class_matches", ()):
            predictions[split, match["label"], match["prediction"]] += 1
    return [
        {
            "split": split, "name": name, "photos": photos[split, name], "objects": total,
            **{category: predictions[split, name, category] for category in NAMES},
        }
        for (split, name), total in sorted(support.items())
    ]


def save_report(output, root, rows, params):
    csv_file = io.StringIO(newline="")
    writer = csv.DictWriter(csv_file, CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    write_atomic(output / "scores.csv", csv_file.getvalue().encode("utf-8-sig"))

    review = []
    for row in rows:
        _, reason = curation_decision(row, None, params["drop_empty_confidence"])
        if row["review"] or reason == "unexplained":
            review.append({**row, "curation_reason": reason})
    review.sort(
        key=lambda row: (
            not bool(row["issue"]), row["curation_reason"] != "unexplained",
            -(row.get("mask_loss") or 0), -row.get("max_confidence", 0), row["photo"],
        ),
    )
    gallery = [
        {
            **row, "original_url": quote(os.path.relpath(root / row["photo"], output)),
            "label_url": quote(os.path.relpath(root / row["label"], output))
            if (root / row["label"]).is_file() else None,
        }
        for row in review
    ]
    counts = {}
    if all(row["issue"] or "class_counts" in row for row in rows):
        for row in rows:
            for name, values in row.get("class_counts", {}).items():
                aggregate = counts.setdefault((row["split"], name), [0, 0, 0])
                for index, value in enumerate(values):
                    aggregate[index] += value
    metrics = [
        {
            "split": split, "name": name, "gt": gt, "pred": pred, "matches": matches,
            "missed": gt - matches, "extra": pred - matches,
            "precision": matches / pred if pred else None, "recall": matches / gt if gt else None,
        }
        for (split, name), (gt, pred, matches) in sorted(counts.items())
    ]
    if metrics:
        table = io.StringIO(newline="")
        writer = csv.DictWriter(table, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
        write_atomic(output / "per_class.csv", table.getvalue().encode("utf-8-sig"))
    other_metrics = reference_metrics(rows) if params.get("splits") else []
    if other_metrics:
        table = io.StringIO(newline="")
        writer = csv.DictWriter(table, fieldnames=list(other_metrics[0]))
        writer.writeheader()
        writer.writerows(other_metrics)
        write_atomic(output / "other_classes.csv", table.getvalue().encode("utf-8-sig"))
    payload = json.dumps({
        **params, "total": len(rows), "review": gallery, "metrics": metrics, "other_metrics": other_metrics,
    }, ensure_ascii=False)
    template = Path(__file__).with_name("fruit_audit_gallery.html").read_text(encoding="utf-8")
    write_atomic(output / "index.html", template.replace("AUDIT_DATA_JSON", payload.replace("<", "\\u003c")).encode())


def audit_dataset(
    root, reports, weights, device, confidence=0.40, threshold=0.55, frame_size=768, progress=None,
    *, manifest_path=None, manifest=None, drop_empty_confidence=None, splits=SPLITS, title=None,
):
    if not 0 <= confidence <= 1 or not 0 <= threshold <= 1 or frame_size <= 0:
        raise ValueError("Пороги должны быть в диапазоне от 0 до 1, размер кадра положительным.")
    if drop_empty_confidence is not None and not 0 < drop_empty_confidence <= 1:
        raise ValueError("Порог автоисключения должен быть больше 0 и не выше 1.")
    _, mapping, photos = source_photos(root, splits)
    params = dict(
        version=AUDIT_VERSION, dataset=str(root), weights=str(weights), checkpoint=file_stamp(weights),
        device=device, confidence=confidence, threshold=threshold, frame_size=frame_size, mapping=mapping,
    )
    if splits != SPLITS:
        params["splits"] = splits
    output = reports / fingerprint(params)
    params["title"] = title or "Проверка разметки Kaggle"
    params["audit_id"] = output.name
    params["drop_empty_confidence"] = drop_empty_confidence
    manifest_stamp = file_stamp(manifest_path) if manifest_path is not None else None
    manifest = {} if manifest is None else manifest
    (output / "previews").mkdir(parents=True, exist_ok=True)
    state = output / "state.json"
    with (output / "audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache = read_json(state, {})
        kept, pending = {}, []
        for photo in photos:
            _, image, label = photo
            key = image.relative_to(root).as_posix()
            reference = manifest.get(key, {})
            reference_stamp = manifest_stamp if manifest_path is not None else reference.get("stamp")
            stamps = [file_stamp(image), existing_stamp(label), reference_stamp]
            previous = cache.get(key, {})
            cached_row = previous.get("row")
            if cached_row and stamps == previous.get("stamps") and all(
                (output / path).is_file() for path in cached_row.get("overlays", ())
            ):
                kept[key] = previous
            else:
                pending.append((key, photo, stamps))
        total = len(photos)
        cv2.setNumThreads(1)
        if pending:
            report(progress, "Nano · загрузка чекпоинта", len(kept), total, "фото")
            model = Segmenter(MODELS[MODEL], weights, NAMES, device)
            try:
                for index, (key, photo, stamps) in enumerate(pending, 1):
                    row = review_photo(root, output, photo, mapping, model, confidence, threshold, frame_size, manifest)
                    kept[key] = {"stamps": stamps, "row": row}
                    report(progress, "Nano · сравнение масок", len(kept), total, "фото")
                    if index % 32 == 0:
                        write_json(state, kept)
            finally:
                write_json(state, kept)
                del model
        rows = [data["row"] for _, data in sorted(kept.items())]
        save_report(output, root, rows, params)
        report(progress, "Nano · отчёт готов", total, total, "фото")
    return output, rows


def review_decisions(output, rows, review_csv, confidence):
    decisions = {}
    if review_csv is None:
        return decisions
    reviewable = {
        row["photo"] for row in rows
        if row["review"] or curation_decision(row, None, confidence)[1] == "unexplained"
    }
    with Path(review_csv).expanduser().open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["audit_id", "photo", "decision"]:
            raise ValueError("Выбери CSV с решениями из галереи этого аудита.")
        for decision in reader:
            name, action = decision["photo"], decision["decision"]
            if decision["audit_id"] != output.name or name not in reviewable or action not in {"keep", "drop"}:
                raise ValueError("CSV с решениями не совпадает с текущей галереей.")
            if name in decisions and decisions[name] != action:
                raise ValueError(f"В CSV есть противоречивые решения для {name}.")
            decisions[name] = action
    return decisions


def apply_review(root, output, rows, review_csv=None, *, drop_empty_confidence=None):
    """Build a YOLO-seg view using the automatic rule and any manual decisions."""
    decisions = review_decisions(output, rows, review_csv, drop_empty_confidence)
    config, _, _ = source_photos(root)
    plan = []
    for row in rows:
        action, reason = curation_decision(row, decisions.get(row["photo"]), drop_empty_confidence)
        plan.append({**row, "action": action, "reason": reason})
    kept = [row for row in plan if row["action"] == "keep"]
    if set(row["split"] for row in kept) != set(SPLITS):
        raise ValueError("После очистки в train и val должно остаться хотя бы по одному фото.")
    csv_file = io.StringIO(newline="")
    writer = csv.DictWriter(csv_file, CURATION_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(plan)
    curation = csv_file.getvalue().encode("utf-8-sig")
    revision = [(row["photo"], file_stamp(root / row["photo"]), file_stamp(root / row["label"])) for row in kept]
    target = output / f"cleaned-{fingerprint([revision, csv_file.getvalue()])}"
    with (output / "curation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.is_dir():
            with TemporaryDirectory(dir=output) as temp:
                staging = Path(temp) / "dataset"
                for row in kept:
                    for name in ("photo", "label"):
                        source = root / row[name]
                        destination = staging / row[name]
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        if name == "photo":
                            destination.symlink_to(source)
                        else:
                            shutil.copyfile(source, destination)
                clean_config = {"path": str(target), "train": "images/train", "val": "images/val", "names": config["names"]}
                write_atomic(staging / "data.yaml", yaml.safe_dump(clean_config, sort_keys=False).encode())
                write_atomic(staging / "curation.csv", curation)
                staging.rename(target)
        write_atomic(output / "curation.csv", curation)
    return target / "data.yaml"


def curated_train_samples(data_yaml, manifest, existing_open_images):
    """Use labeled images and reviewed hard negatives from the curated Kaggle train."""
    root = data_yaml.parent
    names = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["names"]
    receipts = {}
    with (root / "curation.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["split"] != "train" or row["action"] != "keep" or row["reason"] not in {
                "labeled", "hard_negative", "manual",
            }:
                continue
            provenance = manifest[row["photo"]]
            if provenance["source"] == "open_images" and provenance["original_id"] in existing_open_images:
                continue
            image, label = root / row["photo"], root / row["label"]
            receipts[image.stem] = [file_stamp(image), file_stamp(label)]
    return read_samples("kaggle", root / "images/train", root / "labels/train", names, receipts)

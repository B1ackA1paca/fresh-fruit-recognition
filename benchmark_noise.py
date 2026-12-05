#!/usr/bin/env python3
"""Compare fruit instance segmentation on paired original and degraded photos.

Scoring uses pycocotools. Grounded SAM uses Transformers; RF-DETR uses rfdetr.
"""

import argparse
import csv
import io
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import torch
import yaml
from pycocotools import mask as coco_mask
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


ROOT = Path(__file__).resolve().parent
SPLIT_FILE = ROOT / "open_images_fruits" / "dataset_train_val_test.yaml"
RESULTS_FILE = ROOT / "runs" / "noise_benchmark" / "metrics.csv"
WEIGHTS = {
    "yolo-standard": ROOT / "runs/segment/fruits_yolo26s_local_val/weights/best.pt",
    "yolo-mild": ROOT / "runs/segment/yolo26s_four_all_mild/weights/best.pt",
}
MODELS = (*WEIGHTS, "grounded-sam2", "rf-detr-nano")
NOISY_HYBRID = "rf-detr-yolo-pear"
CLASS_NAMES = {0: "orange", 1: "banana", 2: "apple", 3: "pear"}
MAX_DETECTIONS = 100


@dataclass
class Prediction:
    class_id: int
    score: float
    box: np.ndarray
    mask: np.ndarray


def load_samples(split_file, limit, seed):
    config = yaml.safe_load(split_file.read_text(encoding="utf-8"))
    if config["names"] != CLASS_NAMES:
        raise ValueError("Benchmark expects the four-class fruit dataset")

    samples = []
    for filename in config["test"]:
        image = Path(filename)
        label = image.parents[2] / "labels" / image.parent.name / image.with_suffix(".txt").name
        objects = []
        for line in label.read_text(encoding="utf-8").splitlines():
            if line.strip():
                class_id, *coordinates = line.split()
                objects.append((int(class_id), np.asarray(coordinates, dtype=np.float32).reshape(-1, 2)))
        samples.append((image, objects))
    Random(seed).shuffle(samples)
    if not 4 <= limit <= len(samples):
        raise ValueError(f"Choose between 4 and {len(samples)} test images")

    selected = {}
    counts = Counter()
    for class_id in CLASS_NAMES:
        for image, objects in samples:
            if counts[class_id] >= limit // len(CLASS_NAMES):
                break
            present = {category for category, _ in objects}
            if image not in selected and class_id in present:
                selected[image] = objects
                counts.update(present)
    for image, objects in samples:
        if len(selected) == limit:
            break
        selected.setdefault(image, objects)
    return list(selected.items())


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    height, width = image.shape[:2]
    if max(height, width) > 640:
        scale = 640 / max(height, width)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return image


def degrade(image, seed):
    rng = np.random.default_rng(seed)
    blurred = cv2.GaussianBlur(image, (7, 7), sigmaX=1.6)
    dark = blurred.astype(np.float32) * rng.uniform(0.52, 0.72)
    noisy = np.clip(dark + rng.normal(0, 24, dark.shape), 0, 255).astype(np.uint8)
    quality = int(rng.integers(25, 41))
    success, jpeg = cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        raise ValueError("Cannot encode degraded input")
    return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)


def restore_noisy(image):
    denoised = cv2.fastNlMeansDenoisingColored(image, None, 9, 12, 7, 21)
    gamma = np.rint(255 * (np.arange(256) / 255) ** 0.72).astype(np.uint8)
    return cv2.LUT(denoised, gamma)


def encode_mask(mask):
    return coco_mask.encode(np.asfortranarray(mask, dtype=np.uint8))


def prepare_inputs(samples, seed):
    dataset = {
        "info": {},
        "images": [],
        "annotations": [],
        "categories": [{"id": index + 1, "name": name} for index, name in CLASS_NAMES.items()],
    }
    images = []
    for image_id, (path, objects) in enumerate(samples, 1):
        original = read_image(path)
        height, width = original.shape[:2]
        images.append({"original": original, "noisy": degrade(original, seed + image_id)})
        dataset["images"].append({"id": image_id, "width": width, "height": height, "file_name": path.name})
        for category, polygon in objects:
            points = np.rint(polygon * [width, height]).astype(np.int32)
            np.clip(points, [0, 0], [width - 1, height - 1], out=points)
            raster = cv2.fillPoly(np.zeros((height, width), dtype=np.uint8), [points], 1)
            encoded = encode_mask(raster)
            dataset["annotations"].append({
                "id": len(dataset["annotations"]) + 1,
                "image_id": image_id,
                "category_id": category + 1,
                "bbox": coco_mask.toBbox(encoded).tolist(),
                "segmentation": encoded,
                "area": float(coco_mask.area(encoded)),
                "iscrowd": 0,
            })
    gt = COCO()
    gt.dataset = dataset
    with redirect_stdout(io.StringIO()):
        gt.createIndex()
    return images, gt


class Yolo:
    def __init__(self, weights, device):
        from ultralytics import YOLO

        if not weights.is_file():
            raise FileNotFoundError(weights)
        self.model = YOLO(str(weights))
        self.device = device
        if self.model.names != CLASS_NAMES:
            raise ValueError(f"Unexpected class names in {weights}")

    def predict(self, image):
        result = self.model.predict(
            image, imgsz=640, conf=0.01, max_det=MAX_DETECTIONS,
            retina_masks=True, device=self.device, verbose=False,
        )[0]
        if result.masks is None:
            return []
        boxes = result.boxes.data.cpu().numpy()
        masks = result.masks.data.cpu().numpy()
        return [Prediction(int(box[5]), float(box[4]), box[:4], mask) for box, mask in zip(boxes, masks)]


class GroundedSam:
    def __init__(self, device, download_weights=False):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

        self.device = device
        detector_id = "IDEA-Research/grounding-dino-tiny"
        segmenter_id = "facebook/sam2.1-hiera-tiny"
        options = {"local_files_only": not download_weights, "token": False}
        self.detector_processor = AutoProcessor.from_pretrained(detector_id, **options)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(detector_id, **options).to(device).eval()
        self.seg_processor = Sam2Processor.from_pretrained(segmenter_id, **options)
        self.segmenter = Sam2Model.from_pretrained(segmenter_id, **options).to(device).eval()
        phrases = ("orange fruit", "banana", "apple", "pear")
        self.prompt = ". ".join(phrases) + "."
        tokens = self.detector_processor.tokenizer(self.prompt, return_offsets_mapping=True)
        self.token_groups = []
        start = 0
        for phrase in phrases:
            end = start + len(phrase)
            self.token_groups.append([
                index for index, (left, right) in enumerate(tokens.offset_mapping)
                if start <= left < right <= end
            ])
            start = end + 2

    @torch.inference_mode()
    def predict(self, image):
        from torchvision.ops import batched_nms, box_convert, clip_boxes_to_image, remove_small_boxes

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        inputs = self.detector_processor(images=rgb, text=self.prompt, return_tensors="pt").to(self.device)
        detection = self.detector(**inputs)
        probabilities = detection.logits[0].sigmoid()
        class_scores = torch.stack([probabilities[:, group].mean(dim=1) for group in self.token_groups], dim=1)
        scores, classes = class_scores.max(dim=1)
        keep = scores >= 0.10
        scores, classes = scores[keep], classes[keep]
        boxes = box_convert(detection.pred_boxes[0, keep], in_fmt="cxcywh", out_fmt="xyxy")
        boxes = clip_boxes_to_image(boxes * boxes.new_tensor([width, height, width, height]), (height, width))
        large = remove_small_boxes(boxes, min_size=1)
        boxes, scores, classes = boxes[large], scores[large], classes[large]
        keep = batched_nms(boxes, scores, classes, iou_threshold=0.55)[:MAX_DETECTIONS]
        boxes, scores, classes = (values[keep].cpu().numpy() for values in (boxes, scores, classes))
        if not len(boxes):
            return []

        prompts = self.seg_processor(images=rgb, input_boxes=[boxes.tolist()], return_tensors="pt")
        embeddings = self.segmenter.get_image_embeddings(prompts.pixel_values.to(self.device))
        masks = []
        for box_batch in prompts.input_boxes.to(self.device).split(16, dim=1):
            result = self.segmenter(image_embeddings=embeddings, input_boxes=box_batch, multimask_output=False)
            batch = self.seg_processor.post_process_masks(result.pred_masks.cpu(), prompts.original_sizes)[0]
            masks.extend(batch.squeeze(1).numpy())
        return [Prediction(int(category), float(score), box, mask)
                for category, score, box, mask in zip(classes, scores, boxes, masks)]


class RFDetr:
    def __init__(self, device, download_weights=False):
        from rfdetr import RFDETRSegNano
        from rfdetr.assets.coco_classes import COCO_CLASSES
        from rfdetr.assets.model_weights import ModelWeights, get_model_cache_dir, validate_pretrain_weights

        asset = ModelWeights.RF_DETR_SEG_NANO.value
        path = Path(get_model_cache_dir()).expanduser() / asset.filename
        if not download_weights:
            if not path.is_file():
                raise FileNotFoundError(f"{path} is missing. Use --download-weights if you need to fetch it.")
            validate_pretrain_weights(str(path), strict=True)
        self.model = RFDETRSegNano(device=device, pretrain_weights=str(path))
        target_by_name = {name: index for index, name in CLASS_NAMES.items()}
        self.mapping = {
            index: target_by_name[name.casefold()] for index, name in COCO_CLASSES.items()
            if name.casefold() in target_by_name
        }

    def predict(self, image):
        from PIL import Image

        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        detections = self.model.predict(rgb, threshold=0.01)
        if detections.mask is None:
            return []
        return [
            Prediction(self.mapping[int(category)], float(score), box, mask)
            for category, score, box, mask in zip(
                detections.class_id, detections.confidence, detections.xyxy, detections.mask,
            )
            if int(category) in self.mapping
        ]


class NoisyHybrid:
    def __init__(self, device, download_weights=False):
        self.common_model = RFDetr(device, download_weights)
        self.pear_model = Yolo(WEIGHTS["yolo-standard"], device)

    def predict(self, image):
        common = self.common_model.predict(image)
        pears = [prediction for prediction in self.pear_model.predict(restore_noisy(image)) if prediction.class_id == 3]
        return common + pears


def score(ground_truth, detections, task):
    if not detections:
        return dict.fromkeys(("map50_95", "map50", "map50_95_common", "pear_ap50_95"), 0.0)
    skipped = "segmentation" if task == "bbox" else "bbox"
    results = [{key: value for key, value in detection.items() if key != skipped} for detection in detections]
    with redirect_stdout(io.StringIO()):
        prediction = ground_truth.loadRes(results)
        evaluator = COCOeval(ground_truth, prediction, task)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    precision = evaluator.eval["precision"][:, :, :, 0, -1]
    common = precision[:, :, :3]
    pear = precision[:, :, 3]
    return {
        "map50_95": float(evaluator.stats[0]),
        "map50": float(evaluator.stats[1]),
        "map50_95_common": float(common[common >= 0].mean()),
        "pear_ap50_95": float(pear[pear >= 0].mean()),
    }


def measure(model, model_name, images, ground_truth, device, conditions):
    rows = []
    for condition in conditions:
        detections = []
        durations = []
        for index, variants in enumerate(images, 1):
            start = perf_counter()
            frame = restore_noisy(variants["noisy"]) if condition == "restored" else variants[condition]
            predictions = model.predict(frame)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            durations.append(perf_counter() - start)
            for prediction in predictions:
                mask = prediction.mask
                height, width = frame.shape[:2]
                if mask.shape != (height, width):
                    mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
                x1, y1, x2, y2 = prediction.box
                detections.append({
                    "image_id": index,
                    "category_id": prediction.class_id + 1,
                    "score": prediction.score,
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "segmentation": encode_mask(mask),
                })
            if index % 20 == 0:
                print(f"{model_name} · {condition} · {index}/{len(images)}", flush=True)
        box = score(ground_truth, detections, "bbox")
        mask = score(ground_truth, detections, "segm")
        row = {
            "model": model_name,
            "condition": condition,
            "images": len(images),
            **{f"box_{key}": value for key, value in box.items()},
            **{f"mask_{key}": value for key, value in mask.items()},
            "median_ms": 1000 * median(durations),
        }
        rows.append(row)
        print(f"{model_name} · {condition} · box AP {box['map50_95']:.3f} · mask AP {mask['map50_95']:.3f}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=(*MODELS, NOISY_HYBRID), default=MODELS)
    parser.add_argument("--images", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--conditions", nargs="+", choices=("original", "noisy", "restored"), default=("original", "noisy"),
    )
    parser.add_argument("--download-weights", action="store_true", help="Allow fetching missing public model weights")
    parser.add_argument("--dataset", type=Path, default=SPLIT_FILE)
    parser.add_argument("--output", type=Path, default=RESULTS_FILE)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    samples = load_samples(args.dataset, args.images, args.seed)
    images, ground_truth = prepare_inputs(samples, args.seed)
    support = Counter(category for _, objects in samples for category in {index for index, _ in objects})
    print("Photos per class:", {name: support[index] for index, name in CLASS_NAMES.items()}, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    factories = {"grounded-sam2": GroundedSam, "rf-detr-nano": RFDetr, NOISY_HYBRID: NoisyHybrid}
    for name in args.models:
        if name in WEIGHTS:
            model = Yolo(WEIGHTS[name], args.device)
        else:
            model = factories[name](args.device, args.download_weights)
        rows.extend(measure(model, name, images, ground_truth, args.device, args.conditions))
        with args.output.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

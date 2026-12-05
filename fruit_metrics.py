"""Одинаковая COCO-оценка и инференс сегментаторов."""

import io
from collections import Counter
from contextlib import redirect_stdout
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from pycocotools import mask as coco_mask
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from benchmark_noise import MAX_DETECTIONS, Prediction, encode_mask
from fruit_data import fingerprint, read_json, write_json
from fruit_progress import report
from download_open_images import file_stamp, write_atomic


MIN_SCORE = 0.001
CONDITIONS = ("original", "noisy")
METRICS_VERSION = 1


def read_frame(path, size):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Не удалось прочитать {path}")
    height, width = image.shape[:2]
    if max(height, width) > size:
        scale = size / max(height, width)
        image = cv2.resize(
            image, (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return image


def corrupt(image, seed, training=False, *, mild=False):
    rng = np.random.default_rng(seed)
    if mild:
        brightness, blur, noise, jpeg = (
            rng.uniform(0.94, 1.06), rng.uniform(0.3, 0.6), rng.uniform(3, 7), int(rng.integers(84, 95)),
        )
    elif training:
        strong = rng.random() < 0.15
        brightness, blur, noise, jpeg = (
            (rng.uniform(0.52, 0.72), 1.6, 24, int(rng.integers(25, 41))) if strong else
            (rng.uniform(0.70, 1.15), rng.uniform(0.4, 1.1), rng.uniform(4, 15), int(rng.integers(45, 91)))
        )
    else:
        brightness, blur, noise, jpeg = rng.uniform(0.52, 0.72), 1.6, 24, int(rng.integers(25, 41))
    blurred = cv2.GaussianBlur(image, (7, 7), sigmaX=blur)
    noisy = np.clip(blurred.astype(np.float32) * brightness + rng.normal(0, noise, image.shape), 0, 255)
    ok, encoded = cv2.imencode(".jpg", noisy.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, jpeg])
    if not ok:
        raise ValueError("Сбой кодирования шумного JPEG")
    return encoded.tobytes()


def noisy_frame(image, seed):
    return cv2.imdecode(np.frombuffer(corrupt(image, seed), dtype=np.uint8), cv2.IMREAD_COLOR)


def decode_rle_counts(mask):
    return {**mask, "counts": mask["counts"].decode("ascii")}


class Segmenter:
    def __init__(self, spec, weights, names, device, pretrained=False):
        if not weights.is_file():
            raise FileNotFoundError(weights)
        self.names = {name.casefold(): index for index, name in enumerate(names)}
        self.spec, self.device = spec, device
        if spec.rf_class:
            import rfdetr
            from rfdetr.assets.coco_classes import COCO_CLASSES
            from rfdetr.utilities.class_names import prediction_labels

            if pretrained:
                self.model = getattr(rfdetr, spec.rf_class)(device=device, pretrain_weights=str(weights))
                model_names = COCO_CLASSES
            else:
                self.model = rfdetr.RFDETR.from_checkpoint(weights, device=device)
                model_names = prediction_labels(self.model).class_id_to_name
        elif spec.mask_rcnn:
            from fruit_maskrcnn import load_model

            self.model, model_names = load_model(weights, spec.image_size, pretrained)
            self.model.to(device).eval()
        else:
            from ultralytics import YOLO

            self.model = YOLO(str(weights), task="segment")
            model_names = self.model.names
        self.mapping = {
            int(category): self.names[name.casefold()]
            for category, name in model_names.items()
            if name.casefold() in self.names
        }
        if not pretrained and set(self.mapping.values()) != set(self.names.values()):
            raise ValueError(f"Классы чекпоинта {weights} не совпадают с разметкой")

    def _predictions(self, categories, scores, boxes, masks):
        predictions = [
            Prediction(self.mapping[int(category)], float(score), box, mask)
            for category, score, box, mask in zip(categories, scores, boxes, masks)
            if int(category) in self.mapping
        ]
        return sorted(predictions, key=lambda prediction: prediction.score, reverse=True)[:MAX_DETECTIONS]

    def _rf_predictions(self, result):
        if result.mask is None:
            return []
        return self._predictions(result.class_id, result.confidence, result.xyxy, result.mask)

    def predict_batch(self, images, threshold=MIN_SCORE):
        if not self.spec.rf_class:
            return [self.predict(image, threshold) for image in images]
        inputs = [Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)) for image in images]
        outputs = self.model.predict(inputs, threshold=threshold, include_source_image=False)
        if not isinstance(outputs, list):
            outputs = [outputs]
        return [self._rf_predictions(result) for result in outputs]

    def predict(self, image, threshold=MIN_SCORE):
        if self.spec.rf_class:
            result = self.model.predict(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), threshold=threshold)
            return self._rf_predictions(result)
        elif self.spec.mask_rcnn:
            from fruit_maskrcnn import image_tensor

            self.model.roi_heads.score_thresh = threshold
            with torch.inference_mode():
                result = self.model([image_tensor(image).to(self.device)])[0]
            categories = result["labels"].cpu().numpy()
            scores = result["scores"].cpu().numpy()
            boxes = result["boxes"].cpu().numpy()
            masks = (result["masks"][:, 0] >= 0.5).cpu().numpy()
        else:
            result = self.model.predict(
                image, device=self.device, imgsz=self.spec.image_size, conf=threshold, max_det=MAX_DETECTIONS,
                retina_masks=True, verbose=False,
            )[0]
            if result.masks is None:
                return []
            categories = result.boxes.cls.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            boxes = result.boxes.xyxy.cpu().numpy()
            masks = result.masks.data.cpu().numpy()
        return self._predictions(categories, scores, boxes, masks)


class Benchmark:
    def __init__(
        self, view, split, cache, image_size, seed, operating_score=0.25, progress=None,
        *, mild_noise=False, original_only=False,
    ):
        self.root, self.split, self.image_size, self.seed = view, split, image_size, seed
        self.operating_score = operating_score
        self.mild_noise = mild_noise
        self.conditions = ("original", "mild") if mild_noise else CONDITIONS
        if original_only:
            self.conditions = ("original",)
        self.names = yaml.safe_load((view / "data.yaml").read_text())["names"]
        self.images = sorted((view / "images" / split).glob("*.jpg"))
        if not self.images:
            raise ValueError(f"Нет фото для {view}/{split}")
        cache_params = [str(view), split, METRICS_VERSION, image_size, seed, operating_score]
        if mild_noise:
            cache_params.append("mild")
        if original_only:
            cache_params.append("original-only")
        cache_key = fingerprint(cache_params)
        self.output = cache / cache_key
        self.output.mkdir(parents=True, exist_ok=True)
        noise_name = "mild" if mild_noise else "noisy"
        self.noise_cache = cache / f"{noise_name}-{METRICS_VERSION}-{seed}-{image_size}"
        self.noise_cache.mkdir(exist_ok=True)
        serialized = self.output / "ground_truth.json"
        data = read_json(serialized, None)
        if data is None:
            data = self.ground_truth(progress)
            write_json(serialized, data)
        self.gt = COCO()
        self.gt.dataset = data
        with redirect_stdout(io.StringIO()):
            self.gt.createIndex()
        self.support = Counter(ann["category_id"] for ann in data["annotations"])
        self.photo_support = Counter(
            category for _, category in {(ann["image_id"], ann["category_id"]) for ann in data["annotations"]}
        )

    def label_path(self, image):
        return self.root / "labels" / self.split / image.with_suffix(".txt").name

    def ground_truth(self, progress=None):
        images, annotations = [], []
        label = f"{self.split} · подготовка эталонной разметки"
        report(progress, label, 0, len(self.images), "фото", fraction=0)
        for image_id, path in enumerate(self.images, start=1):
            with Image.open(path) as image:
                width, height = image.size
                if image.getexif().get(274) in (5, 6, 7, 8):
                    width, height = height, width
            scale = min(1, self.image_size / max(width, height))
            width, height = max(1, round(width * scale)), max(1, round(height * scale))
            images.append({"id": image_id, "width": width, "height": height, "file_name": path.name})
            for line in self.label_path(path).read_text().splitlines():
                category, *coords = line.split()
                points = np.asarray(coords, dtype=np.float64).reshape(-1, 2) * [width, height]
                mask = coco_mask.frPyObjects([points.ravel().tolist()], height, width)[0]
                area = int(coco_mask.area(mask))
                if area:
                    annotations.append({
                        "id": len(annotations) + 1, "image_id": image_id, "category_id": int(category) + 1,
                        "bbox": coco_mask.toBbox(mask).tolist(), "area": area, "iscrowd": 0,
                        "segmentation": decode_rle_counts(mask),
                    })
            if image_id % 8 == 0 or image_id == len(self.images):
                report(progress, label, image_id, len(self.images), "фото", fraction=0)
        return {
            "info": {}, "images": images, "annotations": annotations,
            "categories": [{"id": index, "name": name} for index, name in enumerate(self.names, start=1)],
        }

    def disturbed(self, path, original):
        cache_id = fingerprint([path.name, file_stamp(path.resolve())[:2]])
        destination = self.noise_cache / f"{cache_id}.jpg"
        image = cv2.imread(str(destination)) if destination.is_file() else None
        if image is None or image.shape != original.shape:
            image_seed = int(fingerprint([self.seed, path.name]), 16)
            write_atomic(destination, corrupt(original, image_seed, mild=self.mild_noise))
            image = cv2.imread(str(destination))
        return image

    def evaluate(self, spec, weights, arm, device, progress=None, start_fraction=0.0):
        cache_id = fingerprint([spec.name, arm, str(weights), file_stamp(weights), device])
        destination = self.output / f"{cache_id}.json"
        cached = read_json(destination, None)
        if cached is not None:
            report(progress, f"{spec.name} · {arm} · {self.split}", 1, 1, "задача", detail="метрики в кэше")
            return cached
        label = f"{spec.name} · {arm} · {self.split}"
        if len(self.conditions) > 1:
            label += " · оригинал и шум"
        if progress is None:
            print(f"{spec.name} · {arm} · {self.split} · {len(self.images)} фото", flush=True)
        report(progress, label, 0, len(self.images), "фото", fraction=start_fraction, detail="загрузка модели")
        model = Segmenter(spec, weights, self.names, device, pretrained=arm == "base")
        prediction_rows = {condition: [] for condition in self.conditions}
        durations = {condition: [] for condition in self.conditions}
        progress_at = perf_counter() + 40
        for image_id, path in enumerate(self.images, start=1):
            original = read_frame(path, self.image_size)
            for condition in self.conditions:
                image = original if condition == "original" else self.disturbed(path, original)
                if image_id == 1:
                    model.predict(image)
                start = perf_counter()
                predictions = model.predict(image)
                durations[condition].append((perf_counter() - start) * 1000)
                for prediction in predictions:
                    x1, y1, x2, y2 = prediction.box
                    if prediction.mask.shape != image.shape[:2]:
                        raise ValueError(f"Маска {spec.name} не совпадает с размером {path.name}")
                    prediction_rows[condition].append({
                        "image_id": image_id, "category_id": prediction.class_id + 1, "score": prediction.score,
                        "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                        "segmentation": encode_mask(prediction.mask),
                    })
            if progress is not None:
                ratio = start_fraction + 0.90 * (1 - start_fraction) * image_id / len(self.images)
                report(progress, label, image_id, len(self.images), "фото", fraction=ratio)
            elif perf_counter() >= progress_at:
                print(f"{spec.name} · {arm} · {self.split} · {image_id}/{len(self.images)} фото", flush=True)
                progress_at = perf_counter() + 40
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        results, details = [], []
        scored = 0
        score_total = len(self.conditions) * 2
        score_label = f"{spec.name} · {arm} · расчёт COCO-метрик"
        for condition, detections in prediction_rows.items():
            row = {
                "model": spec.name, "arm": arm, "split": self.split, "input": condition,
                "photos": len(self.images), "median_ms": median(durations[condition]),
            }
            per_class = [
                {**row, "class": name, "objects": self.support[index], "class_photos": self.photo_support[index]}
                for index, name in enumerate(self.names, start=1)
            ]
            for task, prefix in (("segm", "mask"), ("bbox", "box")):
                ratio = start_fraction + (1 - start_fraction) * (0.90 + 0.10 * scored / score_total)
                report(progress, score_label, scored, score_total, "наборов", fraction=ratio, detail=f"{condition} · {task}")
                summary, class_stats = self.score(detections, task)
                scored += 1
                row.update({f"{prefix}_{name}": score for name, score in summary.items()})
                for category, scores in zip(per_class, class_stats):
                    category.update({f"{prefix}_{name}": score for name, score in scores.items()})
            results.append(row)
            details.extend(per_class)
        result = {"overall": results, "per_class": details}
        write_json(destination, result)
        report(progress, score_label, score_total, score_total, "наборов")
        return result

    def score(self, detections, task):
        fields = ("image_id", "category_id", "score", "segmentation" if task == "segm" else "bbox")
        scored = [{field: item[field] for field in fields} for item in detections]
        with redirect_stdout(io.StringIO()):
            if scored:
                result = self.gt.loadRes(scored)
            else:
                result = COCO()
                result.dataset = {**self.gt.dataset, "annotations": []}
                result.createIndex()
            evaluation = COCOeval(self.gt, result, task)
            evaluation.evaluate()
            evaluation.accumulate()
            evaluation.summarize()
        ap_names = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl")
        summary = {name: float(value) if value >= 0 else None for name, value in zip(ap_names, evaluation.stats)}
        class_counts = {index: np.zeros(3, dtype=int) for index in evaluation.params.catIds}
        for item in evaluation.evalImgs:
            if item is None or item["aRng"] != evaluation.params.areaRng[0]:
                continue
            active = (np.asarray(item["dtScores"]) >= self.operating_score) & ~item["dtIgnore"][0]
            tp = np.count_nonzero(active & (item["dtMatches"][0] > 0))
            fp = np.count_nonzero(active & (item["dtMatches"][0] == 0))
            fn = np.count_nonzero(~np.asarray(item["gtIgnore"], dtype=bool)) - tp
            class_counts[item["category_id"]] += [tp, fp, fn]

        def operating_metrics(counts):
            tp, fp, fn = map(int, counts)
            return {
                "precision": tp / (tp + fp) if tp + fp else 0.0,
                "recall": tp / (tp + fn) if tp + fn else None,
                "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            }

        def valid_average(values):
            valid = values[values >= 0]
            return float(valid.mean()) if valid.size else None

        summary.update(operating_metrics(np.sum(list(class_counts.values()), axis=0)))
        precision, recall = evaluation.eval["precision"], evaluation.eval["recall"]
        per_class = []
        for index, category in enumerate(evaluation.params.catIds):
            values = precision[:, :, index, 0, -1]
            per_class.append({
                "AP": valid_average(values), "AP50": valid_average(values[0]), "AP75": valid_average(values[5]),
                "AR100": valid_average(recall[:, index, 0, -1]), **operating_metrics(class_counts[category]),
            })
        return summary, per_class


def annotate(image, predictions, names, *, show_scores=True):
    annotated = image.copy()
    overlay = image.copy()
    for prediction in reversed(predictions):
        color = tuple(int(value) for value in np.random.default_rng(prediction.class_id).integers(70, 256, 3))
        overlay[prediction.mask.astype(bool)] = color
    annotated = cv2.addWeighted(annotated, 0.57, overlay, 0.43, 0)
    for prediction in reversed(predictions):
        x1, y1, x2, y2 = np.rint(prediction.box).astype(int)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (78, 230, 160), 2)
        label = names[prediction.class_id]
        if show_scores:
            label = f"{label} {prediction.score:.2f}"
        cv2.putText(
            annotated, label, (x1, max(17, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 245), 2, cv2.LINE_AA,
        )
    return annotated

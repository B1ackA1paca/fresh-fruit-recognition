#!/usr/bin/env python3
"""Локальная галерея и проверка моделей через существующий SSH-туннель."""

import argparse
import base64
import io
import json
import logging
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from download_open_images import FOUR_CLASSES, file_stamp
from fruit_audit import completed_rf_checkpoint, nano_checkpoint
from fruit_data import ensure_link, read_json, write_json
from fruit_inference import (
    FRUIT_COLORS, annotate_boxes, annotate_frame, detect_dense_fruit, located_masks, mask_polygons,
    suppress_duplicates,
)
from fruit_metrics import Segmenter
from fruit_model_catalog import RELEASE_WEIGHTS, load_variant, variants
from fruit_training import MODELS, ROOT


RUNS = ROOT / "runs/fruit_experiments"
SCRATCH_RUNS = RUNS / "nano_scratch"
NAMES = list(FOUR_CLASSES.values())
MAX_BYTES = 24 * 1024 * 1024
MAX_FRAME_BYTES = 2 * 1024 * 1024
MAX_PIXELS = 48_000_000
FRAME_SIZE = 1280
CONFIDENCE = 0.35
COUNTING_CUTOFFS = {"orange": 0.50, "banana": 0.50, "apple": 0.50, "pear": 0.40}
DENSE_MODEL = "RF-DETR-Seg-M"
DENSE_LABEL = "RF-DETR-Seg Medium"


def mount_synthetic_gallery(directory):
    gallery = directory / "synthetic"
    gallery.mkdir(parents=True, exist_ok=True)
    ensure_link(ROOT / "fruit_synthetic_gallery.html", gallery / "index.html")
    frames, sets = [], {}
    sources = (
        ("extra", "household-val-fruits360-extra", "Fruits‑360 · расширенная подборка"),
        ("fruits360", "household-val-fruits360", "Fruits‑360 · первая подборка"),
        ("original", "household-val", "Бытовая синтетика · первая версия"),
    )
    for key, name, title in sources:
        dataset = ROOT / ".fruit_experiments" / name
        manifest = dataset / "manifest.jsonl"
        if not (dataset / "ready.json").is_file() or not manifest.is_file():
            continue
        images = dataset / "images/val"
        labels = dataset / "labels/val"
        target = gallery / key
        target.mkdir(exist_ok=True)
        ensure_link(images, target / "images")
        ensure_link(labels, target / "labels")
        sets[key] = title
        for line in manifest.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            stem = row["image"]
            if Path(stem).name != stem or not (images / f"{stem}.jpg").is_file() or not (labels / f"{stem}.txt").is_file():
                continue
            objects = row["objects"]
            counts = Counter(obj["class"] for obj in objects)
            frames.append({
                "set": key, "id": stem, "counts": [counts[name] for name in NAMES],
                "occluded": sum(obj.get("visible", 1) < 0.98 for obj in objects),
                "noise": row.get("noise_seed") is not None,
            })
    write_json(gallery / "catalog.json", {"sets": sets, "frames": frames})
    return len(frames)


def decode_photo(data):
    with Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as photo:
        if photo.width * photo.height > MAX_PIXELS:
            raise ValueError("Размер фото превышает 48 Мп.")
        if photo.format == "JPEG":
            photo.draft("RGB", (FRAME_SIZE, FRAME_SIZE))
        photo = ImageOps.exif_transpose(photo)
        photo.thumbnail((FRAME_SIZE, FRAME_SIZE))
        return cv2.cvtColor(np.asarray(photo.convert("RGB")), cv2.COLOR_RGB2BGR)


def jpeg_data_url(frame):
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Не удалось сохранить результат.")
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


class InferenceBusy(Exception):
    pass


class Predictor:
    def __init__(self, device, worker):
        self.device = device
        self.worker = worker
        self.media_variant = variants().get("medium-new")
        try:
            self.previous = nano_checkpoint(RUNS)
        except FileNotFoundError:
            if self.media_variant is None:
                raise FileNotFoundError(f"Не найден чекпоинт. Поместите модель в {RELEASE_WEIGHTS}.") from None
            self.previous = None
        self.lock = threading.Lock()
        self.weights = self.model = self.failed_weights = None
        self.medium = None
        try:
            self.medium_weights = completed_rf_checkpoint(RUNS, DENSE_MODEL)
        except FileNotFoundError:
            self.medium_weights = None

    def desired_weights(self):
        trained = read_json(SCRATCH_RUNS / "model.json", {}).get("weights")
        trained = Path(trained) if trained else None
        if trained is not None and trained != self.failed_weights and trained.is_file():
            return trained
        return self.previous

    def status(self):
        latest = read_json(SCRATCH_RUNS / "latest.json", {}).get("directory")
        status = read_json(Path(latest) / "status.json", {}) if latest else {}
        model_name = DENSE_LABEL
        if self.previous is not None:
            model_name = "Новая Nano" if self.desired_weights() != self.previous else "Предыдущая Nano"
        return {
            "model": model_name,
            "phase": status.get("phase", "idle"),
            "device": self.device,
            "media_model": DENSE_LABEL if self.media_variant else None,
            "variants": [
                {"key": entry.key, "group": entry.group, "label": entry.label, "extra": entry.extra}
                for entry in variants().values()
            ],
        }

    def dense_model(self):
        if self.medium is None and self.medium_weights is not None:
            try:
                self.medium = Segmenter(MODELS[DENSE_MODEL], self.medium_weights, NAMES, self.device)
            except Exception:
                logging.exception("Не удалось открыть чекпоинт Medium")
                self.medium_weights = None
        return self.medium

    def select_model(self):
        weights = self.desired_weights()
        if self.weights != weights:
            try:
                self.model = Segmenter(MODELS["RF-DETR-Seg-N"], weights, NAMES, self.device)
            except Exception:
                if weights == self.previous:
                    raise
                logging.exception("Не удалось открыть новый чекпоинт Nano")
                self.failed_weights = weights
                weights = self.previous
                self.model = Segmenter(MODELS["RF-DETR-Seg-N"], weights, NAMES, self.device)
            self.weights = weights
        name = "Новая Nano" if weights != self.previous else "Предыдущая Nano"
        return self.model, name

    def infer(self, frame, variant):
        if variant is None and self.previous is None:
            variant = self.media_variant
        if variant is None:
            model, name = self.select_model()
            cutoffs = COUNTING_CUTOFFS
        else:
            stamp = tuple(file_stamp(variant.weights)) if variant.weights else None
            model = load_variant(variant, stamp, self.device)
            name = f"{variant.group} · {variant.label}" if variant.model and not variant.pretrained else variant.label
            if variant.pretrained:
                name += " · COCO"
            cutoffs = {}
        predictions = model.predict(frame) if variant and not variant.model else model.predict(frame, threshold=CONFIDENCE)
        accepted = [
            obj for obj in located_masks(predictions, keep_box_only=True)
            if obj.score >= cutoffs.get(NAMES[obj.class_id], CONFIDENCE)
        ]
        exclusive_classes = variant is not None and variant.key == "medium-new"
        detections = suppress_duplicates((obj for obj in accepted if obj.area), exclusive_classes=exclusive_classes)
        frame_area = frame.shape[0] * frame.shape[1]
        if (
            variant is None and len(detections) <= 1 and max(frame.shape[:2]) >= 400
            and all(obj.area < 0.025 * frame_area for obj in detections)
        ):
            medium = self.dense_model()
            dense = detect_dense_fruit(medium, frame) if medium is not None else []
            if dense:
                name = DENSE_LABEL if not detections else f"{name} + Medium"
                detections = suppress_duplicates([*detections, *dense])
        box_only = [obj for obj in accepted if not obj.area]
        boxes = suppress_duplicates([*detections, *box_only], exclusive_classes=exclusive_classes) if box_only else detections
        return name, detections, boxes

    def predict(self, frame, variant, *, geometry=False, media=False):
        if not self.lock.acquire(blocking=not media):
            raise InferenceBusy
        try:
            name, detections, boxes = self.worker.submit(self.infer, frame, variant).result()
        finally:
            self.lock.release()

        model = {"model": name, "variant": variant.key if variant else "", "device": self.device}
        if media or geometry:
            height, width = frame.shape[:2]
            objects = sorted([*detections, *(obj for obj in boxes if not obj.area)], key=lambda obj: -obj.score)
            result = {
                **model,
                "width": width,
                "height": height,
                "colors": FRUIT_COLORS,
                "detections": [
                    {"class": NAMES[obj.class_id], "confidence": round(obj.score, 4),
                     "box": obj.display_box, "mask": mask_polygons(obj)}
                    for obj in objects
                ],
            }
            if not media:
                result["frame"] = jpeg_data_url(frame)
            return result

        return {
            **model,
            "image": jpeg_data_url(annotate_frame(frame, detections, NAMES)),
            "box_image": jpeg_data_url(annotate_boxes(frame, boxes, NAMES)),
            "detections": [
                {"class": NAMES[obj.class_id], "confidence": obj.score}
                for obj in detections
            ],
            "box_detections": [
                {"class": NAMES[obj.class_id], "confidence": obj.score,
                 "box": obj.detection_box or obj.display_box, "display_box": obj.display_box}
                for obj in boxes
            ],
        }


class GalleryHandler(SimpleHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        if self.path != "/detect/frame" or code not in (200, 429):
            super().log_request(code, size)

    def send_json(self, status, value):
        payload = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/detect/status":
            self.send_json(200, self.server.predictor.status())
        elif path in ("/live", "/live/"):
            self.send_response(302)
            self.send_header("Location", "/fresh/?source=live#quick-start")
            self.end_headers()
        else:
            super().do_GET()

    def do_POST(self):
        url = urlsplit(self.path)
        media = url.path == "/detect/frame"
        if not media and url.path != "/detect/predict":
            self.send_json(404, {"error": "Страница не найдена."})
            return
        query = parse_qs(url.query)
        if media:
            variant = self.server.predictor.media_variant
            if variant is None:
                self.send_json(503, {"error": "Чекпоинт Medium для видео недоступен."})
                return
        else:
            key = query.get("model", [""])[0]
            variant = variants().get(key) if key else None
            if key and variant is None:
                self.send_json(400, {"error": "Модель недоступна. Выбери её из списка."})
                return
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = 0
        if not 0 < length <= (MAX_FRAME_BYTES if media else MAX_BYTES):
            self.send_json(413, {"error": "Кадр больше 2 МБ." if media else "Выбери фото размером до 24 МБ."})
            return
        try:
            self.connection.settimeout(30)
            data = self.rfile.read(length)
            if len(data) != length:
                raise ValueError("Фото загрузилось не полностью.")
            frame = decode_photo(data)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            self.send_json(400, {"error": "Не удалось прочитать фото. Поддерживаются JPEG, PNG и WebP."})
            return
        except ValueError as error:
            self.send_json(400, {"error": str(error)})
            return
        try:
            geometry = query.get("format") == ["geometry"]
            result = self.server.predictor.predict(frame, variant, geometry=geometry, media=media)
        except InferenceBusy:
            self.send_json(429, {"error": "Детектор обрабатывает предыдущий кадр."})
            return
        except Exception:
            logging.exception("Ошибка инференса · %s", variant.key if variant else "текущий детектор")
            self.send_json(500, {"error": "Инференс завершился ошибкой."})
            return
        self.send_json(200, result)


def serve(directory, port, device):
    if device == "cuda:0" and not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. Для запуска на CPU укажи --device cpu.")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    logging.getLogger("rf-detr").setLevel(logging.ERROR)
    mount_synthetic_gallery(directory)
    if not (directory / "fresh").exists():
        ensure_link(ROOT / "fresh", directory / "fresh")
    (directory / "detect").mkdir(exist_ok=True)
    if not (directory / "detect/index.html").exists():
        ensure_link(ROOT / "fruit_detect.html", directory / "detect/index.html")
    handler = partial(GalleryHandler, directory=str(directory))
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="fruit-inference") as worker:
            server.predictor = Predictor(device, worker)
            accelerator = torch.cuda.get_device_name(device) if device.startswith("cuda") else "CPU"
            print(f"Инференс · {accelerator} · http://127.0.0.1:{port}/fresh/", flush=True)
            server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    args = parser.parse_args()
    serve(args.directory.resolve(), args.port, args.device)

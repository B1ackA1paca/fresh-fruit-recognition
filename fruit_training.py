"""Загрузка весов и последовательное обучение сегментаторов."""

import fcntl
import hashlib
import os
import signal
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from time import monotonic, time

import pandas as pd
import requests

from download_open_images import download_resumable, file_stamp
from fruit_data import ROOT, fingerprint, read_json, write_json
from fruit_progress import report


@dataclass(frozen=True)
class ModelSpec:
    name: str
    filename: str
    image_size: int
    batch: int
    rf_class: str = ""

    @property
    def mask_rcnn(self):
        return self.filename.startswith("maskrcnn_resnet50_")


MODELS = {
    model.name: model for model in (
        ModelSpec("YOLO26s-Seg", "yolo26s-seg.pt", 640, 2),
        ModelSpec("RF-DETR-Seg-N", "rf-detr-seg-nano.pt", 312, 2, "RFDETRSegNano"),
        ModelSpec("RF-DETR-Seg-S", "rf-detr-seg-small.pt", 384, 2, "RFDETRSegSmall"),
        ModelSpec("RF-DETR-Seg-M", "rf-detr-seg-medium.pt", 432, 2, "RFDETRSegMedium"),
        ModelSpec("RF-DETR-Seg-L", "rf-detr-seg-large.pt", 504, 1, "RFDETRSegLarge"),
        ModelSpec("RF-DETR-Seg-XL", "rf-detr-seg-xlarge.pt", 624, 1, "RFDETRSegXLarge"),
        ModelSpec("RF-DETR-Seg-2XL", "rf-detr-seg-xxlarge.pt", 768, 1, "RFDETRSeg2XLarge"),
        ModelSpec("Mask-RCNN-R50-FPN-v2", "maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth", 480, 1),
    )
}
YOLO_VAL_AP = "metrics/mAP50-95(M)"
TRAIN_VERSION = 1
# Keep the epoch validator within the VRAM budget on high-resolution source JPEGs.
# The common final benchmark still evaluates masks on the complete evaluation frame.
RF_VALIDATION_OPTIONS = {"eval_batch_size": 1, "eval_masks_head_resolution": True}


def fetch_weights(specs, cache, progress=None):
    from rfdetr.assets.model_weights import ModelWeights, get_model_cache_dir, validate_pretrain_weights
    from ultralytics.utils.downloads import attempt_download_asset

    cache.mkdir(parents=True, exist_ok=True)
    weights = {}
    for spec in specs:
        if spec.rf_class:
            path = Path(get_model_cache_dir()) / spec.filename
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.is_file() or not validate_pretrain_weights(str(path)):
                asset = ModelWeights.from_filename(spec.filename)
                report(progress, f"{spec.name} · получаю размер файла")
                with requests.get(
                    asset.url, headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"},
                    timeout=(8, 15), stream=True,
                ) as response:
                    response.raise_for_status()
                    size = response.headers.get("Content-Range", "").rpartition("/")[2]
                    size = int(size or response.headers["Content-Length"])
                partial = path.with_suffix(".pt.part")
                for attempt in range(2):
                    download_resumable(asset.url, partial, size, spec.name, progress)
                    with partial.open("rb") as file:
                        valid = not asset.md5_hash or hashlib.file_digest(file, "md5").hexdigest() == asset.md5_hash
                    if valid:
                        partial.replace(path)
                        break
                    partial.unlink()
                    if attempt:
                        raise OSError(f"{spec.name}: повреждённый файл весов")
            validate_pretrain_weights(str(path), strict=True)
        elif spec.mask_rcnn:
            from fruit_maskrcnn import BASE_WEIGHTS

            path = cache / spec.filename
            expected = spec.filename.rsplit("-", 1)[1].split(".", 1)[0]
            if not path.is_file():
                with requests.get(
                    BASE_WEIGHTS.url, headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"},
                    timeout=(8, 15), stream=True,
                ) as response:
                    response.raise_for_status()
                    size = response.headers.get("Content-Range", "").rpartition("/")[2]
                    size = int(size or response.headers["Content-Length"])
                partial = path.with_suffix(".pth.part")
                download_resumable(BASE_WEIGHTS.url, partial, size, spec.name, progress)
                with partial.open("rb") as file:
                    if not hashlib.file_digest(file, "sha256").hexdigest().startswith(expected):
                        partial.unlink()
                        raise OSError(f"{spec.name}: повреждённый файл весов")
                partial.replace(path)
            with path.open("rb") as file:
                if not hashlib.file_digest(file, "sha256").hexdigest().startswith(expected):
                    raise OSError(f"{spec.name}: файл весов не прошёл проверку")
        else:
            path = ROOT / spec.filename
            if not path.is_file():
                report(progress, f"{spec.name} · загрузка")
                path = Path(attempt_download_asset(str(cache / spec.filename)))
        if not path.is_file():
            raise FileNotFoundError(path)
        report(progress, f"{spec.name} · веса готовы", path.stat().st_size, path.stat().st_size, "bytes")
        weights[spec.name] = path.resolve()
    return weights


def history(run_dir, spec):
    path = run_dir / "fit" / ("metrics.csv" if spec.rf_class else "results.csv")
    if not path.is_file():
        return pd.DataFrame()
    try:
        data = pd.read_csv(path, skipinitialspace=True)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()
    data.columns = data.columns.str.strip()
    if spec.rf_class:
        data["epoch"] += 1
        data = data.groupby("epoch", as_index=False).last()
    return data


def run_training(spec, weights, view, run_root, profile, arm, options, base_ap=None, progress=None, stop_at=None):
    config = {
        "version": TRAIN_VERSION, "model": asdict(spec), "weights": str(weights) if weights is not None else None,
        "weights_stamp": file_stamp(weights) if weights is not None else None, "view": str(view), "options": options,
    }
    key = fingerprint(config)
    run_dir = run_root / profile / spec.name / f"{arm}-{key}"
    run_dir.mkdir(parents=True, exist_ok=True)
    marker = run_dir / "completed.json"
    previous = read_json(marker, {})
    checkpoint = run_dir / previous["best"] if previous.get("best") else None
    title = f"{profile} · {spec.name} · {arm}"
    if checkpoint is not None and checkpoint.is_file() and previous["stamp"] == file_stamp(checkpoint):
        if progress is None:
            print(f"{title} · готово", flush=True)
        report(progress, title, 1, 1, "прогон", fraction=0.9, detail="чекпоинт в кэше")
        return run_dir, checkpoint

    config_file = run_dir / "request.json"
    if stop_at is not None and time() >= stop_at:
        raise TimeoutError(f"{title} · время, выделенное на обучение, закончилось")
    write_json(config_file, {**config, "stop_at": stop_at})
    log_path = run_dir / "training.log"
    status_path = run_dir / "progress.json"
    if weights is None:
        print(f"RF-DETR · случайная инициализация · {view}", flush=True)
    text_progress = progress is None or progress.pipeline.html is None
    print(f"{title} · {log_path}", flush=True)
    report(progress, title, 0, options["epochs"], "эпох", detail="запуск процесса")
    last_output = monotonic()
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), str(config_file)],
            stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
            env={
                **os.environ, "PYTHONUNBUFFERED": "1",
                **({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"} if weights is None else {}),
            },
        )
        try:
            while process.poll() is None:
                try:
                    process.wait(timeout=1 if progress is not None else 45)
                except subprocess.TimeoutExpired:
                    if progress is not None:
                        status = read_json(status_path, {})
                        if status:
                            step = f"{title} · эпоха {status['epoch'] + 1}/{options['epochs']} · {status['phase']}"
                            reference = f"исходный mask AP {base_ap:.3f}" if base_ap is not None else None
                            report(progress, step, status["done"], status["total"], "батчей",
                                   fraction=0.9 * status["fraction"], detail=reference)
                        else:
                            report(progress, title, 0, options["epochs"], "эпох", detail="загрузка модели и данных")
                    if monotonic() - last_output < 45:
                        continue
                    last_output = monotonic()
                    data = history(run_dir, spec)
                    metric = "val/segm_mAP_50_95" if spec.rf_class else YOLO_VAL_AP
                    if "epoch" in data and metric in data and data[metric].notna().any():
                        last = data.dropna(subset=[metric]).iloc[-1]
                        reference = f" · исходная {base_ap:.3f}" if base_ap is not None else ""
                        if text_progress:
                            print(f"{spec.name} · эпоха {int(last['epoch'])} · mask AP {last[metric]:.3f}{reference}", flush=True)
                    elif text_progress:
                        print(f"{spec.name} · подготовка или первая эпоха", flush=True)
        except KeyboardInterrupt:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise

    if process.returncode:
        with log_path.open("rb") as log:
            log.seek(max(0, log_path.stat().st_size - 10_000))
            last_lines = log.read().decode(errors="replace").replace("\r", "\n").splitlines()[-12:]
        raise RuntimeError(f"{spec.name}/{arm} · обучение прервано. {log_path}\n" + "\n".join(last_lines))
    result = read_json(marker, {})
    if "best" not in result:
        raise RuntimeError(f"{spec.name}/{arm} · не записан лучший чекпоинт. {log_path}")
    return run_dir, run_dir / result["best"]


class TrainingProgress:
    def __init__(self, path, epochs):
        self.path, self.epochs = path, epochs
        self.epoch = self.batch = self.last = 0

    def update(self, phase, done, total, epoch, force=False):
        now = monotonic()
        if self.path is None or (not force and done < total and now - self.last < 0.6):
            return
        self.last = now
        completed = done / max(total, 1)
        epoch_fraction = 0.85 * completed if phase == "train" else 0.85 + 0.15 * completed
        write_json(self.path, {
            "epoch": int(epoch), "phase": phase, "done": int(done), "total": int(total),
            "fraction": min(1, (epoch + epoch_fraction) / self.epochs),
        })


def time_for_next_epoch(stop_at, epoch_seconds):
    return stop_at is None or time() + 1.15 * epoch_seconds + 20 < stop_at


def train_yolo(spec, weights, view, output, options, resume, progress=None):
    from ultralytics import YOLO
    from ultralytics.models.yolo.segment import SegmentationTrainer

    class MaskAPTrainer(SegmentationTrainer):
        def validate(self):
            previous_best = self.best_fitness
            metrics, fitness = super().validate()
            if metrics is not None and YOLO_VAL_AP in metrics:
                fitness = float(metrics[YOLO_VAL_AP])
                self.best_fitness = fitness if previous_best is None else max(previous_best, fitness)
            return metrics, fitness

    model = YOLO(str(resume or weights), task="segment")
    if options.get("stop_at") is not None:
        def finish_on_budget(trainer):
            if not trainer.stop and not time_for_next_epoch(options["stop_at"], trainer.epoch_time):
                trainer.stop = True
                print("Лимит времени для этого прогона. Сохранил последнюю эпоху.", flush=True)

        model.add_callback("on_fit_epoch_end", finish_on_budget)
    if progress is not None:
        def epoch_start(trainer):
            progress.epoch, progress.batch = trainer.epoch, 0
            progress.update("train", 0, len(trainer.train_loader), progress.epoch, force=True)

        def train_batch(trainer):
            progress.batch += 1
            progress.update("train", progress.batch, len(trainer.train_loader), progress.epoch)

        def val_start(validator):
            progress.batch = 0
            progress.update("val", 0, len(validator.dataloader), progress.epoch, force=True)

        def val_batch(validator):
            progress.batch += 1
            progress.update("val", progress.batch, len(validator.dataloader), progress.epoch)

        model.add_callback("on_train_epoch_start", epoch_start)
        model.add_callback("on_train_batch_end", train_batch)
        model.add_callback("on_val_start", val_start)
        model.add_callback("on_val_batch_end", val_batch)
    frozen_layers = len(model.model.model) - 1 if options["freeze_backbone"] else 0
    device = options["device"].removeprefix("cuda:")
    model.train(
        trainer=MaskAPTrainer, data=str(view / "data.yaml"), resume=bool(resume),
        project=str(output.parent), name=output.name, exist_ok=True,
        epochs=options["epochs"], patience=options["patience"],
        batch=min(spec.batch, options["max_batch"]), nbs=8,
        imgsz=spec.image_size, workers=options["workers"], device=device,
        seed=options["seed"], freeze=frozen_layers, amp=False, val=True,
        plots=False, verbose=False, save_period=5,
        augmentations=[], hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, fliplr=0.0, flipud=0.0,
        degrees=0.0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0, bgr=0.0,
        mosaic=0.0, mixup=0.0, copy_paste=0.0, cutmix=0.0, close_mosaic=0,
    )
    return output / "weights" / "best.pt"


def train_rfdetr(spec, weights, view, output, options, resume, progress=None):
    from contextlib import nullcontext
    from functools import partial
    from unittest.mock import patch

    import rfdetr
    import rfdetr.training as rf_training
    import torch
    from pytorch_lightning import Callback

    class ProgressCallback(Callback):
        def on_train_epoch_start(self, trainer, model):
            self.started = monotonic()
            progress.update("train", 0, trainer.num_training_batches, trainer.current_epoch, force=True)

        def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
            progress.update("train", batch_idx + 1, trainer.num_training_batches, trainer.current_epoch)

        def on_validation_start(self, trainer, model):
            progress.update("val", 0, sum(trainer.num_val_batches), trainer.current_epoch, force=True)

        def on_validation_batch_end(self, trainer, model, outputs, batch, batch_idx, dataloader_idx=0):
            progress.update("val", batch_idx + 1, sum(trainer.num_val_batches), trainer.current_epoch)

        def on_train_epoch_end(self, trainer, model):
            if not trainer.should_stop and not time_for_next_epoch(options.get("stop_at"), monotonic() - self.started):
                trainer.should_stop = True
                print("Лимит времени для этого прогона. Сохранил последнюю эпоху.", flush=True)

    batch = min(spec.batch, options["max_batch"])
    from_scratch = weights is None
    if from_scratch:
        torch.manual_seed(options["seed"])
    model = getattr(rfdetr, spec.rf_class)(
        device="cpu", pretrain_weights=str(weights) if weights is not None else None,
        freeze_encoder=options["freeze_backbone"],
        gradient_checkpointing=spec.image_size >= 504,
    )
    train_parameters = dict(
        skip_best_epochs=0 if options.get("stop_at") is not None else min(2, options["epochs"] - 1),
        aug_config={},
    )
    if from_scratch:
        train_parameters.update(
            lr=3e-4, lr_encoder=3e-4, lr_vit_layer_decay=0.95,
            warmup_epochs=2, lr_scheduler="cosine", lr_scheduler_kwargs={"min_factor": 0.1},
            skip_best_epochs=min(5, options["epochs"] - 1), num_sanity_val_steps=2,
            aug_config=None,
        )
    elif options.get("official_finetune"):
        train_parameters.update(
            lr=1e-4, lr_encoder=5e-5, warmup_epochs=0.5,
            lr_scheduler="cosine", lr_scheduler_kwargs={"min_factor": 0.2},
            skip_best_epochs=min(1, options["epochs"] - 1), num_sanity_val_steps=2,
            aug_config=None,
        )
    # RF-DETR 1.13 forwards extra callbacks through build_trainer.
    # Restrict the adapter to this one training subprocess.
    callbacks = [ProgressCallback()] if progress is not None else []
    household_view = options.get("household_val")
    if household_view:
        from fruit_household_val import HouseholdValidation

        callbacks.append(HouseholdValidation(
            spec, Path(household_view), output, ROOT / ".fruit_experiments/metrics", options["patience"],
        ))
    callback_scope = (
        patch.object(rf_training, "build_trainer", partial(rf_training.build_trainer, extra_callbacks=callbacks))
        if callbacks else nullcontext()
    )
    with callback_scope:
        model.train(
            dataset_dir=str(view), output_dir=str(output), resume=str(resume) if resume else None,
            device=options["device"], seed=options["seed"], num_workers=options["workers"],
            epochs=options["epochs"], early_stopping=not household_view, early_stopping_patience=options["patience"],
            early_stopping_use_ema=True,
            best_model_metric="map", eval_interval=1, eval_max_dets=100,
            batch_size=batch, grad_accum_steps=max(1, 8 // batch), **RF_VALIDATION_OPTIONS,
            multi_scale=False, scale_jitter=False, **train_parameters,
            tensorboard=False, wandb=False, run_test=False, checkpoint_interval=5, compute_val_loss=True,
        )
    return output / "checkpoint_best_total.pth"


def resumable_checkpoint(output, rf_model, epochs, mask_rcnn=False):
    import pickle

    import torch

    if mask_rcnn:
        last, archived = output / "last.pth", ()
    elif rf_model:
        last, archived = output / "last.ckpt", output.glob("checkpoint_*.ckpt")
    else:
        last, archived = output / "weights/last.pt", (output / "weights").glob("epoch*.pt")
    candidates = [last, *sorted(archived, key=lambda path: path.stat().st_mtime_ns, reverse=True)]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=bool(rf_model) or mask_rcnn)
            state = "optimizer_states" if rf_model else "optimizer"
            if checkpoint.get(state) and 0 <= checkpoint.get("epoch", -1) < epochs - 1:
                return path
        except (OSError, EOFError, RuntimeError, ValueError, AttributeError, pickle.UnpicklingError) as error:
            print(f"Чекпоинт {path.name} для продолжения не читается · {error}", flush=True)
    if output.exists():
        output.rename(output.with_name(f"fit-partial-{datetime.now():%Y%m%d-%H%M%S-%f}"))
    return None


def train_worker(config_file):
    import cv2
    import torch

    cv2.setNumThreads(1)
    config = read_json(config_file, None)
    spec, options = ModelSpec(**config["model"]), {**config["options"], "stop_at": config.get("stop_at")}
    weights = Path(config["weights"]) if config["weights"] is not None else None
    view = Path(config["view"])
    if weights is None and not spec.rf_class:
        raise ValueError(f"{spec.name}: укажи исходные веса.")
    if weights is not None and not weights.is_file():
        raise FileNotFoundError(weights)
    if options["device"].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"{options['device']} недоступна для обучения")
    output = config_file.parent / "fit"
    with (config_file.parent / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resume = resumable_checkpoint(output, bool(spec.rf_class), options["epochs"], spec.mask_rcnn)
        if resume:
            print(f"Продолжаю {resume}", flush=True)
        if spec.mask_rcnn:
            from fruit_maskrcnn import train_maskrcnn

            train = train_maskrcnn
        else:
            train = train_rfdetr if spec.rf_class else train_yolo
        status_path = config_file.parent / "progress.json"
        status_path.unlink(missing_ok=True)
        progress = TrainingProgress(status_path, options["epochs"])
        best = train(spec, weights, view, output, options, resume, progress)
        if not best.is_file() or best.stat().st_size == 0:
            raise FileNotFoundError(best)
        write_json(config_file.parent / "completed.json", {
            "best": str(best.relative_to(config_file.parent)), "stamp": file_stamp(best),
        })


if __name__ == "__main__":
    train_worker(Path(sys.argv[1]).resolve())

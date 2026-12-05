#!/usr/bin/env python3
"""Дообучение официальной RF-DETR-Seg на четырёх классах."""

import argparse
import fcntl
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from time import time

import cv2
import pandas as pd
import torch
import yaml

from download_open_images import FOUR_CLASSES, write_atomic
from fruit_audit import completed_rf_checkpoint, curated_train_samples, nano_checkpoint
from fruit_data import ensure_link, fingerprint, read_json, write_json
from fruit_kaggle import DATASET_KEY, segment_manifest
from fruit_metrics import Benchmark, corrupt, read_frame
from fruit_progress import PipelineProgress
from fruit_training import MODELS, ROOT, run_training


RUNS = ROOT / "runs/fruit_experiments"
SCRATCH_RUNS = RUNS / "nano_scratch"
FINETUNE_MODELS = {"nano": "RF-DETR-Seg-N", "medium": "RF-DETR-Seg-M"}
HOUSEHOLD_VIEW = ROOT / ".fruit_experiments/household-val"
NAMES = list(FOUR_CLASSES.values())
SEED = 42
FRAME_SIZE = 768
SPLITS = ("train", "val", "test")


def build_training_view(source, view, extra, progress):
    class_ids = {name: index for index, name in enumerate(NAMES)}
    original_config = yaml.safe_load((source / "data.yaml").read_text(encoding="utf-8"))
    if original_config["names"] != NAMES:
        raise ValueError(f"В {source} другой порядок классов.")
    if (view / "ready.json").is_file() and (view / "data.yaml").is_file():
        return read_json(view / "ready.json", {})
    counts = {}
    jobs = []
    for split in SPLITS:
        for folder in ("images", "labels"):
            (view / folder / split).mkdir(parents=True, exist_ok=True)
        images = sorted((source / "images" / split).glob("*.jpg"))
        counts[split] = len(images)
        if not images:
            raise ValueError(f"В {source} пустая выборка {split}.")
        for image in images:
            label = source / "labels" / split / image.with_suffix(".txt").name
            jobs.append((split, image.name, image, label, None, split == "val"))
    noise_keys = set(Random(SEED).sample([sample.key for sample in extra], round(0.45 * len(extra))))
    for sample in extra:
        lines = [f"{class_ids[name]} {points}" for name, points in sample.labels]
        content = ("\n".join(lines) + "\n").encode() if lines else b""
        jobs.append(("train", f"{sample.key}.jpg", sample.image, None, content, sample.key in noise_keys))
    counts["train"] += len(extra)

    def place(job):
        split, name, image, label, content, add_noise = job
        image_target = view / "images" / split / name
        label_target = view / "labels" / split / Path(name).with_suffix(".txt")
        if not image.is_file() or (label is not None and not label.is_file()):
            raise FileNotFoundError(f"Отсутствует исходное фото или разметка {image}")
        if add_noise:
            seed = int(fingerprint([SEED, split, name]), 16)
            write_atomic(image_target, corrupt(read_frame(image, FRAME_SIZE), seed, mild=True))
        else:
            ensure_link(image, image_target)
        if label is not None:
            ensure_link(label, label_target)
        else:
            write_atomic(label_target, content)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for done, _ in enumerate(pool.map(place, jobs), 1):
            if done % 32 == 0 or done == len(jobs):
                progress.update("Готовлю train, мягкую val и чистый test", done, len(jobs), "фото")
    config = {"path": str(view), **{split: f"images/{split}" for split in SPLITS}, "names": NAMES}
    write_atomic(view / "data.yaml", yaml.safe_dump(config, sort_keys=False).encode())
    write_json(view / "ready.json", counts)
    return counts


def run(output, epochs, hours, *, model="nano", max_batch=2, prepared_view=None, household_view=None):
    from rfdetr.assets.model_weights import get_model_cache_dir, validate_pretrain_weights

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна.")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    deadline = time() + hours * 3600
    spec = MODELS[FINETUNE_MODELS[model]]
    registry = SCRATCH_RUNS if model == "nano" else RUNS / "medium_finetune"
    options = dict(
        epochs=epochs, patience=4, device="cuda:0", seed=SEED, workers=2,
        freeze_backbone=False, max_batch=max_batch, official_finetune=True, experiment=output.name,
    )
    if household_view is not None:
        options["household_val"] = str(household_view.resolve())
    arm = "official"
    initial_weights = Path(get_model_cache_dir()) / spec.filename
    if not initial_weights.is_file():
        raise FileNotFoundError(initial_weights)
    validate_pretrain_weights(str(initial_weights), strict=True)
    progress = PipelineProgress()
    epoch_seconds = 280 if model == "nano" else 480
    progress.estimates = {"views": 45, "train": min(epochs * epoch_seconds, hours * 3600), "test": 180}
    status_file = output / "status.json"
    registry.mkdir(parents=True, exist_ok=True)
    write_json(registry / "latest.json", {"directory": str(output), "pid": os.getpid()})

    try:
        write_json(status_file, {"phase": "preparing", "epochs": epochs})
        previous = nano_checkpoint(RUNS)
        previous_request = read_json(previous.parent.parent / "request.json", {})
        original = Path(previous_request["view"]).resolve()
        clean = original.parent / "clean"
        curated = max(
            (RUNS / "dataset_audit" / DATASET_KEY).glob("*/cleaned-*/data.yaml"),
            key=lambda path: path.stat().st_mtime_ns,
        )
        _, manifest = segment_manifest()
        existing_ids = set(read_json(ROOT / "open_images_produce/.metadata/train-verified.json", {})["pairs"])
        extra = curated_train_samples(curated, manifest, existing_ids)
        with progress.stage("views") as step:
            if prepared_view is None:
                view = output / "data"
                counts = build_training_view(original, view, extra, step)
            else:
                view = prepared_view.resolve()
                counts = read_json(view / "ready.json", {})
                if not (view / "data.yaml").is_file() or not all(counts.get(split) for split in SPLITS):
                    raise ValueError(f"Представление датасета ещё не готово · {view}")
                step.update("Готовые фото и мягкая val", sum(counts.values()), sum(counts.values()), "фото")
        print(
            f"{counts['train']} train · {counts['val']} mild val · {counts['test']} test"
            f" · Kaggle {len(extra)} фото, из них {sum(not x.labels for x in extra)} сложных негативов",
            flush=True,
        )
        write_json(output / "run.json", {
            "previous": str(previous), "view": str(view), "original_view": str(original),
            "curated": str(curated), "deadline": deadline, "options": options, "photos": counts,
            "model": spec.name, "initial_weights": str(initial_weights),
            "validation_noise": "mild",
        })
        write_json(status_file, {"phase": "training", "epochs": epochs})
        with progress.stage("train") as step:
            train_dir, checkpoint = run_training(
                spec, initial_weights, view, RUNS, "four", arm, options,
                progress=step, stop_at=deadline - 10 * 60,
            )
        write_json(status_file, {"phase": "testing", "epochs": epochs, "training": str(train_dir)})

        checkpoints = [(spec, arm, checkpoint)]
        if model == "nano":
            checkpoints.append((spec, "previous", previous))
        else:
            live_nano = read_json(SCRATCH_RUNS / "model.json", {}).get("weights")
            nano = Path(live_nano) if live_nano else previous
            checkpoints.append((MODELS[FINETUNE_MODELS["nano"]], "nano-live", nano if nano.is_file() else previous))
            try:
                old_medium = completed_rf_checkpoint(RUNS, spec.name)
            except FileNotFoundError:
                pass
            else:
                checkpoints.append((spec, "medium-previous", old_medium))
        overall, per_class = [], []
        with progress.stage("test", len(checkpoints)) as step:
            benchmark = Benchmark(
                clean, "test", ROOT / ".fruit_experiments/metrics", FRAME_SIZE, SEED, 0.25, step,
                mild_noise=True,
            )
            for test_spec, name, weights in checkpoints:
                with step.job(name):
                    result = benchmark.evaluate(test_spec, weights, name, options["device"], step)
                    overall.extend(result["overall"])
                    per_class.extend(result["per_class"])
                    write_atomic(output / "metrics.csv", pd.DataFrame(overall).to_csv(index=False).encode())
                    write_atomic(output / "per_class.csv", pd.DataFrame(per_class).to_csv(index=False).encode())
                    for row in result["overall"]:
                        print(f"{name} · {row['input']} · test mask AP {row['mask_AP']:.3f}", flush=True)
        mild_ap = {row["arm"]: row["mask_AP"] for row in overall if row["input"] == "mild"}
        if model == "nano" and mild_ap[arm] >= mild_ap["previous"]:
            write_json(SCRATCH_RUNS / "model.json", {"weights": str(checkpoint), "report": str(output)})
        write_json(status_file, {"phase": "complete", "weights": str(checkpoint), "training": str(train_dir)})
        print(f"Готовый чекпоинт {checkpoint} · отчёт {output}", flush=True)
    except KeyboardInterrupt:
        write_json(status_file, {"phase": "stopped"})
        raise
    except Exception as error:
        write_json(status_file, {"phase": "failed", "error": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=FINETUNE_MODELS, default="nano")
    parser.add_argument("--batch-size", type=int, choices=(1, 2), default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--hours", type=float, default=8)
    parser.add_argument("--view", type=Path, help="Готовый набор train, мягкая val и test")
    parser.add_argument("--household-val", type=Path, default=HOUSEHOLD_VIEW if HOUSEHOLD_VIEW.is_dir() else None,
                        help="Отдельный набор бытовых композитов для валидации")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    SCRATCH_RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / "night.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(
            output, args.epochs, args.hours, model=args.model, max_batch=args.batch_size,
            prepared_view=args.view, household_view=args.household_val,
        )

"""Короткое продолжение лучшего пилота и проверка исправленного Mask R-CNN."""

from datetime import datetime
from time import time

import cv2
import pandas as pd
import torch

from download_open_images import write_atomic
from fruit_data import read_json, write_json
from fruit_metrics import Benchmark
from fruit_pilot import make_pilot
from fruit_progress import PipelineProgress
from fruit_training import MODELS, ROOT, fetch_weights, run_training


def run_short(deadline, model_name="RF-DETR-Seg-M", epochs=4, try_mask=True):
    cv2.setNumThreads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("Для короткого прогона требуется CUDA")
    cache, runs = ROOT / ".fruit_experiments", ROOT / "runs" / "fruit_experiments"
    spec = MODELS[model_name]
    mask = MODELS["Mask-RCNN-R50-FPN-v2"]
    options = dict(epochs=epochs, patience=3, device="cuda:0", seed=42, workers=2, freeze_backbone=False, max_batch=2)
    report_dir = runs / "reports" / f"short-{datetime.now():%Y%m%d-%H%M%S}"
    report_dir.mkdir(parents=True, exist_ok=True)
    progress = PipelineProgress()
    progress.set_estimates({"setup": 10, "train": 6 * 60 * epochs, "test": 3 * 60, "pilot": 4 * 60 if try_mask else 0})
    rows, classes = [], []

    def save_result(result, scope):
        rows.extend({"scope": scope, **row} for row in result["overall"])
        classes.extend({"scope": scope, **row} for row in result["per_class"])
        write_atomic(report_dir / "metrics.csv", pd.DataFrame(rows).to_csv(index=False).encode())
        write_atomic(report_dir / "per_class.csv", pd.DataFrame(classes).to_csv(index=False).encode())
        for row in result["overall"]:
            print(f"{scope} · {row['model']} · {row['input']} · mask AP {row['mask_AP']:.3f}", flush=True)

    with progress.stage("setup") as step:
        ready = max((cache / "views").glob("four-*/ready.json"), key=lambda path: path.stat().st_mtime_ns)
        views = ready.parent
        marker = max(
            runs.glob(f"pilot-*/{spec.name}/aug-*/completed.json"), key=lambda path: path.stat().st_mtime_ns,
        )
        warm_start = marker.parent / read_json(marker, {})["best"]
        base = fetch_weights([spec], cache / "weights", step)[spec.name]
        photos = read_json(ready, {})["photos"]
        print(f"Короткий прогон · {photos['train']} train / {photos['val']} val / {photos['test']} test · {report_dir}", flush=True)
        print(f"Старт {spec.name} с пилотного чекпоинта {warm_start}", flush=True)
        write_json(report_dir / "run.json", {
            "deadline": deadline, "model": spec.name, "view": str(views), "start": str(warm_start), "options": options,
        })

    with progress.stage("train") as step:
        run, checkpoint = run_training(
            spec, warm_start, views / "aug", runs, "four", "aug", options,
            progress=step, stop_at=deadline - 6 * 60,
        )
        print(f"Готовый чекпоинт {spec.name} {checkpoint}", flush=True)
        write_json(report_dir / "checkpoint.json", {"weights": str(checkpoint), "run": str(run)})

    with progress.stage("test", 2) as step:
        benchmark = Benchmark(views / "clean", "test", cache / "metrics", 768, options["seed"], 0.25, step)
        for arm, weights in (("base", base), ("aug", checkpoint)):
            with step.job(f"{spec.name} · {arm}"):
                save_result(benchmark.evaluate(spec, weights, arm, options["device"], step), "holdout")

    if try_mask:
        with progress.stage("pilot") as step:
            if deadline - time() >= 5 * 60:
                try:
                    pilot, _, _ = make_pilot(views / "aug", cache / "pilots", options["seed"])
                    weights = fetch_weights([mask], cache / "weights", step)[mask.name]
                    _, checkpoint = run_training(
                        mask, weights, pilot, runs, pilot.name, "aug", {**options, "epochs": 3},
                        progress=step, stop_at=deadline - 2 * 60,
                    )
                    benchmark = Benchmark(pilot, "val", cache / "metrics", 768, options["seed"], 0.25, step)
                    save_result(benchmark.evaluate(mask, checkpoint, "aug", options["device"], step), "pilot")
                except (OSError, RuntimeError, ValueError) as error:
                    print(f"Пилот Mask R-CNN · {error}", flush=True)
                    write_json(report_dir / "pilot_error.json", {"error": str(error)})
            else:
                step.update("Лимит времени для пилота Mask R-CNN")
    print(f"Короткий прогон завершён {datetime.now():%H:%M:%S}. Отчёт {report_dir}", flush=True)
    summarize_holdouts(runs, views)


def summarize_holdouts(runs, view):
    results = {}
    for path in sorted((runs / "reports").glob("short-*/metrics.csv"), key=lambda p: p.stat().st_mtime_ns):
        if read_json(path.with_name("run.json"), {}).get("view") != str(view):
            continue
        data = pd.read_csv(path)
        holdout = data[data["scope"] == "holdout"]
        if len(holdout) == 4:
            results[holdout["model"].iloc[0]] = holdout.assign(report=path.parent.name)
    if results:
        all_results = pd.concat(results.values(), ignore_index=True)
        write_atomic(runs / "reports" / "short-comparison.csv", all_results.to_csv(index=False).encode())

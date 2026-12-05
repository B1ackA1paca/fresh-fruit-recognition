#!/usr/bin/env python3
"""Отдельная оценка сегментации на бытовых композитах."""

import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep, time

import cv2
import pandas as pd
import torch
from pytorch_lightning import Callback

from download_open_images import file_stamp, write_atomic
from fruit_data import read_json
from fruit_metrics import Benchmark


REAL_AP = "val/ema_segm_mAP_50_95"
REAL_DELTA = 0.002
HOUSEHOLD_DELTA = 0.005
REAL_TOLERANCE = 0.015


class ValidationTrend:
    def __init__(self, patience):
        self.patience = patience
        self.best_real = self.best_household = -1.0
        self.flat_epochs = 0

    def update(self, real, household):
        real_better = real >= self.best_real + REAL_DELTA
        household_better = household >= self.best_household + HOUSEHOLD_DELTA
        if real_better or (household_better and real >= self.best_real - REAL_TOLERANCE):
            self.flat_epochs = 0
        else:
            self.flat_epochs += 1
        if real_better:
            self.best_real = real
        if household_better:
            self.best_household = household
        return self.flat_epochs >= self.patience


def household_benchmark(view, cache):
    return Benchmark(view, "val", cache, 640, 42, 0.35, original_only=True)


def write_metrics(output, epoch, result):
    for kind, filename in (("overall", "household-val.csv"), ("per_class", "household-val-per-class.csv")):
        path = output / filename
        old = pd.read_csv(path) if path.is_file() else pd.DataFrame()
        if not old.empty:
            old = old[old["epoch"] != epoch]
        rows = pd.DataFrame({"epoch": epoch, **row} for row in result[kind])
        table = pd.concat([old, rows], ignore_index=True).sort_values("epoch", kind="stable")
        write_atomic(path, table.to_csv(index=False).encode())


def write_trend(output, real_val, patience):
    household = pd.read_csv(output / "household-val.csv")
    household = household.loc[household["epoch"] > 0, ["epoch", "mask_AP", "mask_F1"]].rename(
        columns={"mask_AP": "household_mask_AP", "mask_F1": "household_mask_F1"},
    )
    combined = real_val.merge(household, on="epoch").sort_values("epoch")
    trend = ValidationTrend(patience)
    last_epoch = None
    records = []
    for row in combined.to_dict("records"):
        if last_epoch is not None and row["epoch"] != last_epoch + 1:
            trend.flat_epochs = 0
        stop = trend.update(row["real_mild_mask_AP"], row["household_mask_AP"])
        records.append({**row, "flat_epochs": trend.flat_epochs, "early_stop": stop})
        last_epoch = row["epoch"]
    if records:
        path = output / "dual-validation.csv"
        data = pd.DataFrame(records).to_csv(index=False).encode()
        if not path.is_file() or path.read_bytes() != data:
            write_atomic(path, data)
    return records[-1] if records else None


class HouseholdValidation(Callback):
    def __init__(self, spec, view, output, cache, patience):
        self.spec, self.output, self.patience = spec, output, patience
        self.benchmark = household_benchmark(view, cache)
        self.real_rows = []

    def state_dict(self):
        return {"real_rows": self.real_rows}

    def load_state_dict(self, state_dict):
        self.real_rows = state_dict["real_rows"]

    def on_validation_end(self, trainer, pl_module):
        from rfdetr.training.callbacks.best_model import BestModelCallback

        if trainer.sanity_checking:
            return
        epoch = trainer.current_epoch + 1
        real = float(trainer.callback_metrics[REAL_AP])
        net = pl_module._resolve_eval_model()
        model = {name: value.detach().cpu() for name, value in net.state_dict().items()}
        description = BestModelCallback._resolve_model_description(trainer, pl_module, model)
        meta = BestModelCallback._model_description(*description)
        print(f"Эпоха {epoch} · бытовая val · {len(self.benchmark.images)} фото", flush=True)
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(min(threads, 4))
            with TemporaryDirectory(prefix="household-ema-", dir=self.output) as directory:
                weights = Path(directory) / "epoch.pth"
                torch.save({**meta, "model": model}, weights)
                del model
                result = self.benchmark.evaluate(self.spec, weights, f"epoch-{epoch}", "cpu")
        finally:
            torch.set_num_threads(threads)
        write_metrics(self.output, epoch, result)
        self.real_rows = [row for row in self.real_rows if row["epoch"] < epoch]
        self.real_rows.append({"epoch": epoch, "real_mild_mask_AP": real})
        latest = write_trend(self.output, pd.DataFrame(self.real_rows), self.patience)
        print(
            f"Эпоха {epoch} · реальная val {real:.3f} · бытовая val {latest['household_mask_AP']:.3f}"
            f" · без улучшения {latest['flat_epochs']}/{self.patience}",
            flush=True,
        )
        if latest["early_stop"]:
            trainer.should_stop = True
            print("Early stopping · обе оценки проверены, приоритет у реальной val", flush=True)


def saved_ema(source, destination, observed_stamp, known_epochs):
    """Extract just the EMA tensors from a completed epoch's Lightning checkpoint."""
    data = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    if observed_stamp != file_stamp(source):
        return None
    epoch = int(data["epoch"]) + 1
    if epoch in known_epochs:
        return None
    raw = data["callbacks"]["RFDETREMACallback"]["average_model_state_dict"]
    model = {key.removeprefix("module.model."): value for key, value in raw.items() if key.startswith("module.model.")}
    if not model:
        raise ValueError(f"В {source} отсутствуют EMA-веса")
    meta = {key: data[key] for key in ("args", "model_name", "model_config", "rfdetr_version") if key in data}
    torch.save({**meta, "model": model}, destination)
    return epoch


def watch(output, train, view, pid, patience):
    from fruit_training import MODELS, ROOT

    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    logging.getLogger("rf-detr").setLevel(logging.ERROR)
    benchmark = household_benchmark(view, ROOT / ".fruit_experiments/metrics")
    spec = MODELS["RF-DETR-Seg-N"]
    completed = output / "household-val.csv"
    known_epochs = set(pd.read_csv(completed)["epoch"]) if completed.is_file() else set()
    deadline = read_json(output / "run.json", {})["deadline"]
    checkpoint = train / "fit/last.ckpt"
    last_stamp = last_logged = None
    print(f"Бытовая val · {len(benchmark.images)} фото · слежу за {checkpoint}", flush=True)
    with TemporaryDirectory(prefix="household-ema-", dir=output) as temp:
        snapshot = Path(temp) / "epoch.pth"
        while time() < deadline:
            state = read_json(output / "status.json", {}).get("phase")
            if checkpoint.is_file():
                stamp = file_stamp(checkpoint)
                if last_stamp != stamp:
                    try:
                        epoch = saved_ema(checkpoint, snapshot, stamp, known_epochs)
                    except (EOFError, OSError, RuntimeError) as error:
                        print(f"Чекпоинт ещё записывается · {error}", flush=True)
                        sleep(4)
                        continue
                    last_stamp = stamp
                    if epoch is not None:
                        result = benchmark.evaluate(spec, snapshot, f"epoch-{epoch}", "cpu")
                        write_metrics(output, epoch, result)
                        known_epochs.add(epoch)
            history = train / "fit/metrics.csv"
            if completed.is_file():
                try:
                    real = pd.read_csv(history).dropna(subset=[REAL_AP]).drop_duplicates("epoch", keep="last")
                except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError):
                    sleep(3)
                    continue
                real["epoch"] += 1
                real = real[["epoch", REAL_AP]].rename(columns={REAL_AP: "real_mild_mask_AP"})
                latest = write_trend(output, real, patience)
                if latest is not None and latest != last_logged:
                    last_logged = latest
                    print(
                        f"Эпоха {latest['epoch']} · реальная val {latest['real_mild_mask_AP']:.3f}"
                        f" · бытовая val {latest['household_mask_AP']:.3f}"
                        f" · без улучшения {latest['flat_epochs']}/{patience}",
                        flush=True,
                    )
            if state not in ("preparing", "training") or not Path(f"/proc/{pid}/cmdline").is_file():
                break
            sleep(9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--view", type=Path, required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--patience", type=int, default=4)
    args = parser.parse_args()
    watch(args.run.resolve(), args.training.resolve(), args.view.resolve(), args.pid, args.patience)

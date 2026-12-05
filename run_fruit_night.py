#!/usr/bin/env python3
"""Запуск main.ipynb без браузера с журналом и лимитом на всю сессию."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from math import floor
from time import time


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs" / "fruit_experiments"
LOG = RUNS / "night.log"


def run(deadline, short=False, followup=False):
    os.environ["FRUIT_NIGHT_DEADLINE"] = str(deadline)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.chdir(ROOT)
    if followup:
        from fruit_short import run_short

        print("Очередь продолжения · жду завершения текущего прогона", flush=True)
        with (RUNS / "night.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            print(f"GPU освободилась в {datetime.now():%H:%M:%S}. Лимит до {datetime.fromtimestamp(deadline):%H:%M:%S}.", flush=True)
            if deadline - time() < 12 * 60:
                print("В оставшееся время полноценный прогон Nano не помещается.", flush=True)
                return
            try:
                run_short(deadline, "RF-DETR-Seg-N")
            except (OSError, RuntimeError, ValueError) as error:
                print(f"Nano · прогон прерван · {error}", flush=True)
            if deadline - time() >= 14 * 60:
                run_short(deadline, "RF-DETR-Seg-S", epochs=2, try_mask=False)
        return
    if short:
        from fruit_short import run_short

        print(f"Старт {datetime.now():%Y-%m-%d %H:%M:%S}. Лимит до {datetime.fromtimestamp(deadline):%H:%M:%S}.", flush=True)
        return run_short(deadline)
    notebook = ROOT / "main.ipynb"
    cells = json.loads(notebook.read_bytes())["cells"]
    scope = {"__name__": "__main__"}
    print(f"Старт {datetime.now():%Y-%m-%d %H:%M:%S}. Лимит до {datetime.fromtimestamp(deadline):%H:%M:%S}.", flush=True)
    for position, cell in enumerate(cells, start=1):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            print(f"Ячейка {position} · {datetime.now():%H:%M:%S}", flush=True)
            exec(compile(source, f"{notebook}:cell-{position}", "exec"), scope)
    print(f"Прогон завершён {datetime.now():%H:%M:%S}. Отчёт {scope.get('report_dir', RUNS)}.", flush=True)


def launch(hours, until=None, short=False, followup=False):
    deadline = until if until is not None else time() + hours * 3600
    seconds = floor(deadline - time())
    if seconds <= 60:
        raise ValueError("Лимит должен превышать одну минуту")
    RUNS.mkdir(parents=True, exist_ok=True)
    log_path = RUNS / "followup.log" if followup else RUNS / "short.log" if short else LOG
    lock_path = RUNS / ("followup.lock" if followup else "night.lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("В этом проекте уже запущен фоновый прогон") from None
        title = "Продолжение" if followup else "Короткий прогон" if short else "Ночной прогон"
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n=== {title} {datetime.now():%Y-%m-%d %H:%M:%S} ===\n")
            log.flush()
            process = subprocess.Popen(
                [
                    "timeout", "--signal=INT", "--kill-after=25s", str(seconds - 25),
                    sys.executable, "-u", str(Path(__file__).resolve()), "--deadline", str(deadline),
                    *(["--short"] if short else []),
                    *(["--followup"] if followup else []),
                ],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=(lock.fileno(),),
            )
        print(f"{title} · PID {process.pid} · журнал {log_path}", flush=True)
        print(f"Крайний срок {datetime.fromtimestamp(deadline):%H:%M:%S}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=8, help="Ограничение на весь прогон в часах")
    parser.add_argument("--until", type=float, help="Предельное время прогона, Unix timestamp")
    parser.add_argument("--short", action="store_true", help="Короткое дообучение Medium и проверка Mask R-CNN")
    parser.add_argument("--followup", action="store_true", help="Очередь Nano после активного прогона")
    parser.add_argument("--deadline", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.deadline is None:
        launch(args.hours, args.until, args.short, args.followup)
    else:
        run(args.deadline, args.short, args.followup)

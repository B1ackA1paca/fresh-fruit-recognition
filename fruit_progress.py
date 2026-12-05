"""Шкалы прогресса эксперимента для Jupyter и терминала."""

from contextlib import contextmanager, nullcontext
from html import escape
from time import monotonic


STAGE_NAMES = {
    "setup": "Подготовка ядра",
    "kaggle_download": "Kaggle · экспорт segment",
    "kaggle_audit": "Kaggle · проверка разметки Nano",
    "kaggle_curation": "Kaggle · очистка разметки",
    "open_images": "Open Images · фото и разметка",
    "lvis_archive": "LVIS · архив",
    "lvis_index": "LVIS · индекс полигонов",
    "lvis_photos": "LVIS · фото и разметка",
    "views": "Подготовка train, val и test",
    "weights": "Исходные веса",
    "baseline": "Валидация исходных моделей",
    "pilot": "Отбор моделей на малой выборке",
    "train": "Обучение и валидация моделей",
    "test": "Итоговая проверка",
    "report": "Сохранение таблиц",
    "plots": "Таблицы по классам и графики",
    "inference": "Инференс",
}


def eta_text(seconds):
    if seconds is None:
        return "считается"
    seconds = max(0, round(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    if hours:
        return f"≈ {hours} ч {minutes:02d} мин"
    if minutes:
        return f"≈ {minutes} мин {seconds:02d} с"
    return f"≈ {seconds} с"


def count_text(done, total, unit):
    if total is None:
        return ""
    if unit == "bytes":
        return f"{done / 1e6:.1f}/{total / 1e6:.1f} МБ"
    return f"{done:g}/{total:g} {unit}".rstrip()


def report(progress, label, done=0, total=None, unit="", *, fraction=None, detail=None):
    if progress is not None:
        progress.update(label, done, total, unit, fraction=fraction, detail=detail)


def use_stage(progress, key, jobs=1):
    return progress.stage(key, jobs) if progress is not None else nullcontext()


class PipelineProgress:
    def __init__(self):
        from IPython import get_ipython
        from IPython.display import HTML, display

        shell = get_ipython()
        self.html = HTML if shell is not None and getattr(shell, "kernel", None) is not None else None
        self.display = display
        self.estimates = {"setup": 15.0}
        self.finished = {}
        self.handle = None
        self.last_draw = 0.0

    def set_estimates(self, estimates):
        self.estimates.update(estimates)

    def new_cell(self):
        self.handle = None
        self.last_draw = 0.0

    @contextmanager
    def stage(self, key, jobs=1):
        self.finished.pop(key, None)
        task = StageProgress(self, key, jobs)
        task.update("Подготовка")
        try:
            yield task
        except BaseException as error:
            task.status = "Остановлено" if isinstance(error, KeyboardInterrupt) else "Ошибка"
            self.render(task, force=True)
            raise
        else:
            self.finished[key] = monotonic() - task.started
            task.status = "Готово"
            task.done = task.jobs
            task.fraction = 0
            self.render(task, force=True)

    def render(self, stage, force=False):
        now = monotonic()
        interval = 0.45 if self.html else 7
        if not force and now - self.last_draw < interval:
            return
        self.last_draw = now
        active = stage.key not in self.finished
        future = sum(value for key, value in self.estimates.items() if key not in self.finished and key != stage.key)
        remaining = future + (stage.remaining(now) if active else 0)
        elapsed = sum(self.finished.values()) + (now - stage.started if active else 0)
        overall = elapsed / max(elapsed + remaining, 1)
        if not remaining and not active:
            overall = 1
        planned = sum(value > 0 or key in self.finished for key, value in self.estimates.items())
        lines = [
            (f"Весь прогон · {overall:.0%} · {len(self.finished)}/{planned} этапов · осталось {eta_text(remaining)}", overall),
            (
                f"{STAGE_NAMES[stage.key]} · {stage.status or f'{stage.ratio:.0%}'}"
                f" · осталось {eta_text(stage.remaining(now))}",
                stage.ratio,
            ),
        ]
        if not stage.status:
            count = count_text(stage.local_done, stage.local_total, stage.unit)
            local_eta = stage.local_remaining(now)
            label = " · ".join(filter(None, (stage.label, count, stage.detail)))
            if stage.local_total is not None:
                label += f" · осталось {eta_text(local_eta)}"
            lines.append((label, stage.local_ratio if stage.local_total is not None else None))
        if self.html is None:
            print(" | ".join(label for label, _ in lines), flush=True)
            return
        rows = []
        for label, ratio in lines:
            bar = "" if ratio is None else (
                f'<progress value="{ratio:.4f}" max="1" style="width:100%;height:13px"></progress>'
            )
            rows.append(f"<div style='margin:5px 0'>{escape(label)}{bar}</div>")
        box = self.html("<div style='max-width:760px;padding:4px 0'>" + "".join(rows) + "</div>")
        if self.handle is None:
            self.handle = self.display(box, display_id=True)
        else:
            self.handle.update(box)


class StageProgress:
    def __init__(self, pipeline, key, jobs):
        self.pipeline, self.key, self.jobs = pipeline, key, jobs
        self.started = self.local_started = monotonic()
        self.done = self.fraction = self.anchor = self.local_done = 0
        self.label = self.detail = self.unit = self.status = ""
        self.local_total = None

    @property
    def ratio(self):
        return min(1.0, (self.done + self.fraction) / self.jobs) if self.jobs else 1.0

    @property
    def local_ratio(self):
        return min(1.0, self.local_done / self.local_total) if self.local_total else 0.0

    def local_remaining(self, now):
        if self.local_total is None:
            return None
        advance = self.local_done - self.anchor
        if self.local_done >= self.local_total:
            return 0
        if advance > 0:
            return (self.local_total - self.local_done) * (now - self.local_started) / advance
        return None

    def remaining(self, now):
        if self.ratio == 1:
            return 0
        if self.jobs == 1 and self.fraction == self.local_ratio:
            local = self.local_remaining(now)
            if local is not None:
                return local
        elapsed = now - self.started
        prior = self.pipeline.estimates.get(self.key, 1)
        if self.ratio >= 0.01 and elapsed >= 2:
            return elapsed * (1 - self.ratio) / self.ratio
        return prior * (1 - self.ratio)

    def update(self, label, done=0, total=None, unit="", *, fraction=None, detail=None):
        new_phase = (label, total, unit) != (self.label, self.local_total, self.unit) or done < self.local_done
        if new_phase:
            self.local_started = monotonic()
            self.anchor = done
        self.label, self.local_done, self.local_total, self.unit = label, done, total, unit
        self.detail = detail or ""
        self.fraction = self.local_ratio if fraction is None else fraction
        self.pipeline.render(self, force=new_phase)

    @contextmanager
    def job(self, label):
        self.update(label)
        yield self
        self.done += 1
        self.update(label, 1, 1, "задача", fraction=0)

"""Короткий отбор моделей на общем train/val перед ночным обучением."""

from collections import Counter
from random import Random
from time import time

import pandas as pd
import yaml

from download_open_images import write_atomic
from fruit_data import ensure_link, fingerprint
from fruit_metrics import Benchmark
from fruit_training import fetch_weights, run_training


def select_photos(view, split, limit, seed):
    images = sorted((view / "images" / split).glob("*.jpg"))
    if len(images) <= limit:
        return images
    Random(seed).shuffle(images)
    labels = {
        image: {int(line.split(maxsplit=1)[0]) for line in
                (view / "labels" / split / f"{image.stem}.txt").read_text().splitlines()}
        for image in images
    }
    support = Counter(category for categories in labels.values() for category in categories)
    goal = max(1, limit // (2 * max(1, len(support))))
    selected, counts = set(), Counter()
    for category in sorted(support, key=support.get):
        for image in images:
            if counts[category] >= goal or len(selected) == limit:
                break
            if image not in selected and category in labels[image]:
                selected.add(image)
                counts.update(labels[image])
    for image in images:
        if len(selected) == limit:
            break
        selected.add(image)
    return sorted(selected)


def make_pilot(view, cache, seed, train_size=480, val_size=128):
    names = yaml.safe_load((view / "data.yaml").read_text())["names"]
    parts = {
        "train": select_photos(view, "train", train_size, seed),
        "val": select_photos(view, "val", val_size, seed + 1),
    }
    key = fingerprint([str(view), seed, {split: [p.name for p in paths] for split, paths in parts.items()}])
    root = cache / f"pilot-{key}"
    for split, paths in parts.items():
        images, labels = root / "images" / split, root / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for path in paths:
            label = f"{path.stem}.txt"
            ensure_link(path, images / path.name)
            ensure_link(view / "labels" / split / label, labels / label)
    config = {"path": str(root), "train": "images/train", "val": "images/val", "names": names}
    write_atomic(root / "data.yaml", yaml.safe_dump(config, sort_keys=False).encode())
    return root, len(parts["train"]), len(parts["val"])


def decide(scores):
    """Keep ambiguous cases. Only drop models substantially worse on both inputs."""
    ranked = sorted(scores, key=lambda name: sum(scores[name]), reverse=True)
    keep, discard = [], []
    for name in ranked:
        original, noisy = scores[name]
        dominant = sum(
            scores[other][0] >= original + 0.06 and scores[other][1] >= noisy + 0.06
            for other in keep
        )
        if len(keep) >= 3 and dominant >= 2:
            discard.append(name)
        else:
            keep.append(name)
    return keep, discard


def pilot_models(specs, view, cache, run_root, pretrained, options, image_size, operating_score,
                 progress, cutoff=None):
    pilot, train_photos, val_photos = make_pilot(view, cache / "pilots", options["seed"])
    destination = run_root / "reports" / pilot.name
    destination.mkdir(parents=True, exist_ok=True)
    results, details, failures, scores = [], [], [], {}
    with progress.stage("pilot", len(specs)) as step:
        benchmark = Benchmark(
            pilot, "val", cache / "metrics", image_size, options["seed"], operating_score, step,
        )
        print(f"Пилот · {train_photos} train / {val_photos} val · до 3 эпох на модель", flush=True)
        for spec in specs:
            with step.job(f"Пилот · {spec.name}"):
                try:
                    if cutoff is not None and time() + 90 >= cutoff:
                        raise TimeoutError("Лимит пилота достигнут")
                    if spec.name not in pretrained:
                        pretrained.update(fetch_weights([spec], cache / "weights", step))
                    stop_at = min(cutoff, time() + (12 if spec.mask_rcnn else 7) * 60) if cutoff is not None else None
                    _, checkpoint = run_training(
                        spec, pretrained[spec.name], pilot, run_root, pilot.name, "aug",
                        {**options, "epochs": 3, "patience": 3}, progress=step, stop_at=stop_at,
                    )
                    result = benchmark.evaluate(spec, checkpoint, "aug", options["device"], step, start_fraction=0.9)
                    by_input = {row["input"]: row["mask_AP"] for row in result["overall"]}
                    if by_input.get("original") is None or by_input.get("noisy") is None:
                        raise ValueError("Недостаточно разметки для расчёта AP")
                    scores[spec.name] = (by_input["original"], by_input["noisy"])
                    results.extend(result["overall"])
                    details.extend(result["per_class"])
                    for name, rows in (("metrics", results), ("per_class", details)):
                        write_atomic(destination / f"{name}.csv", pd.DataFrame(rows).to_csv(index=False).encode())
                    print(f"{spec.name} · пилот mask AP {by_input['original']:.3f} original / {by_input['noisy']:.3f} noisy", flush=True)
                except (OSError, RuntimeError, ValueError, KeyError) as error:
                    failures.append({
                        "profile": "four", "model": spec.name, "arm": "pilot", "error": str(error),
                    })
                    write_atomic(destination / "failures.csv", pd.DataFrame(failures).to_csv(index=False).encode())
                    print(f"{spec.name} · пилот: {error}", flush=True)

    keep, discard = decide(scores)
    decisions = pd.DataFrame([
        {
            "model": name, "original_mask_AP": scores[name][0], "noisy_mask_AP": scores[name][1],
            "status": "finalist" if name in keep else "behind_on_both",
        }
        for name in (*keep, *discard)
    ])
    write_atomic(destination / "decisions.csv", decisions.to_csv(index=False).encode())
    print(f"Пилот завершён · финалисты {', '.join(keep) or '—'} · явное отставание {', '.join(discard) or '—'}", flush=True)
    print(f"Таблицы пилота {destination}", flush=True)
    if not keep:
        raise RuntimeError(f"Пилот не дал оцениваемых моделей. Подробности в {destination}")
    by_name = {spec.name: spec for spec in specs}
    return [by_name[name] for name in keep], failures

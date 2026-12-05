"""Подготовка общего сегментационного датасета Open Images и LVIS."""

import fcntl
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from random import Random
from threading import local
from zipfile import BadZipFile, ZipFile

import cv2
import ijson
import numpy as np
import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from download_open_images import (
    ALL_CLASSES,
    FOUR_CLASSES,
    PROFILES,
    check_jpeg,
    download_dataset,
    download_resumable,
    file_stamp,
    verified_pair,
    write_atomic,
)
from fruit_progress import report, use_stage


ROOT = Path(__file__).resolve().parent
LVIS_FILE = "lvis_v1_train.json"
LVIS_SIZE = 350_264_821
LVIS_CRC = 0xFFB44C84
LVIS_URL = f"https://dl.fbaipublicfiles.com/LVIS/{LVIS_FILE}.zip"
COCO_IMAGES = "https://s3.amazonaws.com/images.cocodataset.org"
# LVIS v1 category IDs. Only unambiguous species shared with Open Images.
LVIS_CLASSES = {
    12: "apple", 22: "artichoke", 25: "garden asparagus", 45: "banana",
    87: "bell pepper", 154: "broccoli", 217: "carrot", 342: "cucumber",
    435: "common fig", 510: "grape", 639: "lemon (plant)", 735: "orange",
    774: "peach", 776: "pear", 838: "potato", 854: "pumpkin", 867: "radish",
    1025: "strawberry", 1099: "tomato", 1172: "watermelon", 1203: "zucchini",
}
SPLITS = ("train", "val", "test")
VIEW_VERSION = 1


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()[:16]


def write_json(path, value):
    write_atomic(path, canonical_json(value).encode())


def read_json(path, default):
    try:
        data = json.loads(path.read_bytes())
        return default if isinstance(default, dict) and not isinstance(data, dict) else data
    except (OSError, ValueError):
        return default


def download_open_images(profiles, workers, progress=None):
    selected = "four" if set(profiles) == {"four"} else "all"
    return download_dataset(selected, source="train", workers=workers, progress=progress)


def download_lvis_archive(path, progress=None):
    def valid_zip(candidate):
        try:
            with ZipFile(candidate) as archive:
                return candidate.stat().st_size == LVIS_SIZE and archive.getinfo(LVIS_FILE).CRC == LVIS_CRC
        except (OSError, BadZipFile, KeyError):
            return False

    if valid_zip(path):
        report(progress, "Архив проверен в кэше", LVIS_SIZE, LVIS_SIZE, "bytes")
        return
    partial = path.with_suffix(".zip.part")
    if partial.is_file() and partial.stat().st_size >= LVIS_SIZE and not valid_zip(partial):
        partial.unlink()
    if not valid_zip(partial):
        download_resumable(LVIS_URL, partial, LVIS_SIZE, "LVIS v1 train", progress)
    if not valid_zip(partial):
        raise BadZipFile(f"LVIS · повреждён архив {partial}")
    partial.replace(path)


def normalized_polygon(segments, width, height):
    if not isinstance(segments, list):
        return None
    segments = [part for part in segments if len(part) >= 6 and len(part) % 2 == 0]
    if not segments:
        return None
    if len(segments) > 1:
        from ultralytics.data.converter import merge_multi_segment
        points = np.concatenate(merge_multi_segment(segments), axis=0)
    else:
        points = np.asarray(segments[0]).reshape(-1, 2)
    coordinates = np.clip(points / [width, height], 0, 1)
    return " ".join(f"{coordinate:.6f}" for coordinate in coordinates.ravel())


def build_lvis_index(archive_path, classes, limit_per_class=None, seed=42, progress=None):
    category_ids = {source: classes.index(name) for source, name in LVIS_CLASSES.items() if name in classes}
    annotations = defaultdict(list)
    with ZipFile(archive_path) as archive:
        size = archive.getinfo(LVIS_FILE).file_size
        report(progress, "Отбор полигонов", 0, size, "bytes", fraction=0)
        with archive.open(LVIS_FILE) as raw:
            entries = ijson.items(raw, "annotations.item", use_float=True)
            for position, annotation in enumerate(entries, start=1):
                category = annotation["category_id"]
                if category in category_ids and not annotation.get("iscrowd", 0):
                    annotations[annotation["image_id"]].append((category_ids[category], annotation["segmentation"]))
                if progress is not None and position % 4096 == 0:
                    report(progress, "Отбор полигонов", raw.tell(), size, "bytes", fraction=raw.tell() / (2 * size))
                elif progress is None and position % 250_000 == 0:
                    print(f"LVIS · просмотрено {position:,} аннотаций", flush=True)

        # Images are metadata only. Stop after the last requested record.
        index = {}
        report(progress, "Сопоставление фото с полигонами", 0, size, "bytes", fraction=0.5)
        with archive.open(LVIS_FILE) as raw:
            for position, image in enumerate(ijson.items(raw, "images.item", use_float=True), start=1):
                if progress is not None and position % 256 == 0:
                    report(progress, "Сопоставление фото с полигонами", raw.tell(), size, "bytes",
                           fraction=(size + raw.tell()) / (2 * size))
                instances = annotations.pop(image["id"], None)
                if not instances:
                    continue
                lines = []
                for category, segments in instances:
                    polygon = normalized_polygon(segments, image["width"], image["height"])
                    if polygon:
                        lines.append(f"{category} {polygon}")
                if lines:
                    relative = image["coco_url"].rsplit("/", 2)[-2:]
                    if relative[0] not in {"train2017", "val2017", "test2017"} or relative[1] != f"{image['id']:012d}.jpg":
                        raise ValueError(f"Неизвестный путь COCO для ID {image['id']}")
                    index[f"{image['id']:012d}"] = ["/".join(relative), lines]
                if not annotations:
                    break
    if not index or annotations:
        raise ValueError("LVIS · не удалось сопоставить разметку и фотографии")
    if limit_per_class is None:
        return index
    keys = sorted(index)
    Random(seed).shuffle(keys)
    selected, counts = {}, Counter()
    for key in keys:
        present = {int(line.split(" ", 1)[0]) for line in index[key][1]}
        if any(counts[class_id] < limit_per_class for class_id in present):
            selected[key] = index[key]
            counts.update(present)
    return selected


def download_lvis(cache, classes, workers, limit_per_class=None, seed=42, progress=None):
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return prepare_lvis(cache, classes, workers, limit_per_class, seed, progress)


def prepare_lvis(cache, classes, workers, limit_per_class, seed, progress=None):
    if limit_per_class is not None and limit_per_class < 1:
        raise ValueError("Лимит LVIS должен быть положительным")
    archive_path = cache / f"{LVIS_FILE}.zip"
    with use_stage(progress, "lvis_archive") as stage:
        download_lvis_archive(archive_path, stage)
    with use_stage(progress, "lvis_index") as stage:
        index_path = cache / f"index-{fingerprint([classes, limit_per_class, seed, LVIS_CLASSES])}.json"
        archive_stamp = file_stamp(archive_path)
        cached_index = read_json(index_path, {})
        if cached_index.get("archive") == archive_stamp and cached_index.get("images"):
            index = cached_index["images"]
            report(stage, "Индекс в кэше", len(index), len(index), "фото")
        else:
            if stage is None:
                print("LVIS · индексирую полигоны нужных классов", flush=True)
            try:
                index = build_lvis_index(archive_path, classes, limit_per_class, seed, stage)
            except (BadZipFile, ijson.JSONError) as error:
                damaged = archive_path.with_suffix(".zip.damaged")
                archive_path.replace(damaged)
                raise RuntimeError(f"LVIS · повреждённый архив сохранён в {damaged}. Повтори ячейку.") from error
            write_json(index_path, {"archive": archive_stamp, "images": index})
    with use_stage(progress, "lvis_photos") as stage:
        return download_lvis_photos(cache, classes, index, workers, stage)


def download_lvis_photos(cache, classes, index, workers, progress=None):
    output = cache / f"train-{fingerprint(classes)}"
    image_dir = cache / "images"
    label_dir = output / "labels"
    image_dir.mkdir(exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = output / "verified.json"
    previous = read_json(receipt_path, {})

    def prepare(session, item):
        image_id, (relative, lines) = item
        image_path = image_dir / f"{image_id}.jpg"
        label_path = label_dir / f"{image_id}.txt"
        expected = Counter(int(line.split(" ", 1)[0]) for line in lines)
        receipt = verified_pair(image_path, label_path, expected, previous.get(image_id))
        if receipt is not None:
            return receipt
        try:
            check_jpeg(image_path.read_bytes())
        except (OSError, ValueError, cv2.error):
            with session.get(f"{COCO_IMAGES}/{relative}", timeout=(8, 15)) as response:
                response.raise_for_status()
                data = response.content
            check_jpeg(data)
            write_atomic(image_path, data)
        write_atomic(label_path, ("\n".join(lines) + "\n").encode())
        receipt = verified_pair(image_path, label_path, expected)
        if receipt is None:
            raise ValueError("Фото или полигоны не прошли проверку")
        return receipt

    state = local()
    sessions = []

    def download_photo(item):
        session = getattr(state, "session", None)
        if session is None:
            session = state.session = requests.Session()
            sessions.append(session)
            session.mount("https://", HTTPAdapter(max_retries=Retry(
                total=2, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504),
            )))
        try:
            return item[0], prepare(session, item), None
        except (OSError, ValueError, cv2.error, requests.RequestException) as error:
            return item[0], None, str(error)

    checks, failures = {}, {}
    items = iter(sorted(index.items()))
    total = len(index)
    label = "Проверка кэша и загрузка JPEG"
    if progress is None:
        print(f"LVIS · {total} фото в выборке, проверяю файлы", flush=True)
    report(progress, label, 0, total, "фото")
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        pending = {pool.submit(download_photo, item) for _, item in zip(range(2 * workers), items)}
        last_saved = 0
        while pending:
            finished, pending = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
            for job in finished:
                image_id, stamp, error = job.result()
                if error is None:
                    checks[image_id] = stamp
                else:
                    failures[image_id] = error
            for _, item in zip(range(len(finished)), items):
                pending.add(pool.submit(download_photo, item))
            done = len(checks) + len(failures)
            report(progress, label, done, total, "фото", detail=f"готово {len(checks)} · ошибок {len(failures)}")
            if done - last_saved >= 128:
                write_json(receipt_path, previous | checks)
                last_saved = done
                if progress is None:
                    print(f"LVIS · {len(checks)}/{total} проверено", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        write_json(receipt_path, previous | checks)
        for session in sessions:
            session.close()
    if failures:
        first = list(failures.items())[:5]
        raise RuntimeError(f"LVIS · {len(failures)} ошибок. Повтори ячейку. {first}")
    return read_samples("lvis", image_dir, label_dir, classes, checks)


@dataclass(frozen=True)
class Sample:
    source: str
    image_id: str
    image: Path
    labels: tuple[tuple[str, str], ...]
    stamp: list

    @property
    def key(self):
        return f"{self.source}_{self.image_id}"


def read_samples(source, image_dir, label_dir, classes, receipts):
    samples = []
    for image_id, stamp in sorted(receipts.items()):
        image_path, label_path = image_dir / f"{image_id}.jpg", label_dir / f"{image_id}.txt"
        if [file_stamp(image_path), file_stamp(label_path)] != stamp[:2]:
            raise ValueError(f"{image_id} изменился после проверки. Повтори загрузку и проверку.")
        lines = (line.split(maxsplit=1) for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip())
        labels = tuple((classes[int(category)], points) for category, points in lines)
        samples.append(Sample(source, image_id, image_path, labels, stamp))
    return samples


def open_images_samples(path):
    classes = [name for _, name in json.loads((path / ".metadata/classes.json").read_bytes())]
    pairs = json.loads((path / ".metadata/train-verified.json").read_bytes())["pairs"]
    return read_samples("open_images", path / "images/train", path / "labels/train", classes, pairs)


def split_open_images(samples, seed, test_fraction=0.30, val_fraction=0.20):
    if not 0 < test_fraction < 1 or not 0 < val_fraction < 1:
        raise ValueError("Доли test/val должны лежать между 0 и 1")
    split_file = ROOT / "open_images_fruits/dataset_train_val_test.yaml"
    legacy = (
        yaml.safe_load(split_file.read_text())
        if split_file.is_file() and (test_fraction, val_fraction) == (0.30, 0.20)
        else {}
    )
    known = {
        Path(image).stem: split
        for split in SPLITS for image in legacy.get(split, [])
    }
    split_by_id = {}
    four = set(FOUR_CLASSES.values())
    groups = (
        [sample for sample in samples if any(name in four for name, _ in sample.labels)],
        [sample for sample in samples if all(name not in four for name, _ in sample.labels)],
    )
    for group in groups:
        fixed = {sample.image_id: known[sample.image_id] for sample in group if sample.image_id in known}
        split_by_id.update(fixed)
        remaining = sorted(sample.image_id for sample in group if sample.image_id not in fixed)
        Random(seed).shuffle(remaining)
        target_test = round(len(group) * test_fraction)
        target_val = round((len(group) - target_test) * val_fraction)
        counts = Counter(fixed.values())
        test = max(0, target_test - counts["test"])
        val = max(0, target_val - counts["val"])
        split_by_id.update({
            image_id: "test" if index < test else "val" if index < test + val else "train"
            for index, image_id in enumerate(remaining)
        })
    return split_by_id


def ensure_link(source, destination):
    if destination.is_symlink() and destination.readlink() == source:
        return
    pending = destination.with_suffix(".link.part")
    pending.unlink(missing_ok=True)
    pending.symlink_to(source)
    pending.replace(destination)


def existing_stamp(path):
    try:
        return file_stamp(path)
    except FileNotFoundError:
        return None


def build_views(cache, profile, samples, splits, seed, augment_fraction, workers, image_size=768, progress=None):
    if not 0 <= augment_fraction <= 1:
        raise ValueError("Доля аугментации должна лежать между 0 и 1")
    names = list(PROFILES[profile][1].values())
    class_ids = {name: index for index, name in enumerate(names)}
    included = {split: [] for split in SPLITS}
    for sample in samples:
        if sample.source == "kaggle" and profile != "four":
            continue
        lines = [f"{class_ids[name]} {points}" for name, points in sample.labels if name in class_ids]
        if lines or (sample.source == "kaggle" and not sample.labels):
            split = splits[sample.image_id] if sample.source == "open_images" else "train"
            included[split].append((sample, lines))
    for split, items in included.items():
        if not items:
            raise ValueError(f"{profile}/{split} пуст")
    key = fingerprint([
        VIEW_VERSION, names, seed, augment_fraction, image_size,
        {split: [(sample.key, sample.stamp) for sample, _ in items] for split, items in included.items()},
    ])
    root = cache.resolve() / f"{profile}-{key}"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return materialize_views(root, profile, names, included, seed, augment_fraction, workers, image_size, progress)


def materialize_views(root, profile, names, included, seed, augment_fraction, workers, image_size, progress=None):
    from fruit_metrics import corrupt, read_frame

    views = {arm: root / arm for arm in ("clean", "aug")}
    train_keys = [sample.key for sample, _ in included["train"]]
    augmented = set(Random(seed).sample(train_keys, round(len(train_keys) * augment_fraction)))
    total = sum(len(items) for items in included.values())
    completed = 0
    for split, items in included.items():
        clean_images = views["clean"] / "images" / split
        clean_labels = views["clean"] / "labels" / split
        noisy_images = views["aug"] / "images" / split
        noisy_labels = views["aug"] / "labels" / split
        for directory in (clean_images, clean_labels, noisy_images, noisy_labels):
            directory.mkdir(parents=True, exist_ok=True)
        checks_path = root / f"{split}-verified.json"
        previous = read_json(checks_path, {})

        def place(item):
            sample, lines = item
            filename = f"{sample.key}.jpg"
            original = clean_images / filename
            ensure_link(sample.image, original)
            label = clean_labels / f"{sample.key}.txt"
            last_label, last_noise = previous.get(sample.key, (None, None))
            label_stamp = existing_stamp(label)
            if label_stamp is None or label_stamp != last_label:
                data = ("\n".join(lines) + "\n").encode()
                if label_stamp is None or label.read_bytes() != data:
                    write_atomic(label, data)
                label_stamp = file_stamp(label)
            ensure_link(label, noisy_labels / label.name)
            noisy = noisy_images / filename
            if split == "train" and sample.key in augmented:
                noise_stamp = existing_stamp(noisy)
                if noise_stamp is None or noise_stamp != last_noise:
                    valid = False
                    if noise_stamp is not None and last_noise is None:
                        try:
                            check_jpeg(noisy.read_bytes())
                            valid = True
                        except (OSError, ValueError, cv2.error):
                            pass
                    if not valid:
                        rng_seed = int(fingerprint([seed, sample.key]), 16)
                        data = corrupt(read_frame(original, image_size), rng_seed, training=True)
                        check_jpeg(data)
                        write_atomic(noisy, data)
                    noise_stamp = file_stamp(noisy)
            else:
                ensure_link(original, noisy)
                noise_stamp = None
            return sample.key, [label_stamp, noise_stamp]

        if progress is None:
            print(f"{profile}/{split} · {len(items)} фото", flush=True)
        label = f"{profile} · подготовка фото"
        report(progress, label, completed, total, "фото", detail=split)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            checks = {}
            for i, (key, stamp) in enumerate(pool.map(place, items), start=1):
                checks[key] = stamp
                if i % 16 == 0 or i == len(items):
                    report(progress, label, completed + i, total, "фото", detail=split)
        if checks != previous:
            write_json(checks_path, checks)
        completed += len(items)

    for view in views.values():
        spec = {"path": str(view), **{split: f"images/{split}" for split in SPLITS}, "names": names}
        write_atomic(view / "data.yaml", yaml.safe_dump(spec, sort_keys=False).encode())
    write_json(root / "ready.json", {
        "photos": {split: len(items) for split, items in included.items()},
        "sources": {split: dict(Counter(sample.source for sample, _ in items)) for split, items in included.items()},
        "augmented": len(augmented),
    })
    return views

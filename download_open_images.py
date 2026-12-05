#!/usr/bin/env python3
"""Download fruit and vegetable instance masks and export YOLO-seg labels."""

import argparse
import base64
import fcntl
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, SimpleQueue
from random import Random
from threading import Event
from time import monotonic
from zipfile import BadZipFile, ZipFile

import aiohttp
import cv2
import fsspec
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from fruit_progress import report


# The V7 download page links to the V5 instance segmentation annotations.
ANNOTATIONS_URL = "https://storage.googleapis.com/openimages/v5"
IMAGES_URL = "https://open-images-dataset.s3.amazonaws.com"
FOUR_CLASSES = {
    "/m/0cyhj_": "orange",
    "/m/09qck": "banana",
    "/m/014j1m": "apple",
    "/m/061_f": "pear",
}
# Descendants of Fruit and Vegetable in the Open Images hierarchy with instance masks.
FRUIT_CLASSES = FOUR_CLASSES | {
    "/m/0kpt_": "cantaloupe",
    "/m/043nyj": "common fig",
    "/m/0388q": "grape",
    "/m/0hqkz": "grapefruit",
    "/m/09k_b": "lemon (plant)",
    "/m/0fldg": "mango",
    "/m/0dj6p": "peach",
    "/m/0jwn_": "pomegranate",
    "/m/07fbm7": "strawberry",
    "/m/07j87": "tomato",
    "/m/0kpqd": "watermelon",
}
VEGETABLE_CLASSES = {
    "/m/047v4b": "artichoke",
    "/m/0jg57": "bell pepper",
    "/m/0hkxq": "broccoli",
    "/m/0fbw6": "cabbage",
    "/m/0fj52s": "carrot",
    "/m/015x4r": "cucumber",
    "/m/0cjs7": "garden asparagus",
    "/m/05vtc": "potato",
    "/m/05zsy": "pumpkin",
    "/m/015x5n": "radish",
    "/m/0dv77": "squash (plant)",
    "/m/07j87": "tomato",
    "/m/02cvgx": "winter melon",
    "/m/027pcv": "zucchini",
}
ALL_CLASSES = FRUIT_CLASSES | VEGETABLE_CLASSES
PROFILES = {
    "four": ("open_images_fruits", FOUR_CLASSES),
    "fruits": ("open_images_all_fruits", FRUIT_CLASSES),
    "vegetables": ("open_images_vegetables", VEGETABLE_CLASSES),
    "all": ("open_images_produce", ALL_CLASSES),
}
SOURCE_SPLITS = {"train": "train", "val": "validation"}
TIMEOUT = (15, 45)
PROGRESS_INTERVAL = 10
# This published PNG decodes correctly but contains zero foreground pixels.
EMPTY_SOURCE_MASKS = {"007c29242dfb1d15_m07fbm7_576fdb9e.png"}
VERIFICATION_VERSION = 1
DOWNLOAD_ERRORS = (
    OSError,
    requests.RequestException,
    aiohttp.ClientError,
    BadZipFile,
    ValueError,
    KeyError,
    cv2.error,
)


def write_atomic(path, data):
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_bytes(data)
    partial.replace(path)


def download_resumable(url, partial, size, title, progress=None):
    def received():
        return partial.stat().st_size if partial.is_file() else 0

    if partial.is_file() and partial.stat().st_size > size:
        partial.unlink()
    command = [
        "curl", "--fail", "--location", "--continue-at", "-",
        "--connect-timeout", "8", "--speed-limit", "1024", "--speed-time", "20",
        "--header", "Accept-Encoding: identity",
        "--silent", "--show-error", "--output", str(partial), url,
    ]
    report(progress, title, received(), size, "bytes", detail="Подключение")
    if received() == size:
        return
    if progress is None:
        print(f"{title} · {received() / 1e6:.1f}/{size / 1e6:.1f} МБ", flush=True)
    last_output = monotonic()
    for attempt in range(1, 4):
        start_size = received()
        with subprocess.Popen(command) as process:
            try:
                while process.poll() is None:
                    try:
                        process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        current = received()
                        detail = f"Попытка {attempt}/3"
                        if current == start_size:
                            detail += " · ожидание данных"
                        report(progress, title, current, size, "bytes", detail=detail)
                        if progress is None and monotonic() - last_output >= PROGRESS_INTERVAL:
                            print(f"{title} · {current / 1e6:.1f}/{size / 1e6:.1f} МБ · {detail}", flush=True)
                            last_output = monotonic()
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                raise
        if process.returncode == 0 and received() == size:
            report(progress, title, size, size, "bytes")
            return
        report(progress, title, received(), size, "bytes", detail=f"Сбой соединения · попытка {attempt}/3")
    raise OSError(f"{title}: получено {received() / 1e6:.1f}/{size / 1e6:.1f} МБ. Повтори запуск для докачки.")


def build_mask_index(cache_dir, source_split, index, progress=None):
    partial = cache_dir / f"{source_split}.csv.part"
    url = f"{ANNOTATIONS_URL}/{source_split}-annotations-object-segmentation.csv"
    response = requests.head(url, timeout=TIMEOUT)
    response.raise_for_status()
    size = int(response.headers["Content-Length"])
    expected_md5 = next(
        (value.strip().removeprefix("md5=") for value in response.headers.get("x-goog-hash", "").split(",")
         if value.strip().startswith("md5=")),
        None,
    )
    for attempt in range(2):
        download_resumable(url, partial, size, f"Метаданные {source_split}", progress)
        if expected_md5 is None:
            break
        with partial.open("rb") as metadata:
            checksum = base64.b64encode(hashlib.file_digest(metadata, "md5").digest()).decode()
        if checksum == expected_md5:
            break
        partial.unlink()
        if attempt:
            raise OSError(f"Контрольная сумма метаданных {source_split} не совпадает")
        print(f"Метаданные {source_split} · ошибка проверки, повторяю загрузку", flush=True)

    by_image = defaultdict(dict)
    if progress is None:
        print(f"Метаданные {source_split} · отбираю нужные классы", flush=True)
    report(progress, "Отбор классов из CSV", 0, size, "bytes")
    classes = {name.encode() for name in ALL_CLASSES}
    with partial.open("rb") as metadata:
        if not metadata.readline().startswith(b"MaskPath,ImageID,LabelName,"):
            raise ValueError(f"Неизвестный формат метаданных {partial}")
        for i, line in enumerate(metadata, start=1):
            mask_name, image_id, label, _ = line.split(b",", 3)
            if label in classes:
                by_image[image_id.decode()][mask_name.decode()] = label.decode()
            if i % 32768 == 0 and progress is not None:
                report(progress, "Отбор классов из CSV", metadata.tell(), size, "bytes")

    annotations = {image_id: list(masks.items()) for image_id, masks in by_image.items()}
    if not annotations:
        raise ValueError(f"В метаданных {source_split} отсутствуют нужные классы")
    write_atomic(index, json.dumps(annotations).encode("utf-8"))
    partial.unlink()


def load_annotations(output, source_split, classes, progress=None):
    def read_index(path):
        data = json.loads(path.read_bytes())
        if not isinstance(data, dict) or not data or any(
            not isinstance(image_id, str)
            or not isinstance(masks, list)
            or any(not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str) for item in masks)
            for image_id, masks in data.items()
        ):
            raise ValueError(f"Некорректный индекс {path}")
        return data

    legacy_index = output / ".metadata" / f"{source_split}.json"
    if classes == FOUR_CLASSES and legacy_index.is_file():
        try:
            data = read_index(legacy_index)
            if all(isinstance(class_id, int) and 0 <= class_id < len(classes)
                   for masks in data.values() for _, class_id in masks):
                return data
        except (OSError, ValueError):
            pass

    shared_cache = output.parent / ".open_images_metadata"
    shared_cache.mkdir(exist_ok=True)
    index = shared_cache / f"{source_split}-produce.json"
    with (shared_cache / f"{source_split}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            data = read_index(index)
            if any(not isinstance(label, str) or label not in ALL_CLASSES
                   for masks in data.values() for _, label in masks):
                raise ValueError(f"Некорректные классы в {index}")
        except (OSError, ValueError):
            partial = shared_cache / f"{source_split}.csv.part"
            legacy_partial = legacy_index.with_name(partial.name)
            if not partial.exists() and legacy_partial.is_file():
                legacy_partial.replace(partial)
            build_mask_index(shared_cache, source_split, index, progress)
            data = read_index(index)

    class_ids = {label: index for index, label in enumerate(classes)}
    annotations = {}
    for image_id, masks in data.items():
        instances = [
            (mask_name, class_ids[label])
            for mask_name, label in masks
            if label in class_ids and Path(mask_name).name not in EMPTY_SOURCE_MASKS
        ]
        if instances:
            annotations[image_id] = instances
    return annotations


def select_images(annotations, limit):
    if limit is None:
        return annotations

    image_ids = sorted(annotations)
    Random(42).shuffle(image_ids)
    selected = {}
    counts = Counter()
    for image_id in image_ids:
        instances = annotations[image_id]
        classes = {class_id for _, class_id in instances}
        if any(counts[class_id] < limit for class_id in classes):
            selected[image_id] = instances
            counts.update(classes)
    return selected


def polygon_from_mask(data):
    mask = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError("Не удалось декодировать PNG")

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) > 0:
            simplified = cv2.approxPolyDP(contour, 1.0, True)
            points = simplified if len(simplified) >= 3 else contour
            polygons.append(points.reshape(-1, 2))

    if polygons:
        polygon = polygons[0]
        for part in polygons[1:]:
            # Join disconnected parts with a bridge so the label remains one instance.
            distances = np.sum((polygon[:, None] - part[None, :]) ** 2, axis=2)
            start, end = np.unravel_index(distances.argmin(), distances.shape)
            loop = np.roll(part, -end, axis=0)
            polygon = np.concatenate((polygon[: start + 1], loop, loop[:1], polygon[start:]))
    else:
        x, y, width, height = cv2.boundingRect(mask)
        if not width or not height:
            raise ValueError("Маска не содержит пикселей объекта")
        polygon = np.array([[x, y], [x + width, y], [x + width, y + height], [x, y + height]])

    return polygon / np.array(mask.shape[::-1])


def file_stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def check_jpeg(data):
    if not data.startswith(b"\xff\xd8") or b"\xff\xd9" not in data[-4096:]:
        raise ValueError("Неполный JPEG")
    if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_COLOR_8) is None:
        raise ValueError("Не удалось декодировать JPEG")


def check_labels(path, expected):
    counts = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) < 7 or len(fields) % 2 != 1:
            raise ValueError(f"Некорректный полигон в {path}")
        class_id = int(fields[0])
        points = np.asarray(fields[1:], dtype=np.float64).reshape(-1, 2)
        if not np.all((points >= 0) & (points <= 1)):
            raise ValueError(f"Координаты вне кадра в {path}")
        counts[class_id] += 1
    if counts != expected:
        raise ValueError(f"Количество объектов в {path} не совпадает с метаданными")


def verified_pair(image_path, label_path, expected, receipt=None):
    try:
        stamp = [file_stamp(image_path), file_stamp(label_path), [list(item) for item in sorted(expected.items())]]
        if stamp != receipt:
            check_jpeg(image_path.read_bytes())
            check_labels(label_path, expected)
        return stamp
    except (OSError, ValueError, cv2.error):
        return None


def read_cached_asset(output, relative_path, check):
    roots = dict.fromkeys((output, *(output.parent / directory for directory, _ in PROFILES.values())))
    for root in roots:
        path = root / relative_path
        try:
            data = path.read_bytes()
            return path, data, check(data)
        except (OSError, ValueError, cv2.error):
            continue
    return None, None, None


def save_image(session, read_mask, output, split, image_id, instances):
    lines = []
    for mask_name, class_id in instances:
        mask_relative = Path("masks") / split / Path(mask_name).name
        mask_path = output / mask_relative
        cached_mask, data, polygon = read_cached_asset(output, mask_relative, polygon_from_mask)
        if cached_mask is None:
            data = read_mask(mask_name)
            polygon = polygon_from_mask(data)
        if cached_mask != mask_path:
            write_atomic(mask_path, data)
        coordinates = " ".join(f"{coordinate:.6f}" for coordinate in polygon.ravel())
        lines.append(f"{class_id} {coordinates}")

    image_relative = Path("images") / split / f"{image_id}.jpg"
    image_path = output / image_relative
    label_path = output / "labels" / split / f"{image_id}.txt"
    cached_image, image_bytes, _ = read_cached_asset(output, image_relative, check_jpeg)
    if cached_image is None:
        url = f"{IMAGES_URL}/{SOURCE_SPLITS[split]}/{image_path.name}"
        with session.get(url, timeout=TIMEOUT) as response:
            response.raise_for_status()
            image_bytes = response.content
        check_jpeg(image_bytes)
    if cached_image != image_path:
        write_atomic(image_path, image_bytes)
    write_atomic(label_path, ("\n".join(lines) + "\n").encode("utf-8"))


def download_shard(output, split, prefix, items, stop, saved=None):
    source_split = SOURCE_SPLITS[split]
    url = f"{ANNOTATIONS_URL}/{source_split}-masks/{source_split}-masks-{prefix}.zip"
    filesystem = fsspec.filesystem(
        "https",
        skip_instance_cache=True,
        client_kwargs={
            "timeout": aiohttp.ClientTimeout(total=60, sock_connect=15, sock_read=45),
            "trust_env": True,
        },
    )
    pending = dict(items)
    failures = {}
    with requests.Session() as session:
        retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        for attempt in range(3):
            if stop.is_set():
                break
            failures = {}
            try:
                with ExitStack() as resources:
                    archive = None

                    def read_mask(name):
                        nonlocal archive
                        if archive is None:
                            remote = resources.enter_context(filesystem.open(
                                url, "rb", block_size=64 * 1024, cache_type="readahead",
                            ))
                            archive = resources.enter_context(ZipFile(remote))
                        return archive.read(name)

                    for image_id, instances in pending.items():
                        if stop.is_set():
                            return failures
                        try:
                            save_image(session, read_mask, output, split, image_id, instances)
                            if saved is not None:
                                saved.put(image_id)
                        except DOWNLOAD_ERRORS as error:
                            failures[image_id] = str(error)
            except DOWNLOAD_ERRORS as error:
                failures = dict.fromkeys(pending, str(error))
            if not failures:
                break
            pending = {image_id: pending[image_id] for image_id in failures}
            if attempt < 2:
                stop.wait(2 ** attempt)
    return failures


def download_split(output, split, annotations, classes, limit, workers, progress=None):
    images_per_class = Counter()
    masks_per_class = Counter()
    for instances in annotations.values():
        masks_per_class.update(class_id for _, class_id in instances)
        images_per_class.update({class_id for _, class_id in instances})
    if progress is None:
        for class_id, name in enumerate(classes.values()):
            print(f"{split} · {name} · {images_per_class[class_id]} фото, {masks_per_class[class_id]} масок")

    for directory in ("images", "labels", "masks"):
        (output / directory / split).mkdir(parents=True, exist_ok=True)
    image_dir = output / "images" / split
    label_dir = output / "labels" / split

    selected = select_images(annotations, limit)
    checks_path = output / ".metadata" / f"{split}-verified.json"
    try:
        cached_checks = json.loads(checks_path.read_bytes())
    except (OSError, ValueError):
        cached_checks = {}
    previous = (
        cached_checks.get("pairs", {})
        if isinstance(cached_checks, dict) and cached_checks.get("version") == VERIFICATION_VERSION
        else {}
    )
    if not isinstance(previous, dict):
        previous = {}
    checks = {image_id: stamp for image_id, stamp in previous.items() if image_id not in selected}

    def check_item(item):
        image_id, instances = item
        stamp = verified_pair(
            image_dir / f"{image_id}.jpg", label_dir / f"{image_id}.txt",
            Counter(class_id for _, class_id in instances), previous.get(image_id),
        )
        return image_id, stamp

    def save_checks():
        write_atomic(checks_path, json.dumps({"version": VERIFICATION_VERSION, "pairs": checks}).encode())

    shards = defaultdict(dict)
    label = f"{split} · проверка фото и полигонов"
    if progress is None:
        print(f"{split} · проверка {len(selected)} фото и полигонов", flush=True)
    report(progress, label, 0, len(selected), "фото")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (image_id, stamp) in enumerate(pool.map(check_item, sorted(selected.items())), start=1):
            if stamp is None:
                shards[image_id[0]][image_id] = selected[image_id]
            else:
                checks[image_id] = stamp
            if i % 32 == 0:
                report(progress, label, i, len(selected), "фото")

    pending = sum(len(items) for items in shards.values())
    completed = len(selected) - pending
    if progress is None:
        print(f"{split} · {completed}/{len(selected)} прошли проверку, {pending} в загрузке", flush=True)
    save_checks()
    if not pending:
        report(progress, label, len(selected), len(selected), "фото")
        return 0

    failed = 0
    stop = Event()
    saved = SimpleQueue()
    received_ids = set()
    initial = completed
    label = f"{split} · докачка и пересборка"
    report(progress, label, initial, len(selected), "фото")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        unfinished = {
            pool.submit(download_shard, output, split, prefix, items, stop, saved if progress is not None else None): items
            for prefix, items in shards.items()
        }
        try:
            while unfinished:
                finished, _ = wait(unfinished, timeout=1 if progress is not None else PROGRESS_INTERVAL,
                                   return_when=FIRST_COMPLETED)
                while not saved.empty():
                    try:
                        received_ids.add(saved.get_nowait())
                    except Empty:
                        break
                for job in finished:
                    items = unfinished.pop(job)
                    failures = job.result()
                    for image_id in items.keys() - failures.keys():
                        _, stamp = check_item((image_id, selected[image_id]))
                        if stamp is None:
                            failures[image_id] = "Фото или разметка не прошли проверку после записи"
                        else:
                            checks[image_id] = stamp
                    for image_id, error in failures.items():
                        print(f"{split}/{image_id} · {error}", file=sys.stderr)
                    failed += len(failures)
                    completed += len(items) - len(failures)
                if finished:
                    save_checks()

                if progress is None:
                    print(f"{split} · готово {completed}/{len(selected)} фото ({completed / len(selected):.2%})", flush=True)
                else:
                    current = initial + len(received_ids) if unfinished else completed
                    report(progress, label, current, len(selected), "фото", detail=f"ошибок: {failed}" if failed else None)
        except BaseException:
            stop.set()
            raise
    return failed


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Нужно целое число больше нуля")
    return number


def download_dataset(profile, output=None, source="both", limit=None, workers=8, progress=None):
    cv2.setNumThreads(1)
    folder, classes = PROFILES[profile]
    output = (output or Path(__file__).resolve().with_name(folder)).resolve()
    cache_dir = output / ".metadata"
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (cache_dir / "download.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise OSError(f"Загрузка в {output} уже запущена") from None

        manifest = cache_dir / "classes.json"
        class_list = [list(item) for item in classes.items()]
        if manifest.is_file():
            if json.loads(manifest.read_text(encoding="utf-8")) != class_list:
                raise ValueError(f"В {output} уже записан другой набор классов. Укажи отдельную папку через --output.")
        elif classes != FOUR_CLASSES and any((output / "labels").glob("*/*.txt")):
            raise ValueError(f"В {output} есть разметка прежнего набора. Укажи отдельную папку через --output.")
        else:
            write_atomic(manifest, json.dumps(class_list, ensure_ascii=False).encode("utf-8"))

        splits = SOURCE_SPLITS if source == "both" else (source,)
        failed = 0
        for split in splits:
            annotations = load_annotations(output, SOURCE_SPLITS[split], classes, progress)
            failed += download_split(output, split, annotations, classes, limit, workers, progress)
        if failed:
            raise OSError(f"Не удалось сохранить {failed} фото. Повтори команду для продолжения.")

        if all(any((output / "images" / split).glob("*.jpg")) for split in SOURCE_SPLITS):
            names = "\n".join(
                f"  {index}: {json.dumps(name, ensure_ascii=False)}" for index, name in enumerate(classes.values())
            )
            path = json.dumps(str(output), ensure_ascii=False)
            yaml = f"path: {path}\ntrain: images/train\nval: images/val\nnames:\n{names}\n"
            write_atomic(output / "dataset.yaml", yaml.encode("utf-8"))
        if progress is None:
            print(f"Данные сохранены в {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description="Скачать фрукты и овощи с масками из Open Images V7.")
    parser.add_argument("--profile", choices=PROFILES, default="four", help="Набор классов")
    parser.add_argument("--list-classes", action="store_true", help="Показать классы выбранного набора")
    parser.add_argument("--output", type=Path, help="Папка датасета")
    parser.add_argument("--split", choices=("both", *SOURCE_SPLITS), default="both", help="Часть датасета")
    parser.add_argument("--limit-per-class", type=positive_int, help="Ограничить выборку для пробного запуска")
    parser.add_argument("--workers", type=positive_int, default=8, help="Число параллельных загрузок")
    args = parser.parse_args()
    if args.list_classes:
        for class_id, name in enumerate(PROFILES[args.profile][1].values()):
            print(f"{class_id:2}  {name}")
        return
    download_dataset(args.profile, args.output, args.split, args.limit_per_class, args.workers)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Загрузка остановлена. Повтори команду для продолжения.")
    except (*DOWNLOAD_ERRORS, subprocess.CalledProcessError) as error:
        sys.exit(str(error))

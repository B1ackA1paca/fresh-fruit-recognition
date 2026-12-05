#!/usr/bin/env python3
"""Готовит проверку на бытовых фонах с вырезками реальных фруктов."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from math import ceil, sqrt
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import monotonic

import cv2
import numpy as np
import yaml

from download_open_images import FOUR_CLASSES, write_atomic
from fruit_data import ensure_link, write_json
from fruit_inference import annotate_frame, located_masks
from fruit_metrics import Prediction, corrupt, read_frame
from fruit_progress import eta_text


NAMES = list(FOUR_CLASSES.values())
SIZE = 768
SPLITS = ("train", "val", "test")
FRUITS360 = Path(__file__).resolve().parent / "dataset/fruits-360_original-size/fruits-360-original-size"


@dataclass
class Cutout:
    source: str
    image: np.ndarray
    alpha: np.ndarray


@dataclass
class Instance:
    class_id: int
    source: str
    mask: np.ndarray
    original_area: int


def rasterize(row, shape):
    fields = row.split()
    points = np.asarray(fields[1:], dtype=np.float64).reshape(-1, 2)
    if len(points) < 3 or not np.isfinite(points).all() or (points < 0).any() or (points > 1).any():
        raise ValueError(f"Некорректный полигон · {row[:60]}")
    height, width = shape[:2]
    points = np.rint(points * [width, height]).astype(np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)
    return int(fields[0]), mask


def single_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 1 and len(contours[0]) >= 3 and cv2.contourArea(contours[0]) >= 25:
        return contours[0].reshape(-1, 2)
    return None


def donor_pool(view, held_out, rng):
    names = yaml.safe_load((view / "data.yaml").read_text())["names"]
    if names != NAMES:
        raise ValueError(f"Порядок классов донора отличается · {view}")
    paths = sorted((view / "labels/train").glob("*.txt"))
    rng.shuffle(paths)
    donors = {class_id: [] for class_id in range(len(NAMES))}
    for label in paths:
        image_path = view / "images/train" / label.with_suffix(".jpg").name
        if label.stem in held_out or image_path.resolve() in held_out:
            continue
        lines = label.read_text().splitlines()
        if not 1 <= len(lines) <= 5:
            continue
        for index, row in enumerate(lines):
            class_id = int(row.split()[0])
            if len(donors[class_id]) >= 36:
                continue
            image = read_frame(image_path, SIZE)
            _, mask = rasterize(row, image.shape)
            x, y, width, height = cv2.boundingRect(mask)
            if (
                min(x, y, mask.shape[1] - x - width, mask.shape[0] - y - height) < 5
                or min(width, height) < 27
                or cv2.countNonZero(mask) < 0.34 * width * height
                or single_contour(mask) is None
            ):
                continue
            crop = np.s_[y:y + height, x:x + width]
            alpha = mask[crop].astype(np.float32)
            donors[class_id].append(Cutout(f"{label.stem}#{index}", image[crop] * alpha[..., None], alpha))
            break
        if all(len(group) >= 36 for group in donors.values()):
            break
    if any(len(group) < 8 for group in donors.values()):
        raise ValueError("Недостаточно целых объектов всех четырёх классов")
    return donors


def white_matte_cutout(image, source):
    """Recover the silhouette on the white JPEG background of Fruits-360."""
    low = image.min(axis=2)
    white = ((low >= 240) & (image.max(axis=2) - low <= 16)).astype(np.uint8)
    # Padding lets the edge-connected matte be removed even when the tight crop touches the fruit.
    matte = cv2.copyMakeBorder(white, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    cv2.floodFill(matte, None, (0, 0), 2)
    foreground = (matte[1:-1, 1:-1] != 2).astype(np.uint8)
    count, components, stats, _ = cv2.connectedComponentsWithStats(foreground)
    if count < 2:
        return None
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    x, y, width, height, area = stats[largest]
    if (
        min(width, height) < 27
        or not 0.34 * width * height <= area <= 0.96 * foreground.size
        or area < 0.94 * cv2.countNonZero(foreground)
    ):
        return None
    crop = np.s_[y:y + height, x:x + width]
    mask = (components[crop] == largest).astype(np.uint8)
    if single_contour(mask) is None:
        return None
    alpha = mask.astype(np.float32)
    return Cutout(source, image[crop] * alpha[..., None], alpha)


def fruits360_donors(root, rng, views_per_class=48):
    def frame_order(path):
        rotation, _, number = path.stem.rpartition("_")
        return rotation, int(number) if number.isdecimal() else 0, path.name

    training = root / "Training" if (root / "Training").is_dir() else root
    groups = {name: [] for name in NAMES}
    for folder in sorted(training.iterdir()):
        words = folder.name.casefold().replace("_", " ").split()
        if folder.is_dir() and words and words[0] in groups and "peeled" not in words:
            images = sorted(
                (path for path in folder.glob("*.jpg") if path.is_file()),
                key=frame_order,
            )
            if images:
                groups[words[0]].append(images)

    donors = {}
    for class_id, name in enumerate(NAMES):
        samples = []
        from_groups = groups[name]
        if not from_groups:
            raise ValueError(f"В Fruits-360 нет класса {name} · {training}")
        rng.shuffle(from_groups)
        poses = ceil(views_per_class / len(from_groups))
        for pose in range(poses):
            for paths in from_groups:
                begin, end = pose * len(paths) // poses, (pose + 1) * len(paths) // poses
                window = paths[begin:end]
                for path in rng.sample(window, min(6, len(window))):
                    image = read_frame(path, SIZE)
                    candidate = white_matte_cutout(image, path.relative_to(training).as_posix())
                    if candidate is not None:
                        samples.append(candidate)
                        break
                if len(samples) >= views_per_class:
                    break
        if len(samples) < 8:
            raise ValueError(f"В Fruits-360 мало чистых силуэтов класса {name} · {len(samples)}")
        used = {Path(sample.source).parent.name for sample in samples}
        print(f"Fruits-360 · {name} · {len(samples)} вырезок из {len(used)} папок", flush=True)
        donors[class_id] = samples
    return donors


def transform(donor, target_size, angle):
    h, w = donor.alpha.shape
    transform = cv2.getRotationMatrix2D((w / 2, h / 2), angle, target_size / max(h, w))
    out_width, out_height = (np.ceil(np.abs(transform[:, :2]) @ [w, h]).astype(int) + 4).tolist()
    transform[:, 2] += [(out_width - w) / 2, (out_height - h) / 2]
    extent = (out_width, out_height)
    return cv2.warpAffine(donor.image, transform, extent), cv2.warpAffine(donor.alpha, transform, extent)


def place(frame, instances, class_id, donor, region, target_size, rng):
    image, alpha = transform(donor, target_size, rng.uniform(-24, 24))
    height, width = alpha.shape
    x1, y1, x2, y2 = region
    if width > x2 - x1 or height > y2 - y1:
        return False
    left = rng.randint(x1, x2 - width)
    top = rng.randint(y1, y2 - height)
    crop = np.s_[top:top + height, left:left + width]
    mask = (alpha >= 0.5).astype(np.uint8)
    area = cv2.countNonZero(mask)
    if single_contour(mask) is None:
        return False
    changes = []
    overlap = np.zeros_like(mask)
    for instance in instances:
        before = instance.mask[crop]
        occluded = before & mask
        if not occluded.any():
            continue
        overlap |= occluded
        visible = instance.mask.copy()
        visible[crop] &= 1 - mask
        if cv2.countNonZero(visible) < 0.55 * instance.original_area or single_contour(visible) is None:
            return False
        changes.append((instance, visible))
    if cv2.countNonZero(overlap) > 0.55 * area:
        return False
    for instance, visible in changes:
        instance.mask = visible

    pixels = frame[crop].astype(np.float32)
    tint = np.clip((pixels.mean(axis=(0, 1)) + 100) / 255, 0.72, 1.08)
    contact = cv2.GaussianBlur(alpha, (0, 0), sigmaX=max(1, target_size * 0.035))
    contact = cv2.warpAffine(
        contact, np.float32([[1, 0, target_size * 0.025], [0, 1, target_size * 0.04]]), (width, height),
    )
    pixels *= (1 - 0.26 * contact[..., None])
    frame[crop] = np.clip(pixels * (1 - alpha[..., None]) + image * tint, 0, 255).astype(np.uint8)
    whole_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    whole_mask[crop] = mask
    instances.append(Instance(class_id, donor.source, whole_mask, area))
    return True


def compose(background, zones, donors, count, rng):
    frame = background.copy()
    h, w = frame.shape[:2]
    region = [round(coord * side) for coord, side in zip(zones, (w, h, w, h), strict=True)]
    x1, y1, x2, y2 = region
    surface_size = min(x2 - x1, y2 - y1)
    instances = []
    classes = range(len(NAMES))
    if count > 12:
        classes = rng.sample(classes, rng.randint(1, 3))
    order = [classes[index % len(classes)] for index in range(count)]
    rng.shuffle(order)
    scale = min(1.0, sqrt(12 / count))
    minimum_size = 20 if count > 12 else 25
    for class_id in order:
        for attempt in range(48):
            proportion = rng.uniform(0.20, 0.37) if count <= 6 else rng.uniform(0.15, 0.27)
            size = max(minimum_size, round(proportion * surface_size * scale))
            if place(frame, instances, class_id, rng.choice(donors[class_id]), region, size, rng):
                break
        else:
            raise RuntimeError(f"Не удалось разместить {count} объектов в области {region}")
    return frame, instances


def object_count(variant, maximum, rng):
    if maximum > 12 and variant % 5 == 4:
        return rng.randint(13, maximum)
    if maximum >= 8 and variant % 3 == 2:
        return rng.randint(8, min(12, maximum))
    return rng.randint(3, min(6, maximum))


def labels_for(instances):
    lines = []
    for obj in instances:
        height, width = obj.mask.shape
        contour = single_contour(obj.mask)
        if contour is None:
            raise ValueError(f"Видимая маска не представима одним полигоном · {obj.source}")
        values = (contour / [width, height]).ravel()
        lines.append(f"{obj.class_id} " + " ".join(f"{value:.6f}" for value in values))
    return ("\n".join(lines) + "\n").encode()


def preview_pair(frame, instances, key):
    overlay = annotate_frame(
        frame, list(located_masks(Prediction(obj.class_id, 1.0, None, obj.mask) for obj in instances)), NAMES,
        show_scores=False,
    )
    pair = np.full((154, 354, 3), 24, dtype=np.uint8)
    for index, view in enumerate((frame, overlay)):
        height, width = view.shape[:2]
        scale = min(171 / width, 130 / height)
        resized = cv2.resize(view, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        rh, rw = resized.shape[:2]
        left, top = index * 177 + (177 - rw) // 2, (132 - rh) // 2
        pair[top:top + rh, left:left + rw] = resized
    cv2.putText(pair, key, (5, 147), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1, cv2.LINE_AA)
    return pair


def materialize(args, destination, output):
    cv2.setNumThreads(1)
    base, backgrounds = args.base.resolve(), args.backgrounds.resolve()
    config = yaml.safe_load((base / "data.yaml").read_text())
    if config["names"] != NAMES:
        raise ValueError(f"Порядок классов отличается · {base}")
    held_out = set()
    counts = {}
    for split in SPLITS:
        images = sorted((base / "images" / split).glob("*.jpg"))
        counts[split] = len(images)
        if not images:
            raise ValueError(f"Пустая выборка · {base}/{split}")
        if split != "train":
            held_out.update(image.stem for image in images)
            held_out.update(image.resolve() for image in images)

    scenes = yaml.safe_load(args.scenes.read_text())
    background_names = yaml.safe_load((backgrounds / "data.yaml").read_text())["names"]
    scene_paths = {}
    for scene, zones in scenes.items():
        image = backgrounds / "images/train" / f"{scene}.jpg"
        label = backgrounds / "labels/train" / f"{scene}.txt"
        classes = {background_names[int(row.split()[0])] for row in label.read_text().splitlines()}
        if not image.is_file() or image.stem in held_out or image.resolve() in held_out or classes.intersection(NAMES):
            raise ValueError(f"Фон пересекается с val, test или целевыми классами · {image}")
        if zones is not None and not (0 <= zones[0] < zones[2] <= 1 and 0 <= zones[1] < zones[3] <= 1):
            raise ValueError(f"Некорректная область · {scene}")
        scene_paths[scene] = image

    rng = Random(args.seed)
    print("Подбор целых донорских фруктов", flush=True)
    if args.donors is None:
        donor_root = args.fruits360.resolve()
        donors = fruits360_donors(donor_root, rng, args.donor_views)
        donor_origin = {
            "type": "fruits360", "author": "Mihai Oltean",
            "source": "https://github.com/fruits-360",
            "license": "https://creativecommons.org/licenses/by-sa/4.0/",
            "changes": "White background removal and compositing with generated instance masks",
        }
    else:
        donor_root = args.donors.resolve()
        donors = donor_pool(donor_root, held_out, rng)
        donor_origin = {"type": "yolo-polygons"}
    images_out, labels_out = output / "images/val", output / "labels/val"
    images_out.mkdir(parents=True)
    labels_out.mkdir(parents=True)

    manifest, cards, class_counts = [], [], Counter()
    composites = negatives = 0
    with_fruit = [scene for scene, zones in scenes.items() if zones is not None]
    wanted = len(with_fruit) * args.variants
    preview_indices = np.linspace(0, len(with_fruit) - 1, min(18, len(with_fruit)), dtype=int)
    preview_scenes = {with_fruit[index] for index in preview_indices}
    print(f"Готовые фото · train {counts['train']} · val {counts['val']} · test {counts['test']}", flush=True)
    started = monotonic()
    for i, (scene, zones) in enumerate(scenes.items(), 1):
        source = scene_paths[scene]
        name = f"household_negative_{scene}"
        ensure_link(source, images_out / f"{name}.jpg")
        write_atomic(labels_out / f"{name}.txt", b"")
        manifest.append({"image": name, "background": str(source), "objects": []})
        negatives += 1
        if zones is None:
            print(f"Синтетика · фон {i}/{len(scenes)} · проверенный негатив", flush=True)
            continue
        background = read_frame(source, SIZE)
        for variant in range(args.variants):
            count = object_count(variant, args.max_objects, rng)
            frame, instances = compose(background, zones, donors, count, rng)
            name = f"household_{scene}_{variant:02d}"
            noise_seed = rng.randrange(2**32) if variant % 5 in (1, 4) else None
            if noise_seed is None:
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 93])
                if not ok:
                    raise ValueError(f"Сбой JPEG · {name}")
                encoded = jpeg.tobytes()
            else:
                encoded = corrupt(frame, noise_seed, mild=True)
            write_atomic(images_out / f"{name}.jpg", encoded)
            write_atomic(labels_out / f"{name}.txt", labels_for(instances))
            manifest.append({
                "image": name, "background": str(source), "region": zones, "noise_seed": noise_seed,
                "objects": [
                    {"class": NAMES[obj.class_id], "donor": obj.source,
                     "visible": round(cv2.countNonZero(obj.mask) / obj.original_area, 3)}
                    for obj in instances
                ],
            })
            class_counts.update(NAMES[obj.class_id] for obj in instances)
            composites += 1
            if variant == (i - 1) % args.variants and scene in preview_scenes:
                preview = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
                cards.append(preview_pair(preview, instances, f"{i:02d} / {count} objects"))
        remaining = eta_text((monotonic() - started) * (wanted - composites) / composites)
        print(
            f"Синтетика · фон {i}/{len(scenes)} · {composites}/{wanted} композитов · осталось {remaining}",
            flush=True,
        )

    if cards:
        while len(cards) % 3:
            cards.append(np.full_like(cards[0], 24))
        canvas = np.vstack([np.hstack(cards[i:i + 3]) for i in range(0, len(cards), 3)])
        ok, preview = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 93])
        if not ok:
            raise ValueError("Сбой кодирования листа для проверки")
        write_atomic(output / "preview.jpg", preview.tobytes())
    write_atomic(output / "manifest.jsonl", "".join(json.dumps(row) + "\n" for row in manifest).encode())
    write_json(output / "composition.json", {
        "composites": composites, "negatives": negatives, "instances": class_counts,
        "seed": args.seed, "variants": args.variants, "base": str(base),
        "max_objects": args.max_objects,
        "backgrounds": str(backgrounds), "donors": str(donor_root), "donor_origin": donor_origin,
        "donor_views": {NAMES[class_id]: len(samples) for class_id, samples in donors.items()},
        "scenes": str(args.scenes.resolve()),
    })
    config = {"path": str(destination), "val": "images/val", "names": NAMES}
    write_atomic(output / "data.yaml", yaml.safe_dump(config, sort_keys=False).encode())
    write_json(output / "ready.json", {"val": composites + negatives})
    print(f"Готово · {composites} композитов · {negatives} негативов · {dict(class_counts)} · {destination}", flush=True)


def build(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Выбери новую папку для пилота · {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as staging:
        dataset = Path(staging) / "dataset"
        materialize(args, output, dataset)
        dataset.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Готовые train, val и test")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--fruits360", type=Path, default=FRUITS360, help="Папка Fruits-360 original-size")
    source.add_argument("--donors", type=Path, help="Подготовленный набор с YOLO-полигонами")
    parser.add_argument("--backgrounds", type=Path, required=True, help="Чистый train с фруктами и овощами")
    parser.add_argument("--scenes", type=Path, default=Path(__file__).with_name("household_scenes.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", type=int, default=10)
    parser.add_argument("--max-objects", type=int, default=12, help="Максимум фруктов в кадре")
    parser.add_argument("--donor-views", type=int, default=48, help="Число ракурсов Fruits-360 на класс")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.variants < 1:
        parser.error("--variants должен быть положительным")
    if args.max_objects < 3 or args.donor_views < 8:
        parser.error("--max-objects должен быть не меньше 3, --donor-views не меньше 8")
    build(args)

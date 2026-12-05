"""Постобработка и разбиение кадра для локальной детекции фруктов."""

from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np


SMALL_OBJECT_CONFIDENCE = 0.25
TILE_SIZE = 160
TILE_BATCH = 4
FRUIT_COLORS = {
    "apple": "#ff80bd",
    "orange": "#58a6ff",
    "banana": "#ffffff",
    "pear": "#bb8bff",
}
OUTLINE = (15, 20, 17)


@dataclass(slots=True)
class LocatedMask:
    class_id: int
    score: float
    box: tuple[int, int, int, int]
    mask: np.ndarray
    area: int
    detection_box: tuple[float, float, float, float] | None = None

    @property
    def display_box(self):
        return self.box if self.area else self.detection_box


def clip_detection_box(box, left, top, width, height):
    if box is None:
        return None
    coordinates = np.asarray(box)
    if coordinates.shape != (4,) or not np.isfinite(coordinates).all():
        return None
    x1, y1, x2, y2 = np.clip(coordinates, 0, [width, height, width, height])
    if x2 > x1 and y2 > y1:
        return (float(x1 + left), float(y1 + top), float(x2 + left), float(y2 + top))
    return None


def located_masks(predictions, left=0, top=0, *, image_shape=None, keep_box_only=False):
    """Keep the native detection box and crop the mask to its occupied rectangle."""
    for prediction in predictions:
        mask = prediction.mask.astype(np.uint8, copy=False)
        tile_height, tile_width = mask.shape
        detection_box = clip_detection_box(prediction.box, left, top, tile_width, tile_height)
        x, y, width, height = cv2.boundingRect(mask)
        if not width or not height:
            if keep_box_only and detection_box is not None:
                yield LocatedMask(
                    prediction.class_id, prediction.score, (left, top, left, top), mask[:0, :0], 0, detection_box,
                )
            continue
        if image_shape is not None:
            image_height, image_width = image_shape[:2]
            cut = (
                (left > 0 and x <= 1) or (top > 0 and y <= 1)
                or (left + tile_width < image_width and x + width >= tile_width - 1)
                or (top + tile_height < image_height and y + height >= tile_height - 1)
            )
            if cut:
                continue
        clip = mask[y:y + height, x:x + width].copy()
        yield LocatedMask(
            prediction.class_id, prediction.score,
            (left + x, top + y, left + x + width, top + y + height),
            clip, cv2.countNonZero(clip), detection_box,
        )


def overlapping_boxes(a, b):
    if a is None or b is None:
        return False
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection >= 0.50 * union


def mask_intersection(a, b):
    left = max(a.box[0], b.box[0])
    top = max(a.box[1], b.box[1])
    right = min(a.box[2], b.box[2])
    bottom = min(a.box[3], b.box[3])
    if left >= right or top >= bottom:
        return 0
    return np.count_nonzero(
        a.mask[top - a.box[1]:bottom - a.box[1], left - a.box[0]:right - a.box[0]]
        & b.mask[top - b.box[1]:bottom - b.box[1], left - b.box[0]:right - b.box[0]]
    )


def duplicate(a, b):
    if not a.area or not b.area:
        return overlapping_boxes(a.detection_box, b.detection_box)
    overlap = mask_intersection(a, b)
    smaller, larger = sorted((a.area, b.area))
    return overlap >= 0.50 * (a.area + b.area - overlap) or (
        smaller >= 0.20 * larger and overlap >= 0.85 * smaller
    )


def competing_labels(weaker, stronger):
    # RF-DETR can return several labels for the exact same box and mask.
    if weaker.detection_box is not None and weaker.detection_box == stronger.detection_box:
        if weaker.box == stronger.box and np.array_equal(weaker.mask, stronger.mask):
            return True
    if not weaker.area or not stronger.area or stronger.score - weaker.score < 0.15:
        return False
    overlap = mask_intersection(weaker, stronger)
    return overlap >= 0.80 * (weaker.area + stronger.area - overlap)


def suppress_duplicates(detections, *, exclusive_classes=False):
    by_class = {}
    kept = []
    for detection in sorted(detections, key=lambda item: item.score, reverse=True):
        same_class = by_class.setdefault(detection.class_id, [])
        if any(duplicate(detection, previous) for previous in same_class):
            continue
        if exclusive_classes and any(
            previous.class_id != detection.class_id and competing_labels(detection, previous)
            for previous in kept
        ):
            continue
        same_class.append(detection)
        kept.append(detection)
    return kept


def tile_starts(length, size):
    last = max(0, length - size)
    if last == 0:
        return (0,)
    steps = ceil(last / (size * 0.75))
    return tuple(round(index * last / steps) for index in range(steps + 1))


def tile_masks(segmenter, frame, positions):
    results = {}
    for start in range(0, len(positions), TILE_BATCH):
        batch = positions[start:start + TILE_BATCH]
        crops = [frame[top:top + TILE_SIZE, left:left + TILE_SIZE] for left, top in batch]
        predictions = segmenter.predict_batch(crops, threshold=SMALL_OBJECT_CONFIDENCE)
        for (left, top), predicted in zip(batch, predictions, strict=True):
            results[left, top] = list(located_masks(predicted, left, top, image_shape=frame.shape))
    return results


def detect_dense_fruit(segmenter, frame):
    """Scan all tiles only when probes find a cluster of small fruit."""
    height, width = frame.shape[:2]
    xs, ys = tile_starts(width, TILE_SIZE), tile_starts(height, TILE_SIZE)
    if len(xs) * len(ys) < 4:
        return []
    probe_x = sorted({xs[0], xs[len(xs) // 2], xs[-1]})
    probe_y = sorted({ys[0], ys[len(ys) // 2], ys[-1]})
    probes = tile_masks(segmenter, frame, [(x, y) for y in probe_y for x in probe_x])

    classes = {}
    for position, detections in probes.items():
        for detection in detections:
            left, top, right, bottom = detection.box
            if max(right - left, bottom - top) <= 64:
                classes.setdefault(detection.class_id, {}).setdefault(position, []).append(detection)
    dense_classes = {
        class_id for class_id, by_tile in classes.items()
        if len(by_tile) >= 4
        and len(suppress_duplicates(obj for group in by_tile.values() for obj in group)) >= 12
    }
    if not dense_classes:
        return []

    remaining = [(x, y) for y in ys for x in xs if (x, y) not in probes]
    probes.update(tile_masks(segmenter, frame, remaining))
    return [obj for group in probes.values() for obj in group if obj.class_id in dense_classes]


def class_colors(names):
    colors = []
    for index, name in enumerate(names):
        color = FRUIT_COLORS.get(name)
        if color:
            colors.append(tuple(bytes.fromhex(color[1:])[::-1]))
        else:
            colors.append(tuple(map(int, np.random.default_rng(index).integers(70, 256, 3))))
    return colors


def mask_polygons(detection):
    if not detection.area:
        return []
    left, top, _, _ = detection.box
    contours, _ = cv2.findContours(detection.mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        points = cv2.approxPolyDP(contour, 1.0, True).reshape(-1, 2)
        if len(points) < 3:
            points = contour.reshape(-1, 2)
        if len(points) >= 3:
            polygons.append((points + [left, top]).tolist())
    return polygons


def draw_labels(image, detections, names, colors, show_scores):
    height, width = image.shape[:2]
    scale = max(0.6, max(height, width) / 850)
    thickness = max(1, round(1.5 * scale))
    font = cv2.FONT_HERSHEY_SIMPLEX
    labels = []
    for detection in detections:
        label = names[detection.class_id]
        if show_scores:
            label += f" {detection.score:.0%}"
        left, top, right, bottom = map(round, detection.display_box)
        (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, thickness)
        label_width, label_height = text_width + 12, text_height + baseline + 6
        if label_width > width or label_height > height:
            continue
        for x, y in ((left, top - label_height - 2), (left, top + 2), (right - label_width, bottom + 2)):
            x = max(0, min(x, width - label_width))
            y = max(0, min(y, height - label_height))
            span = (x, y, x + label_width, y + label_height)
            if any(x < b[2] and span[2] > b[0] and y < b[3] and span[3] > b[1] for b in labels):
                continue
            labels.append(span)
            cv2.rectangle(image, (x, y), (span[2] - 1, span[3] - 1), colors[detection.class_id], -1)
            cv2.putText(image, label, (x + 6, y + text_height + 3), font, scale, OUTLINE, thickness, cv2.LINE_AA)
            break


def annotate_frame(frame, detections, names, *, show_scores=True):
    colors = class_colors(names)
    overlay = frame.copy()
    detailed = len(detections) <= 35
    for detection in reversed(detections):
        left, top, right, bottom = detection.box
        overlay[top:bottom, left:right][detection.mask != 0] = colors[detection.class_id]
    image = cv2.addWeighted(frame, 0.68, overlay, 0.32, 0)
    for detection in reversed(detections):
        left, top, _, _ = detection.box
        color = colors[detection.class_id]
        contours, _ = cv2.findContours(detection.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, OUTLINE, 4, cv2.LINE_AA, offset=(left, top))
        cv2.drawContours(image, contours, -1, color, 2, cv2.LINE_AA, offset=(left, top))
    if detailed:
        draw_labels(image, detections, names, colors, show_scores)
    return image


def annotate_boxes(frame, detections, names):
    colors = class_colors(names)
    image = frame.copy()
    height, width = image.shape[:2]
    thickness = max(2, round(max(height, width) / 350))
    for detection in reversed(detections):
        left, top, right, bottom = map(round, detection.display_box)
        left, top = min(left, width - 1), min(top, height - 1)
        right, bottom = min(right, width - 1), min(bottom, height - 1)
        color = colors[detection.class_id]
        cv2.rectangle(image, (left, top), (right, bottom), OUTLINE, thickness + 2, cv2.LINE_AA)
        cv2.rectangle(image, (left, top), (right, bottom), color, thickness, cv2.LINE_AA)
    if len(detections) <= 35:
        draw_labels(image, detections, names, colors, True)
    return image

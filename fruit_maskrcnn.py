"""Mask R-CNN на тех же фото и полигонах, что YOLO и RF-DETR."""

import csv
from time import monotonic

import cv2
import numpy as np
import torch
import yaml
from pycocotools import mask as coco_mask
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from fruit_metrics import read_frame


BASE_WEIGHTS = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT


def image_tensor(image):
    return torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div_(255)


def make_model(classes, size):
    return maskrcnn_resnet50_fpn_v2(
        weights=None, weights_backbone=None, num_classes=classes, min_size=size, max_size=size,
        box_score_thresh=0.001, rpn_post_nms_top_n_train=768, rpn_post_nms_top_n_test=512,
    )


def load_model(weights, size, pretrained):
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if pretrained:
        names = {i: name for i, name in enumerate(BASE_WEIGHTS.meta["categories"]) if name != "N/A"}
        model = make_model(len(BASE_WEIGHTS.meta["categories"]), size)
        model.load_state_dict(state)
    else:
        names = {i: name for i, name in enumerate(state["names"], start=1)}
        model = make_model(len(names) + 1, size)
        model.load_state_dict(state["model"])
    return model, names


class PolygonDataset(Dataset):
    def __init__(self, view, split, size):
        self.images = sorted((view / "images" / split).glob("*.jpg"))
        self.labels = view / "labels" / split
        self.size = size

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        frame = read_frame(path, self.size)
        height, width = frame.shape[:2]
        polygons, classes = [], []
        for line in (self.labels / f"{path.stem}.txt").read_text().splitlines():
            label, points = line.split(maxsplit=1)
            coordinates = np.fromstring(points, sep=" ", dtype=np.float64).reshape(-1, 2)
            polygons.append((coordinates * [width, height]).ravel().tolist())
            classes.append(int(label) + 1)
        encoded = coco_mask.frPyObjects(polygons, height, width) if polygons else []
        # Vectorized RLE area in pycocotools can overflow above 255 instances.
        bounds = coco_mask.toBbox(encoded) if encoded else np.empty((0, 4))
        valid = np.flatnonzero((bounds[:, 2] > 0) & (bounds[:, 3] > 0))
        masks = np.empty((0, height, width), dtype=np.uint8)
        boxes = bounds[valid].astype(np.float32)
        if valid.size:
            masks = coco_mask.decode([encoded[i] for i in valid]).transpose(2, 0, 1).copy()
        boxes[:, 2:] += boxes[:, :2]
        return image_tensor(frame), {
            "boxes": torch.from_numpy(boxes),
            "labels": torch.tensor([classes[i] for i in valid], dtype=torch.int64),
            "masks": torch.from_numpy(masks),
        }


def collate(batch):
    return tuple(zip(*batch))


def save_checkpoint(path, state):
    partial = path.with_suffix(path.suffix + ".part")
    torch.save(state, partial)
    partial.replace(path)


def train_maskrcnn(spec, weights, view, output, options, resume, progress=None):
    from torchmetrics.detection import MeanAveragePrecision

    from fruit_training import YOLO_VAL_AP, time_for_next_epoch

    output.mkdir(parents=True, exist_ok=True)
    names = yaml.safe_load((view / "data.yaml").read_text())["names"]
    torch.manual_seed(options["seed"])
    device = torch.device(options["device"])
    model, _ = load_model(weights, spec.image_size, pretrained=True)
    classes = len(names) + 1
    head = model.roi_heads
    head.box_predictor = FastRCNNPredictor(head.box_predictor.cls_score.in_features, classes)
    head.mask_predictor = MaskRCNNPredictor(head.mask_predictor.conv5_mask.in_channels, 256, classes)
    if options["freeze_backbone"]:
        model.backbone.requires_grad_(False)
    model.to(device)
    optimizer = torch.optim.SGD(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=0.002, momentum=0.9, weight_decay=0.0005,
    )
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start_epoch, best_ap, stale = 0, -1.0, 0
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        start_epoch, best_ap, stale = saved["epoch"] + 1, saved["best_ap"], saved["stale"]
        del saved

    workers = options["workers"]
    loader_args = {
        "batch_size": min(spec.batch, options["max_batch"]), "num_workers": workers,
        "pin_memory": amp, "persistent_workers": workers > 0, "collate_fn": collate,
    }
    train = DataLoader(PolygonDataset(view, "train", spec.image_size), shuffle=True, **loader_args)
    val = DataLoader(PolygonDataset(view, "val", spec.image_size), **loader_args)
    log_path = output / "results.csv"
    start = monotonic()
    offset = 0.0
    if resume and log_path.is_file():
        with log_path.open(newline="") as stream:
            past = [row for row in csv.DictReader(stream) if int(row["epoch"]) <= start_epoch]
        if past:
            offset = float(past[-1]["time"])
            with log_path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(past[0]))
                writer.writeheader()
                writer.writerows(past)

    best = output / "best.pth"
    for epoch in range(start_epoch, options["epochs"]):
        epoch_started = monotonic()
        model.train()
        loss_sum = 0.0
        if progress is not None:
            progress.update("train", 0, len(train), epoch, force=True)
        for i, (images, targets) in enumerate(train, start=1):
            optimizer.zero_grad(set_to_none=True)
            images = [image.to(device, non_blocking=amp) for image in images]
            targets = [{name: value.to(device, non_blocking=amp) for name, value in target.items()} for target in targets]
            with torch.autocast(device_type=device.type, enabled=amp):
                loss = sum(model(images, targets).values())
            loss_value = float(loss.detach())
            if not np.isfinite(loss_value):
                raise ValueError(f"Mask R-CNN · нечисловой loss на эпохе {epoch + 1}, батч {i}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss_value
            if progress is not None:
                progress.update("train", i, len(train), epoch)

        model.eval()
        metric = MeanAveragePrecision(iou_type="segm", backend="faster_coco_eval")
        if progress is not None:
            progress.update("val", 0, len(val), epoch, force=True)
        with torch.inference_mode():
            for i, (images, targets) in enumerate(val, start=1):
                predictions = model([image.to(device, non_blocking=amp) for image in images])
                metric.update(
                    [{"scores": pred["scores"].cpu(), "labels": pred["labels"].cpu(),
                      "masks": (pred["masks"][:, 0] >= 0.5).cpu()} for pred in predictions],
                    [{"labels": target["labels"], "masks": target["masks"].bool()} for target in targets],
                )
                if progress is not None:
                    progress.update("val", i, len(val), epoch)
        ap = float(metric.compute()["map"])
        improved = not best.is_file() or ap > best_ap
        best_ap, stale = (ap, 0) if improved else (best_ap, stale + 1)
        model_state = {"model": model.state_dict(), "names": names}
        if improved:
            save_checkpoint(best, model_state)
        save_checkpoint(output / "last.pth", {
            **model_state, "epoch": epoch, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "best_ap": best_ap, "stale": stale,
        })
        row = {
            "epoch": epoch + 1, "time": offset + monotonic() - start,
            "train/loss": loss_sum / len(train), YOLO_VAL_AP: ap,
        }
        with log_path.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        print(f"Mask R-CNN · эпоха {epoch + 1} · mask AP {ap:.3f}", flush=True)
        if stale >= options["patience"] or not time_for_next_epoch(options.get("stop_at"), monotonic() - epoch_started):
            break
    return best

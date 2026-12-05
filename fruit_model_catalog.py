"""Локальные варианты для проверки фотографий."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from download_open_images import FOUR_CLASSES, file_stamp
from fruit_data import read_json
from fruit_metrics import Segmenter
from fruit_training import MODELS, ROOT


RUNS = ROOT / "runs/fruit_experiments"
PILOT = RUNS / "pilot-f6288119c1b4504c"
FOUR = RUNS / "four"
NANO = "RF-DETR-Seg-N"
SMALL = "RF-DETR-Seg-S"
MEDIUM = "RF-DETR-Seg-M"
YOLO = "YOLO26s-Seg"
MASK_RCNN = "Mask-RCNN-R50-FPN-v2"
NAMES = list(FOUR_CLASSES.values())
RELEASE_WEIGHTS = ROOT / "weights/fresh-medium.pth"


@dataclass(frozen=True)
class Variant:
    key: str
    group: str
    label: str
    model: str
    weights: Path | None = None
    extra: bool = False
    pretrained: bool = False


def medium_checkpoint():
    if RELEASE_WEIGHTS.is_file():
        return RELEASE_WEIGHTS
    latest = read_json(RUNS / "medium_finetune/latest.json", {}).get("directory")
    if not latest:
        return None
    output = Path(latest)
    state = read_json(output / "status.json", {})
    if state.get("weights") and Path(state["weights"]).is_file():
        return Path(state["weights"])
    for request in sorted((FOUR / MEDIUM).glob("official-*/request.json")):
        experiment = read_json(request, {}).get("options", {}).get("experiment")
        if experiment == output.name:
            return request.parent / "fit/checkpoint_best_ema.pth"
    return None


def variants():
    from huggingface_hub import try_to_load_from_cache
    from rfdetr.assets.model_weights import get_model_cache_dir

    nano_group = "RF-DETR-Seg Nano"
    small_group = "RF-DETR-Seg Small"
    medium_group = "RF-DETR-Seg Medium"
    segment_runs = ROOT / "runs/segment"
    old_nano = FOUR / NANO / "aug-495bad88cad98e95/fit/checkpoint_best_total.pth"
    new_nano = FOUR / NANO / "official-414796e956d33c11/fit/checkpoint_best_total.pth"
    cached = ROOT / ".fruit_experiments/one-detector-check"
    entries = [
        Variant("nano-new", nano_group, "Свежий fine-tune · эпоха 3", NANO, new_nano),
        Variant("nano-previous", nano_group, "Первый полный прогон", NANO, old_nano),
        Variant("nano-pilot", nano_group, "Пилот", NANO,
                PILOT / NANO / "aug-ab225ab8cd2feff1/fit/checkpoint_best_total.pth"),
        Variant("nano-scratch", nano_group, "Со случайной инициализацией · лучший", NANO,
                FOUR / NANO / "scratch-c0969bafa59d89ff/fit/checkpoint_best_ema.pth"),
        Variant("small-full", small_group, "Полный прогон", SMALL,
                FOUR / SMALL / "aug-05ce7b2ae8964218/fit/checkpoint_best_total.pth"),
        Variant("small-pilot", small_group, "Пилот", SMALL,
                PILOT / SMALL / "aug-eae6c5129e4641e3/fit/checkpoint_best_total.pth"),
        Variant("medium-new", medium_group, "Свежий fine-tune · лучший на текущий момент", MEDIUM, medium_checkpoint()),
        Variant("medium-previous", medium_group, "Первый полный прогон", MEDIUM,
                FOUR / MEDIUM / "aug-38a910b19ceebf6b/fit/checkpoint_best_total.pth"),
        Variant("medium-pilot", medium_group, "Пилот", MEDIUM,
                PILOT / MEDIUM / "aug-3e8923e4a6430e78/fit/checkpoint_best_total.pth"),
        Variant("yolo-mild", YOLO, "Open Images · мягкий шум", YOLO,
                segment_runs / "yolo26s_four_all_mild/weights/best.pt"),
        Variant("yolo-standard", YOLO, "Open Images · стандартный прогон", YOLO,
                segment_runs / "fruits_yolo26s_local_val/weights/best.pt"),
        Variant("yolo-first", YOLO, "Ранний прогон · 70/30", YOLO,
                segment_runs / "fruits_yolo26s/weights/best.pt"),
        Variant("yolo-full", YOLO, "Полный прогон на общей выборке", YOLO,
                FOUR / YOLO / "clean-c0eee6da51192d58/fit/weights/best.pt"),
        Variant("yolo-pilot", YOLO, "Пилот", YOLO,
                PILOT / YOLO / "aug-0eecd07bbbfc83a3/fit/weights/best.pt"),
        Variant("maskrcnn-pilot", "Mask R-CNN", "Пилот", MASK_RCNN,
                PILOT / MASK_RCNN / "aug-a50912cd18e48c4d/fit/best.pth"),
        Variant("nano-epoch2", "Снимки Nano", "Свежий fine-tune · эпоха 2", NANO,
                cached / "nano-official-interim.pth", extra=True),
        Variant("nano-scratch-early", "Снимки Nano", "Со случайной инициализацией · ранний снимок", NANO,
                cached / "checkpoint_best_ema.pth", extra=True),
    ]
    rf_cache = Path(get_model_cache_dir())
    base_group = "Исходные COCO · без класса «груша»"
    for key, title, model in (("nano", nano_group, NANO), ("small", small_group, SMALL), ("medium", medium_group, MEDIUM)):
        entries.append(Variant(
            f"{key}-coco", base_group, title, model, rf_cache / MODELS[model].filename,
            extra=True, pretrained=True,
        ))
    entries.extend((
        Variant("yolo-coco", base_group, YOLO, YOLO, ROOT / MODELS[YOLO].filename, extra=True, pretrained=True),
        Variant("maskrcnn-coco", base_group, "Mask R-CNN", MASK_RCNN,
                ROOT / ".fruit_experiments/weights" / MODELS[MASK_RCNN].filename, extra=True, pretrained=True),
    ))
    available = {entry.key: entry for entry in entries if entry.weights and entry.weights.is_file()}
    if all(isinstance(try_to_load_from_cache(repo, "model.safetensors"), str) for repo in (
        "IDEA-Research/grounding-dino-tiny", "facebook/sam2.1-hiera-tiny",
    )):
        available["grounded-sam2"] = Variant("grounded-sam2", "Комбинированные", "Grounding DINO + SAM 2", "", extra=True)
    if "nano-coco" in available and "yolo-standard" in available:
        available["nano-yolo-pear"] = Variant("nano-yolo-pear", "Комбинированные",
                                             "Nano COCO + YOLO для груш", "", extra=True)
    return available


@lru_cache(maxsize=2)
def load_variant(variant, stamp, device):
    from benchmark_noise import GroundedSam, NoisyHybrid

    if variant.key == "grounded-sam2":
        return GroundedSam(device)
    if variant.key == "nano-yolo-pear":
        return NoisyHybrid(device)
    spec = MODELS[variant.model]
    if variant.pretrained and spec.rf_class:
        from rfdetr.assets.model_weights import validate_pretrain_weights

        validate_pretrain_weights(str(variant.weights), strict=True)
    model = Segmenter(spec, variant.weights, NAMES, device, pretrained=variant.pretrained)
    if tuple(file_stamp(variant.weights)) != stamp:
        raise RuntimeError("Чекпоинт обновился во время чтения")
    return model

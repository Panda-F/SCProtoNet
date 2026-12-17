"""Configuration dataclasses, dataset class maps, and YAML loader for SCProtoNet."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import yaml
except ImportError:
    yaml = None


COCO_CLASSES: Tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
    "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie",
    "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
)

COCO_LABEL_MAP: Dict[int, int] = {
    1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8,
    9: 9, 10: 10, 11: 11, 13: 12, 14: 13, 15: 14, 16: 15, 17: 16,
    18: 17, 19: 18, 20: 19, 21: 20, 22: 21, 23: 22, 24: 23, 25: 24,
    27: 25, 28: 26, 31: 27, 32: 28, 33: 29, 34: 30, 35: 31, 36: 32,
    37: 33, 38: 34, 39: 35, 40: 36, 41: 37, 42: 38, 43: 39, 44: 40,
    46: 41, 47: 42, 48: 43, 49: 44, 50: 45, 51: 46, 52: 47, 53: 48,
    54: 49, 55: 50, 56: 51, 57: 52, 58: 53, 59: 54, 60: 55, 61: 56,
    62: 57, 63: 58, 64: 59, 65: 60, 67: 61, 70: 62, 72: 63, 73: 64,
    74: 65, 75: 66, 76: 67, 77: 68, 78: 69, 79: 70, 80: 71, 81: 72,
    82: 73, 84: 74, 85: 75, 86: 76, 87: 77, 88: 78, 89: 79, 90: 80,
}

PASCAL_CLASSES: Tuple[str, ...] = (
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
)

CITYSCAPES_CLASSES: Tuple[str, ...] = (
    "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle",
)

# ImageNet BGR/RGB normalization (matches Swin-Tiny & YOLACT conventions)
NORM_MEAN = np.array([103.94, 116.78, 123.68], dtype=np.float32)
NORM_STD = np.array([57.38, 57.12, 58.40], dtype=np.float32)

# Vivid deterministic visualization palette (81 entries)
def build_palette(num_colors: int = 128) -> np.ndarray:
    rng = np.random.default_rng(42)
    base = np.array(
        [
            [0, 0, 0], [37, 99, 235], [5, 150, 105], [225, 29, 72], [217, 119, 6],
            [124, 58, 237], [8, 145, 178], [234, 88, 12], [79, 70, 229], [22, 163, 74],
            [192, 38, 211], [2, 132, 199], [202, 138, 4], [220, 38, 38], [13, 148, 136],
        ],
        dtype=np.uint8,
    )
    if num_colors <= len(base):
        return base[:num_colors]
    extra = rng.integers(45, 235, size=(num_colors - len(base), 3), dtype=np.uint8)
    return np.vstack([base, extra])


COLORS = build_palette(128)


@dataclass
class SCProtoNetConfig:
    """Unified configuration for SCProtoNet training, evaluation, and inference."""

    name: str = "scprotonet_swin_t_coco"
    # Model architecture
    backbone: str = "swin_tiny"  # swin_tiny | swin_small | resnet50 | resnet101
    backbone_weight: Optional[str] = None
    pretrained_backbone: bool = True
    drop_path_rate: float = 0.2
    fpn_channels: int = 256
    fusion_mode: str = "adaptive"  # adaptive | equal | concat | fpn_only
    use_c2_for_proto: bool = True
    use_scconv: bool = True
    use_dysample: bool = True
    dysample_groups: int = 4
    num_prototypes: int = 32
    use_semantic_loss: bool = True

    # Input & Anchor settings
    img_size: int = 544  # Must be divisible by 32
    strides: List[int] = field(default_factory=lambda: [8, 16, 32, 64, 128])
    base_scales: List[int] = field(default_factory=lambda: [24, 48, 96, 192, 384])
    aspect_ratios: List[float] = field(default_factory=lambda: [1.0, 0.5, 2.0])

    # Dataset
    dataset: str = "coco"  # coco | pascal | cityscapes | custom
    data_root: str = "data/coco2017"
    train_images: str = "train2017"
    train_ann: str = "annotations/instances_train2017.json"
    val_images: str = "val2017"
    val_ann: str = "annotations/instances_val2017.json"
    class_names: List[str] = field(default_factory=lambda: list(COCO_CLASSES))

    # Optimization (Paper Section IV.A.3)
    epochs: int = 36
    batch_size: int = 16
    num_workers: int = 8
    lr: float = 1e-4
    backbone_lr_mult: float = 0.5
    weight_decay: float = 0.05
    warmup_epochs: float = 2.0
    use_amp: bool = True
    use_ema: bool = True
    ema_decay: float = 0.9995
    multi_scale_expand: bool = True
    grad_clip_norm: float = 10.0

    # Loss & Matching
    pos_iou_thresh: float = 0.5
    neg_iou_thresh: float = 0.4
    conf_alpha: float = 1.0
    bbox_alpha: float = 1.5
    mask_alpha: float = 6.125
    dice_alpha: float = 1.0
    boundary_alpha: float = 0.5
    semantic_alpha: float = 1.0
    masks_to_train: int = 100

    # Inference / NMS
    nms_score_thresh: float = 0.05
    nms_iou_thresh: float = 0.5
    top_k: int = 200
    max_detections: int = 100
    traditional_nms: bool = False
    visual_thresh: float = 0.3

    @property
    def num_classes(self) -> int:
        return len(self.class_names) + 1  # +1 for background class 0

    @property
    def scales(self) -> List[int]:
        return [int(self.img_size / 544.0 * s) for s in self.base_scales]

    @property
    def continuous_id(self) -> Dict[int, int]:
        if self.dataset == "coco":
            return COCO_LABEL_MAP
        return {i + 1: i + 1 for i in range(len(self.class_names))}

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SCProtoNetConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SCProtoNetConfig":
        if yaml is None:
            raise ImportError("PyYAML is required to load YAML configs (`pip install pyyaml`).")
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if data.get("dataset") == "pascal" and "class_names" not in data:
            data["class_names"] = list(PASCAL_CLASSES)
        elif data.get("dataset") == "cityscapes" and "class_names" not in data:
            data["class_names"] = list(CITYSCAPES_CLASSES)
        return cls.from_dict(data)

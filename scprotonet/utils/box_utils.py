"""Bounding box, anchor generation, matching, GIoU, and mask cropping utilities."""

from __future__ import annotations

from itertools import product
from math import sqrt
from typing import List, Tuple

import torch


def box_iou(box_a: torch.Tensor, box_b: torch.Tensor) -> torch.Tensor:
    """Compute pairwise IoU between boxes in [x1, y1, x2, y2] format."""
    use_batch = box_a.dim() == 3
    if not use_batch:
        box_a = box_a.unsqueeze(0)
        box_b = box_b.unsqueeze(0)

    n, a, b = box_a.shape[0], box_a.shape[1], box_b.shape[1]
    ba = box_a[:, :, None, :].expand(n, a, b, 4)
    bb = box_b[:, None, :, :].expand(n, a, b, 4)

    max_xy = torch.minimum(ba[..., 2:], bb[..., 2:])
    min_xy = torch.maximum(ba[..., :2], bb[..., :2])
    inter = torch.clamp(max_xy - min_xy, min=0.0)
    inter_area = inter[..., 0] * inter[..., 1]

    area_a = torch.clamp(ba[..., 2] - ba[..., 0], min=0.0) * torch.clamp(ba[..., 3] - ba[..., 1], min=0.0)
    area_b = torch.clamp(bb[..., 2] - bb[..., 0], min=0.0) * torch.clamp(bb[..., 3] - bb[..., 1], min=0.0)
    union = torch.clamp(area_a + area_b - inter_area, min=1e-7)
    out = inter_area / union
    return out if use_batch else out.squeeze(0)


def generalized_box_iou_loss(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    """Element-wise GIoU loss for aligned [N, 4] boxes in [x1, y1, x2, y2] format."""
    x1 = torch.maximum(pred_boxes[:, 0], target_boxes[:, 0])
    y1 = torch.maximum(pred_boxes[:, 1], target_boxes[:, 1])
    x2 = torch.minimum(pred_boxes[:, 2], target_boxes[:, 2])
    y2 = torch.minimum(pred_boxes[:, 3], target_boxes[:, 3])
    inter = torch.clamp(x2 - x1, min=0.0) * torch.clamp(y2 - y1, min=0.0)

    area_p = torch.clamp(pred_boxes[:, 2] - pred_boxes[:, 0], min=0.0) * torch.clamp(
        pred_boxes[:, 3] - pred_boxes[:, 1], min=0.0
    )
    area_t = torch.clamp(target_boxes[:, 2] - target_boxes[:, 0], min=0.0) * torch.clamp(
        target_boxes[:, 3] - target_boxes[:, 1], min=0.0
    )
    union = torch.clamp(area_p + area_t - inter, min=1e-7)
    iou = inter / union

    cx1 = torch.minimum(pred_boxes[:, 0], target_boxes[:, 0])
    cy1 = torch.minimum(pred_boxes[:, 1], target_boxes[:, 1])
    cx2 = torch.maximum(pred_boxes[:, 2], target_boxes[:, 2])
    cy2 = torch.maximum(pred_boxes[:, 3], target_boxes[:, 3])
    c_area = torch.clamp(cx2 - cx1, min=0.0) * torch.clamp(cy2 - cy1, min=0.0) + 1e-7

    giou = iou - (c_area - union) / c_area
    return (1.0 - giou).sum()


def make_anchors(
    img_size: int,
    conv_h: int,
    conv_w: int,
    scale: int,
    aspect_ratios: List[float],
) -> List[float]:
    """Generate center-form [cx, cy, w, h] normalized prior anchors."""
    prior_data: List[float] = []
    for j, i in product(range(conv_h), range(conv_w)):
        cx = (i + 0.5) / conv_w
        cy = (j + 0.5) / conv_h
        for ar in aspect_ratios:
            r = sqrt(ar)
            w = scale * r / img_size
            h = scale / r / img_size
            prior_data.extend([cx, cy, w, h])
    return prior_data


def encode(matched: torch.Tensor, priors: torch.Tensor) -> torch.Tensor:
    """Encode ground-truth boxes [x1, y1, x2, y2] relative to priors [cx, cy, w, h]."""
    variances = (0.1, 0.2)
    g_cxcy = (matched[:, :2] + matched[:, 2:]) * 0.5 - priors[:, :2]
    g_cxcy = g_cxcy / (variances[0] * priors[:, 2:])
    g_wh = torch.clamp((matched[:, 2:] - matched[:, :2]) / priors[:, 2:], min=1e-5)
    g_wh = torch.log(g_wh) / variances[1]
    return torch.cat([g_cxcy, g_wh], dim=1)


def decode(loc: torch.Tensor, priors: torch.Tensor) -> torch.Tensor:
    """Decode predicted box offsets into [x1, y1, x2, y2] normalized coordinates."""
    variances = (0.1, 0.2)
    cxcy = priors[:, :2] + loc[:, :2] * variances[0] * priors[:, 2:]
    wh = priors[:, 2:] * torch.exp(torch.clamp(loc[:, 2:] * variances[1], max=4.0))
    boxes = torch.cat([cxcy - wh * 0.5, cxcy + wh * 0.5], dim=1)
    return boxes


@torch.no_grad()
def match(
    pos_iou_thresh: float,
    neg_iou_thresh: float,
    box_gt: torch.Tensor,
    anchors: torch.Tensor,
    class_gt: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign each prior anchor to its best-matching ground-truth box."""
    decoded_priors = torch.cat(
        (anchors[:, :2] - anchors[:, 2:] * 0.5, anchors[:, :2] + anchors[:, 2:] * 0.5), dim=1
    )
    overlaps = box_iou(box_gt, decoded_priors)  # [num_gt, num_anchors]

    _, gt_max_i = overlaps.max(dim=1)
    each_anchor_max, anchor_max_i = overlaps.max(dim=0)

    # Guarantee every GT box matches at least one anchor
    each_anchor_max.index_fill_(0, gt_max_i, 2.0)
    anchor_max_i[gt_max_i] = torch.arange(gt_max_i.size(0), device=anchors.device)

    anchor_max_gt = box_gt[anchor_max_i]
    conf = class_gt[anchor_max_i] + 1
    conf[each_anchor_max < pos_iou_thresh] = -1  # neutral
    conf[each_anchor_max < neg_iou_thresh] = 0   # background

    offsets = encode(anchor_max_gt, anchors)
    return offsets, conf, anchor_max_gt, anchor_max_i


def sanitize_coordinates(
    _x1: torch.Tensor, _x2: torch.Tensor, img_size: int, padding: int = 0
) -> Tuple[torch.Tensor, torch.Tensor]:
    _x1 = _x1 * img_size
    _x2 = _x2 * img_size
    x1 = torch.clamp(torch.minimum(_x1, _x2) - padding, min=0.0)
    x2 = torch.clamp(torch.maximum(_x1, _x2) + padding, max=float(img_size))
    return x1, x2


def crop(masks: torch.Tensor, boxes: torch.Tensor, padding: int = 1) -> torch.Tensor:
    """Zero out predicted mask activations outside predicted bounding boxes."""
    h, w, n = masks.size()
    x1, x2 = sanitize_coordinates(boxes[:, 0], boxes[:, 2], w, padding)
    y1, y2 = sanitize_coordinates(boxes[:, 1], boxes[:, 3], h, padding)

    rows = torch.arange(w, device=masks.device, dtype=x1.dtype).view(1, -1, 1).expand(h, w, n)
    cols = torch.arange(h, device=masks.device, dtype=x1.dtype).view(-1, 1, 1).expand(h, w, n)

    crop_mask = (
        (rows >= x1.view(1, 1, -1))
        & (rows < x2.view(1, 1, -1))
        & (cols >= y1.view(1, 1, -1))
        & (cols < y2.view(1, 1, -1))
    )
    return masks * crop_mask.to(masks.dtype)

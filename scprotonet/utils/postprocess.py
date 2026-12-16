"""Pure-PyTorch Fast NMS, mask assembly, and visualization utilities for SCProtoNet."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.ops as tv_ops

from scprotonet.config import COLORS, SCProtoNetConfig
from scprotonet.utils.box_utils import box_iou, crop, decode


def fast_nms(
    boxes: torch.Tensor,
    coefs: torch.Tensor,
    scores: torch.Tensor,
    cfg: SCProtoNetConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """YOLACT/SCProtoNet parallel Fast NMS on GPU/CPU."""
    scores, idx = scores.sort(dim=1, descending=True)
    idx = idx[:, : cfg.top_k]
    scores = scores[:, : cfg.top_k]

    num_classes, num_dets = idx.size()
    boxes = boxes[idx.reshape(-1), :].reshape(num_classes, num_dets, 4)
    coefs = coefs[idx.reshape(-1), :].reshape(num_classes, num_dets, -1)

    iou = box_iou(boxes, boxes)
    iou.triu_(diagonal=1)
    iou_max, _ = iou.max(dim=1)
    keep = iou_max <= cfg.nms_iou_thresh

    class_ids = torch.arange(num_classes, device=boxes.device)[:, None].expand_as(keep)
    class_ids, boxes, coefs, scores = class_ids[keep], boxes[keep], coefs[keep], scores[keep]

    scores, order = scores.sort(dim=0, descending=True)
    order = order[: cfg.max_detections]
    return boxes[order], coefs[order], class_ids[order], scores[: cfg.max_detections]


def traditional_nms(
    boxes: torch.Tensor,
    coefs: torch.Tensor,
    scores: torch.Tensor,
    cfg: SCProtoNetConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-class torchvision NMS (no Cython extension required)."""
    num_classes = scores.size(0)
    idx_lst, cls_lst, scr_lst = [], [], []
    scaled_boxes = boxes * cfg.img_size

    for cls_id in range(num_classes):
        cls_scores = scores[cls_id]
        mask = cls_scores > cfg.nms_score_thresh
        if not mask.any():
            continue
        inds = torch.nonzero(mask, as_tuple=False).squeeze(1)
        keep = tv_ops.nms(scaled_boxes[inds], cls_scores[inds], cfg.nms_iou_thresh)
        idx_lst.append(inds[keep])
        cls_lst.append(torch.full_like(keep, cls_id))
        scr_lst.append(cls_scores[inds[keep]])

    if not idx_lst:
        empty = torch.empty(0, device=boxes.device)
        return empty.view(0, 4), empty.view(0, coefs.size(-1)), empty.long(), empty

    all_idx = torch.cat(idx_lst, dim=0)
    all_cls = torch.cat(cls_lst, dim=0)
    all_scr = torch.cat(scr_lst, dim=0)

    all_scr, order = all_scr.sort(dim=0, descending=True)
    order = order[: cfg.max_detections]
    sel = all_idx[order]
    return boxes[sel], coefs[sel], all_cls[order], all_scr[: cfg.max_detections]


@torch.no_grad()
def postprocess(
    class_pred: torch.Tensor,
    box_pred: torch.Tensor,
    coef_pred: torch.Tensor,
    proto_out: torch.Tensor,
    anchors: torch.Tensor,
    img_h: int,
    img_w: int,
    cfg: SCProtoNetConfig,
    score_thresh: Optional[float] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Decode predictions, run NMS, linearly combine prototypes with mask coefficients,
    crop masks to boxes, and resize to original image shape (img_h, img_w).

    Returns:
        (class_ids [N], scores [N], boxes [N, 4] in pixels, binary_masks [N, H, W])
    """
    class_p = class_pred.squeeze(0).transpose(1, 0).contiguous()  # [C, num_anchors]
    box_p = box_pred.squeeze(0)
    coef_p = coef_pred.squeeze(0)
    proto_p = proto_out.squeeze(0)  # [Hp, Wp, k]

    # Exclude background class 0
    fg_scores = class_p[1:, :]
    max_scores, _ = fg_scores.max(dim=0)
    keep = max_scores > cfg.nms_score_thresh
    if not keep.any():
        return None, None, None, None

    scores_k = fg_scores[:, keep]
    boxes_k = torch.clamp(decode(box_p[keep], anchors[keep]), min=0.0, max=1.0)
    coefs_k = coef_p[keep]

    if cfg.traditional_nms:
        boxes_n, coefs_n, cls_ids, scores_n = traditional_nms(boxes_k, coefs_k, scores_k, cfg)
    else:
        boxes_n, coefs_n, cls_ids, scores_n = fast_nms(boxes_k, coefs_k, scores_k, cfg)

    if scores_n.numel() == 0:
        return None, None, None, None

    if score_thresh is not None and score_thresh > 0:
        vis_keep = scores_n >= score_thresh
        if not vis_keep.any():
            return None, None, None, None
        cls_ids = cls_ids[vis_keep]
        scores_n = scores_n[vis_keep]
        boxes_n = boxes_n[vis_keep]
        coefs_n = coefs_n[vis_keep]

    # Linear combination of prototypes and instance coefficients: sigma(P @ c^T)
    masks = torch.sigmoid(torch.matmul(proto_p, coefs_n.t()))
    masks = crop(masks, boxes_n)
    masks = masks.permute(2, 0, 1).contiguous()  # [N, Hp, Wp]

    ori_size = max(img_h, img_w)
    masks = F.interpolate(
        masks.unsqueeze(0), size=(ori_size, ori_size), mode="bilinear", align_corners=False
    ).squeeze(0)
    masks = masks > 0.5
    masks = masks[:, :img_h, :img_w]

    boxes_px = (boxes_n * ori_size).round().int()
    boxes_px[:, [0, 2]] = boxes_px[:, [0, 2]].clamp(0, img_w)
    boxes_px[:, [1, 3]] = boxes_px[:, [1, 3]].clamp(0, img_h)

    return cls_ids, scores_n, boxes_px, masks


def draw_predictions(
    img_bgr: np.ndarray,
    class_ids: Optional[torch.Tensor],
    scores: Optional[torch.Tensor],
    boxes: Optional[torch.Tensor],
    masks: Optional[torch.Tensor],
    class_names: list[str],
    mask_alpha: float = 0.45,
) -> np.ndarray:
    """Overlay translucent instance masks, crisp bounding boxes, and class labels."""
    canvas = img_bgr.copy()
    if class_ids is None or class_ids.numel() == 0:
        return canvas

    cls_np = class_ids.cpu().numpy().astype(int)
    scr_np = scores.cpu().numpy().astype(float)
    box_np = boxes.cpu().numpy().astype(int)
    msk_np = masks.cpu().numpy().astype(bool)

    overlay = canvas.astype(np.float32)
    for i in range(len(cls_np)):
        color = COLORS[(cls_np[i] + 1) % len(COLORS)].tolist()
        color_bgr = (color[2], color[1], color[0])
        m = msk_np[i]
        overlay[m] = overlay[m] * (1.0 - mask_alpha) + np.array(color_bgr, dtype=np.float32) * mask_alpha

    canvas = np.clip(overlay, 0, 255).astype(np.uint8)
    for i in range(len(cls_np)):
        color = COLORS[(cls_np[i] + 1) % len(COLORS)].tolist()
        color_bgr = (color[2], color[1], color[0])
        x1, y1, x2, y2 = box_np[i]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color_bgr, 2)
        name = class_names[cls_np[i]] if cls_np[i] < len(class_names) else str(cls_np[i])
        label = f"{name} {scr_np[i]:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(canvas, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color_bgr, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 3, max(th, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def visualize_prototypes(proto_out: torch.Tensor, save_path: str) -> None:
    """Save a 4x8 grid visualization of the 32 SCRPG prototype activation maps."""
    proto = proto_out.squeeze(0).detach().cpu().numpy()  # [H, W, K]
    h, w, k = proto.shape
    cols = 8
    rows = (k + cols - 1) // cols
    grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for idx in range(k):
        p = proto[:, :, idx]
        p = (p - p.min()) / (p.max() - p.min() + 1e-6)
        heat = cv2.applyColorMap((p * 255).astype(np.uint8), cv2.COLORMAP_WINTER)
        r, c = divmod(idx, cols)
        grid[r * h : (r + 1) * h, c * w : (c + 1) * w] = heat
    cv2.imwrite(save_path, grid)

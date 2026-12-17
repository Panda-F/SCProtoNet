#!/usr/bin/env python3
"""
Evaluate SCProtoNet on COCO val2017 using official pycocotools and measure inference FPS.

Example:
    python eval.py --config configs/scprotonet_swin_t_coco.yaml \
                   --weights runs/scprotonet_swin_t_coco/best.pth \
                   --data-root /path/to/coco2017
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader

from scprotonet.config import SCProtoNetConfig
from scprotonet.data import COCODetection, val_collate
from scprotonet.models import SCProtoNet
from scprotonet.utils.postprocess import postprocess


def _encode_rle(binary_mask: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(binary_mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


@torch.no_grad()
def evaluate_coco(
    model: SCProtoNet,
    cfg: SCProtoNetConfig,
    device: torch.device,
    max_images: int = -1,
    results_dir: str | Path = "runs/eval",
) -> Dict[str, float]:
    model.eval()
    dataset = COCODetection(cfg, mode="val")
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=min(4, cfg.num_workers), collate_fn=val_collate
    )

    rev_cat_map = {v - 1: k for k, v in cfg.continuous_id.items()}
    bbox_results, mask_results = [], []
    eval_img_ids = []

    total_time = 0.0
    timed_frames = 0
    total = len(loader) if max_images <= 0 else min(len(loader), max_images)

    for idx, (imgs, img_ids, img_hs, img_ws) in enumerate(loader):
        if max_images > 0 and idx >= max_images:
            break

        img_id = int(img_ids[0])
        img_h, img_w = int(img_hs[0]), int(img_ws[0])
        eval_img_ids.append(img_id)

        imgs = imgs.to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        class_p, box_p, coef_p, proto_p = model(imgs)
        cls_ids, scores, boxes, masks = postprocess(
            class_p, box_p, coef_p, proto_p, model.anchors, img_h, img_w, cfg
        )

        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if idx >= 5:  # Skip first 5 warmup frames
            total_time += dt
            timed_frames += 1

        if cls_ids is None or cls_ids.numel() == 0:
            continue

        cls_np = cls_ids.cpu().numpy().astype(int)
        scr_np = scores.cpu().numpy().astype(float)
        box_np = boxes.cpu().numpy().astype(float)
        msk_np = masks.cpu().numpy().astype(np.uint8)

        for j in range(len(cls_np)):
            x1, y1, x2, y2 = box_np[j]
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue
            cat_id = rev_cat_map.get(int(cls_np[j]), int(cls_np[j]) + 1)
            score = round(float(scr_np[j]), 5)
            bbox_results.append(
                {"image_id": img_id, "category_id": cat_id, "bbox": [x1, y1, w, h], "score": score}
            )
            mask_results.append(
                {
                    "image_id": img_id,
                    "category_id": cat_id,
                    "segmentation": _encode_rle(msk_np[j]),
                    "score": score,
                }
            )

        if (idx + 1) % 250 == 0 or (idx + 1) == total:
            fps_now = timed_frames / max(total_time, 1e-6)
            print(f"[Eval] {idx + 1}/{total} images | {fps_now:.1f} FPS", flush=True)

    fps = timed_frames / max(total_time, 1e-6)
    res_dir = Path(results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    bbox_json = res_dir / "bbox_detections.json"
    mask_json = res_dir / "mask_detections.json"
    bbox_json.write_text(json.dumps(bbox_results), encoding="utf-8")
    mask_json.write_text(json.dumps(mask_results), encoding="utf-8")

    metrics = {
        "box_ap": 0.0,
        "box_ap50": 0.0,
        "box_ap75": 0.0,
        "mask_ap": 0.0,
        "mask_ap50": 0.0,
        "mask_ap75": 0.0,
        "fps": fps,
    }
    if not bbox_results or not mask_results:
        print("[warn] No detections produced during evaluation.")
        return metrics

    gt = COCO(str(Path(cfg.data_root) / cfg.val_ann))

    coco_dt_box = gt.loadRes(str(bbox_json))
    ev_box = COCOeval(gt, coco_dt_box, "bbox")
    ev_box.params.imgIds = eval_img_ids
    ev_box.evaluate()
    ev_box.accumulate()
    ev_box.summarize()
    metrics["box_ap"] = float(ev_box.stats[0])
    metrics["box_ap50"] = float(ev_box.stats[1])
    metrics["box_ap75"] = float(ev_box.stats[2])

    coco_dt_mask = gt.loadRes(str(mask_json))
    ev_mask = COCOeval(gt, coco_dt_mask, "segm")
    ev_mask.params.imgIds = eval_img_ids
    ev_mask.evaluate()
    ev_mask.accumulate()
    ev_mask.summarize()
    metrics["mask_ap"] = float(ev_mask.stats[0])
    metrics["mask_ap50"] = float(ev_mask.stats[1])
    metrics["mask_ap75"] = float(ev_mask.stats[2])
    return metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SCProtoNet COCO Evaluation")
    p.add_argument("--config", type=str, default="configs/scprotonet_swin_t_coco.yaml")
    p.add_argument("--weights", type=str, required=True)
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--img-size", type=int, default=None)
    p.add_argument("--traditional-nms", action="store_true", help="Use per-class torchvision NMS.")
    p.add_argument("--max-images", type=int, default=-1)
    p.add_argument("--output-dir", type=str, default="runs/eval")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = SCProtoNetConfig.from_yaml(args.config)
    if args.data_root is not None:
        cfg.data_root = args.data_root
    if args.img_size is not None:
        cfg.img_size = args.img_size
    if args.traditional_nms:
        cfg.traditional_nms = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SCProtoNet(cfg).to(device)
    model.load_weights(args.weights, strict=False)
    metrics = evaluate_coco(model, cfg, device=device, max_images=args.max_images, results_dir=args.output_dir)
    print(json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=2))


if __name__ == "__main__":
    main()

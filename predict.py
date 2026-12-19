#!/usr/bin/env python3
"""
Run SCProtoNet instance segmentation on images or directories (local weights or Hugging Face Hub).

Examples:
    python predict.py --weights runs/scprotonet_swin_t_coco/best.pth --source demo.jpg --output out.jpg
    python predict.py --hf-repo Arkanaa/SCProtoNet --source demo.jpg --output out.jpg --save-prototypes
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import torch

from scprotonet.config import SCProtoNetConfig
from scprotonet.data.augmentations import val_aug
from scprotonet.models import SCProtoNet
from scprotonet.utils.postprocess import draw_predictions, postprocess, visualize_prototypes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SCProtoNet Inference")
    p.add_argument("--config", type=str, default="configs/scprotonet_swin_t_coco.yaml")
    p.add_argument("--weights", type=str, default=None, help="Local .pth or .safetensors checkpoint.")
    p.add_argument("--hf-repo", type=str, default=None, help="Hugging Face repo ID (e.g., Arkanaa/SCProtoNet).")
    p.add_argument("--hf-file", type=str, default="scprotonet_swin_t_704_coco.safetensors")
    p.add_argument("--hf-config", type=str, default="config.json")
    p.add_argument("--source", type=str, required=True, help="Image file or folder.")
    p.add_argument("--output", type=str, default="outputs/pred.jpg", help="Output file or folder.")
    p.add_argument("--score-thresh", type=float, default=0.3)
    p.add_argument("--save-prototypes", action="store_true", help="Also save 32 SCRPG prototype maps.")
    return p.parse_args()


@torch.no_grad()
def run_image(
    model: SCProtoNet,
    cfg: SCProtoNetConfig,
    img_path: Path,
    out_path: Path,
    device: torch.device,
    score_thresh: float,
    save_prototypes: bool,
) -> None:
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")
    img_h, img_w = img_bgr.shape[:2]

    norm_img = val_aug(img_bgr, cfg.img_size)
    tensor = torch.from_numpy(norm_img).permute(2, 0, 1).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    class_p, box_p, coef_p, proto_p = model(tensor)
    cls_ids, scores, boxes, masks = postprocess(
        class_p, box_p, coef_p, proto_p, model.anchors, img_h, img_w, cfg, score_thresh=score_thresh
    )
    ms = (time.perf_counter() - t0) * 1000.0

    vis = draw_predictions(img_bgr, cls_ids, scores, boxes, masks, cfg.class_names)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)

    n_det = 0 if cls_ids is None else int(cls_ids.numel())
    print(f"[Predict] {img_path.name} -> {out_path} ({n_det} instances, {ms:.1f} ms)")

    if save_prototypes:
        proto_path = out_path.with_name(f"{out_path.stem}_prototypes.png")
        visualize_prototypes(proto_p, str(proto_path))
        print(f"[Prototypes] Saved -> {proto_path}")


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.hf_repo:
        model = SCProtoNet.from_pretrained(
            args.hf_repo,
            filename=args.hf_file,
            config_filename=args.hf_config,
            device=str(device),
        )
        cfg = model.cfg
    else:
        cfg = SCProtoNetConfig.from_yaml(args.config)
        model = SCProtoNet(cfg).to(device).eval()
        if args.weights:
            model.load_weights(args.weights, strict=False)

    src = Path(args.source)
    dst = Path(args.output)
    if src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        imgs = sorted(p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        for p in imgs:
            run_image(model, cfg, p, dst / p.name, device, args.score_thresh, args.save_prototypes)
    else:
        run_image(model, cfg, src, dst, device, args.score_thresh, args.save_prototypes)


if __name__ == "__main__":
    main()

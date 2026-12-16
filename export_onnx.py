#!/usr/bin/env python3
"""Export trained SCProtoNet checkpoint to ONNX format."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from scprotonet.config import SCProtoNetConfig
from scprotonet.models import SCProtoNet


def main() -> None:
    p = argparse.ArgumentParser(description="Export SCProtoNet to ONNX")
    p.add_argument("--config", type=str, default="configs/scprotonet_swin_t_coco.yaml")
    p.add_argument("--weights", type=str, default=None)
    p.add_argument("--output", type=str, default="weights/scprotonet_swin_t_coco.onnx")
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()

    cfg = SCProtoNetConfig.from_yaml(args.config)
    model = SCProtoNet(cfg).eval()
    if args.weights:
        model.load_weights(args.weights, strict=False)

    dummy = torch.randn(1, 3, cfg.img_size, cfg.img_size)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        opset_version=args.opset,
        input_names=["images"],
        output_names=["class_probs", "boxes", "mask_coeffs", "prototypes"],
        dynamic_axes={"images": {0: "batch"}},
    )
    print(f"[ONNX] Exported SCProtoNet -> {out_path}")


if __name__ == "__main__":
    main()

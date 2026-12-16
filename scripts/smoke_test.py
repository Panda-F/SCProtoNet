#!/usr/bin/env python3
"""
End-to-end smoke test verifying SCProtoNet forward, backward, loss, postprocessing,
all ablation modes, and GPU FPS benchmark (when CUDA is available).
"""

from __future__ import annotations

import time

import torch

from scprotonet.config import SCProtoNetConfig
from scprotonet.models import SCProtoNet
from scprotonet.utils.postprocess import postprocess


def run_smoke_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== SCProtoNet Smoke Test (device={device}) ===")

    # 1. Full SCProtoNet (Swin-Tiny + Sim-BFF adaptive + SCRPG)
    cfg = SCProtoNetConfig(img_size=544, pretrained_backbone=False)
    model = SCProtoNet(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[1/4] Built Full SCProtoNet (Swin-Tiny): {total_params:.2f}M params, {model.anchors.size(0)} anchors")

    # 2. Training forward + backward step
    model.train()
    imgs = torch.randn(2, 3, 544, 544, device=device)
    targets = [
        torch.tensor([[0.1, 0.1, 0.5, 0.6, 0.0], [0.4, 0.3, 0.85, 0.9, 15.0]], device=device),
        torch.tensor([[0.2, 0.2, 0.7, 0.8, 2.0]], device=device),
    ]
    masks = [
        torch.randint(0, 2, (2, 544, 544), dtype=torch.float32, device=device),
        torch.randint(0, 2, (1, 544, 544), dtype=torch.float32, device=device),
    ]
    losses = model(imgs, targets, masks)
    losses["loss_total"].backward()
    assert torch.isfinite(losses["loss_total"]), f"Non-finite loss: {losses}"
    print(
        "[2/4] Train forward+backward OK | "
        + ", ".join(f"{k}={v.item():.3f}" for k, v in losses.items())
    )

    # 3. Inference + Fast NMS + Mask Assembly
    model.eval()
    with torch.no_grad():
        cls_p, box_p, coef_p, proto_p = model(imgs[:1])
        assert proto_p.shape == (1, 136, 136, 32), f"Unexpected proto shape: {proto_p.shape}"
        cls_ids, scores, boxes, pred_masks = postprocess(
            cls_p, box_p, coef_p, proto_p, model.anchors, 480, 640, cfg
        )
    print(
        f"[3/4] Eval + Postprocess OK | proto={tuple(proto_p.shape)} | "
        f"dets={0 if cls_ids is None else cls_ids.numel()}"
    )

    # 4. Ablation variants verification
    variants = [
        ("w/o SCRPG", dict(use_scconv=False, use_dysample=False)),
        ("w/o DySample", dict(use_scconv=True, use_dysample=False)),
        ("w/o Sim-BFF (FPN only)", dict(fusion_mode="fpn_only")),
        ("Sim-BFF Concat", dict(fusion_mode="concat")),
        ("Sim-BFF Equal", dict(fusion_mode="equal")),
    ]
    with torch.no_grad():
        x_small = torch.randn(1, 3, 256, 256, device=device)
        for name, kw in variants:
            vcfg = SCProtoNetConfig(img_size=256, pretrained_backbone=False, **kw)
            vm = SCProtoNet(vcfg).to(device).eval()
            out = vm(x_small)
            assert out[3].shape == (1, 64, 64, 32)
            print(f"    ✓ Ablation '{name}' passed ({sum(p.numel() for p in vm.parameters())/1e6:.2f}M params)")

    # 5. Quick FPS measurement if on CUDA
    if device.type == "cuda":
        x_bench = torch.randn(1, 3, 544, 544, device=device)
        with torch.no_grad():
            for _ in range(10):
                model(x_bench)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_runs = 50
            for _ in range(n_runs):
                model(x_bench)
            torch.cuda.synchronize()
            fps = n_runs / (time.perf_counter() - t0)
        print(f"[4/4] CUDA Inference Speed (544x544, FP32): {fps:.1f} FPS")
    else:
        print("[4/4] Smoke test completed on CPU.")


if __name__ == "__main__":
    run_smoke_test()

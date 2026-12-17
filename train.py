#!/usr/bin/env python3
"""
Train SCProtoNet on COCO (or custom COCO-format instance segmentation datasets).

Single GPU:
    python train.py --config configs/scprotonet_swin_t_coco.yaml --data-root /path/to/coco2017

Multi-GPU (DDP):
    torchrun --nproc_per_node=2 train.py --config configs/scprotonet_swin_t_coco.yaml --data-root /path/to/coco2017
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from eval import evaluate_coco
from scprotonet.config import SCProtoNetConfig
from scprotonet.data import COCODetection, train_collate
from scprotonet.models import SCProtoNet


class ModelEMA:
    """Exponential Moving Average of model weights (zero inference overhead)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.9995) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        self.updates = 0
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 2000.0))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SCProtoNet Training")
    p.add_argument("--config", type=str, default="configs/scprotonet_swin_t_coco.yaml")
    p.add_argument("--data-root", type=str, default=None, help="Override dataset root directory.")
    p.add_argument("--output-dir", type=str, default="runs/scprotonet_swin_t_coco")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--img-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training state.")
    p.add_argument("--init-weights", type=str, default=None, help="Load pretrained SCProtoNet weights for fine-tuning (fresh schedule).")
    p.add_argument("--backbone-weight", type=str, default=None, help="Optional local pretrained backbone.")
    p.add_argument("--no-amp", action="store_true", help="Disable mixed precision.")
    p.add_argument("--no-ema", action="store_true", help="Disable Model EMA.")
    p.add_argument("--traditional-nms", action="store_true", help="Use per-class torchvision NMS during eval.")
    p.add_argument("--val-every", type=int, default=2, help="Run COCO val every N epochs.")
    p.add_argument("--val-max-images", type=int, default=-1, help="Limit val images for quick checks.")
    p.add_argument("--max-steps", type=int, default=-1, help="Optional cap on training steps for debugging.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def setup_distributed() -> tuple[bool, int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


def build_optimizer(model: SCProtoNet, cfg: SCProtoNetConfig) -> torch.optim.Optimizer:
    backbone_decay, backbone_no_decay, head_decay, head_no_decay = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = (
            param.ndim == 1
            or name.endswith(".bias")
            or "norm" in name
            or "relative_position_bias_table" in name
            or "fusion_logits" in name
        )
        if name.startswith("backbone."):
            (backbone_no_decay if is_no_decay else backbone_decay).append(param)
        else:
            (head_no_decay if is_no_decay else head_decay).append(param)

    param_groups = [
        {"params": backbone_decay, "lr": cfg.lr * cfg.backbone_lr_mult, "weight_decay": cfg.weight_decay},
        {"params": backbone_no_decay, "lr": cfg.lr * cfg.backbone_lr_mult, "weight_decay": 0.0},
        {"params": head_decay, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
        {"params": head_no_decay, "lr": cfg.lr, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=cfg.lr, weight_decay=cfg.weight_decay)


def adjust_lr(optimizer: torch.optim.Optimizer, step: int, total_steps: int, warmup_steps: int, base_lrs: list[float]) -> float:
    if step < warmup_steps:
        scale = float(step + 1) / float(max(1, warmup_steps))
    else:
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        scale = 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    for pg, base_lr in zip(optimizer.param_groups, base_lrs):
        pg["lr"] = base_lr * scale
    return optimizer.param_groups[-1]["lr"]


def main() -> None:
    args = parse_args()
    is_ddp, rank, world_size, local_rank = setup_distributed()
    is_main = rank == 0

    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)
        cudnn.benchmark = True

    cfg = SCProtoNetConfig.from_yaml(args.config)
    if args.data_root is not None:
        cfg.data_root = args.data_root
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.img_size is not None:
        cfg.img_size = args.img_size
    if args.lr is not None:
        cfg.lr = args.lr
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers
    if args.backbone_weight is not None:
        cfg.backbone_weight = args.backbone_weight
    if args.no_amp:
        cfg.use_amp = False
    if args.no_ema:
        cfg.use_ema = False
    if args.traditional_nms:
        cfg.traditional_nms = True

    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    model = SCProtoNet(cfg)

    start_epoch = 0
    best_mask_ap = 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)
        start_epoch = ckpt.get("epoch", 0)
        best_mask_ap = ckpt.get("best_mask_ap", 0.0)
        if is_main:
            print(f"[Resume] Loaded {args.resume} (epoch={start_epoch}, best_mask_ap={best_mask_ap:.2f})")
    elif args.init_weights:
        model.load_weights(args.init_weights, strict=False)
        if is_main:
            print(f"[FineTune] Initialized SCProtoNet weights from {args.init_weights}")
    elif cfg.pretrained_backbone:
        model.init_backbone(cfg.backbone_weight)

    model.to(device)
    ema = ModelEMA(model, decay=cfg.ema_decay) if (cfg.use_ema and is_main) else None
    optimizer = build_optimizer(model, cfg)
    base_lrs = [pg["lr"] for pg in optimizer.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.use_amp and device.type == "cuda"))

    if args.resume and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if args.resume and ema is not None and "ema" in ckpt:
        ema.ema.load_state_dict(ckpt["ema"], strict=False)

    if is_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    train_dataset = COCODetection(cfg, mode="train")
    bs_per_gpu = max(1, cfg.batch_size // world_size)
    sampler = DistributedSampler(train_dataset, shuffle=True) if is_ddp else None
    loader = DataLoader(
        train_dataset,
        batch_size=bs_per_gpu,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=train_collate,
        drop_last=True,
    )

    steps_per_epoch = len(loader)
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = int(cfg.warmup_epochs * steps_per_epoch)
    global_step = start_epoch * steps_per_epoch

    if is_main:
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(
            f"[SCProtoNet] Starting training: {cfg.name} | params={n_params:.2f}M | "
            f"epochs={cfg.epochs} | bs={cfg.batch_size} | steps/epoch={steps_per_epoch} | device={device}"
        )

    writer = None
    if is_main:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=str(out_dir / "tb"))
        except ImportError:
            pass

    for epoch in range(start_epoch, cfg.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        t_epoch = time.time()

        for it, (images, targets, masks) in enumerate(loader):
            cur_lr = adjust_lr(optimizer, global_step, total_steps, warmup_steps, base_lrs)
            images = images.to(device, non_blocking=True)
            targets = [t.to(device, non_blocking=True) for t in targets]
            masks = [m.to(device, non_blocking=True) for m in masks]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(cfg.use_amp and device.type == "cuda")):
                losses = model(images, targets, masks)
                loss_total = losses["loss_total"]

            if not torch.isfinite(loss_total):
                if is_main:
                    print(f"[warn] Non-finite loss at step {global_step}, skipping update.")
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                continue

            scaler.scale(loss_total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model.module if is_ddp else model)

            if is_main and (global_step % 50 == 0 or it == steps_per_epoch - 1):
                elapsed = time.time() - t_epoch
                eta_s = (total_steps - global_step - 1) * (elapsed / max(1, it + 1))
                eta = str(datetime.timedelta(seconds=int(eta_s)))
                print(
                    f"Epoch [{epoch + 1}/{cfg.epochs}] Step [{it + 1}/{steps_per_epoch}] "
                    f"lr={cur_lr:.2e} | total={loss_total.item():.3f} "
                    f"(cls={losses['loss_class'].item():.3f}, box={losses['loss_box'].item():.3f}, "
                    f"mask={losses['loss_mask'].item():.3f}, sem={losses['loss_semantic'].item():.3f}) "
                    f"| ETA {eta}",
                    flush=True,
                )
                if writer is not None:
                    for k, v in losses.items():
                        writer.add_scalar(f"train/{k}", v.item(), global_step)
                    writer.add_scalar("train/lr", cur_lr, global_step)

            global_step += 1
            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        raw_model = model.module if is_ddp else model
        eval_model = ema.ema if ema is not None else raw_model
        if is_main:
            latest_ckpt = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "best_mask_ap": best_mask_ap,
                "config": cfg.to_dict(),
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }
            if ema is not None:
                latest_ckpt["ema"] = ema.ema.state_dict()
            torch.save(latest_ckpt, out_dir / "latest.pth")

        if is_main and ((epoch + 1) % args.val_every == 0 or epoch + 1 == cfg.epochs or (args.max_steps > 0 and global_step >= args.max_steps)):
            metrics = evaluate_coco(
                eval_model,
                cfg,
                device=device,
                max_images=args.val_max_images,
                results_dir=out_dir / "eval",
            )
            mask_ap = metrics["mask_ap"] * 100.0
            box_ap = metrics["box_ap"] * 100.0
            print(
                f"[Val Epoch {epoch + 1}] Mask AP={mask_ap:.2f} | AP50={metrics['mask_ap50']*100:.2f} | "
                f"AP75={metrics['mask_ap75']*100:.2f} | Box AP={box_ap:.2f} | FPS={metrics['fps']:.1f}",
                flush=True,
            )
            if writer is not None:
                writer.add_scalar("val/mask_ap", mask_ap, epoch + 1)
                writer.add_scalar("val/box_ap", box_ap, epoch + 1)
                writer.add_scalar("val/fps", metrics["fps"], epoch + 1)
            if mask_ap >= best_mask_ap:
                best_mask_ap = mask_ap
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "best_mask_ap": best_mask_ap,
                        "metrics": metrics,
                        "config": cfg.to_dict(),
                        "model": eval_model.state_dict(),
                    },
                    out_dir / "best.pth",
                )
                print(f"[Best] Saved new best checkpoint ({best_mask_ap:.2f} Mask AP) -> {out_dir / 'best.pth'}")

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    if writer is not None:
        writer.close()
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

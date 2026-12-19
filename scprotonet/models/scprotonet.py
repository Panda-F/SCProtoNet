"""
SCProtoNet: Spatial and Channel Reconstruction Prototype Network
for Real-Time Instance Segmentation (IJCNN 2025).

Combines:
  - Hierarchical Swin Transformer Tiny backbone (or ablation backbones)
  - Simplified Bi-directional Feature Fusion (Sim-BFF)
  - Spatial and Channel Reconstruction Prototype Generation (SCRPG = SCConv + DySample)
  - Shared Multi-Scale Prediction Head (Class, BBox, Prototype Coefficients)
  - Optional Hugging Face Hub `from_pretrained` loading (`Arkanaa/SCProtoNet`)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from scprotonet.config import SCProtoNetConfig
from scprotonet.models.resnet import ResNetBackbone
from scprotonet.models.scrpg import SCRPG
from scprotonet.models.sim_bff import SimBFF
from scprotonet.models.swin_transformer import build_swin_small, build_swin_tiny
from scprotonet.utils.box_utils import crop, decode, generalized_box_iou_loss, make_anchors, match


class PredictionHead(nn.Module):
    """Shared multi-scale prediction head for class, box, and prototype coefficients."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        num_priors: int,
        num_prototypes: int = 32,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_prototypes = num_prototypes

        self.upfeature = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.bbox_layer = nn.Conv2d(in_channels, num_priors * 4, kernel_size=3, padding=1)
        self.conf_layer = nn.Conv2d(in_channels, num_priors * num_classes, kernel_size=3, padding=1)
        self.coef_layer = nn.Sequential(
            nn.Conv2d(in_channels, num_priors * num_prototypes, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.upfeature(x)
        b = feat.size(0)
        conf = self.conf_layer(feat).permute(0, 2, 3, 1).reshape(b, -1, self.num_classes)
        box = self.bbox_layer(feat).permute(0, 2, 3, 1).reshape(b, -1, 4)
        coef = self.coef_layer(feat).permute(0, 2, 3, 1).reshape(b, -1, self.num_prototypes)
        return conf, box, coef


class SCProtoNet(nn.Module):
    """Full SCProtoNet architecture for real-time instance segmentation."""

    def __init__(self, cfg: SCProtoNetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_prototypes = cfg.num_prototypes

        # 1. Backbone
        if cfg.backbone == "swin_tiny":
            self.backbone = build_swin_tiny(drop_path_rate=cfg.drop_path_rate)
            c2_ch, fpn_in = 96, (192, 384, 768)
        elif cfg.backbone == "swin_small":
            self.backbone = build_swin_small(drop_path_rate=cfg.drop_path_rate)
            c2_ch, fpn_in = 96, (192, 384, 768)
        elif cfg.backbone in ("resnet50", "resnet101"):
            self.backbone = ResNetBackbone(cfg.backbone, pretrained=False)
            c2_ch, fpn_in = 256, (512, 1024, 2048)
        else:
            raise ValueError(f"Unsupported backbone: {cfg.backbone}")

        # 2. Simplified Bi-directional Feature Fusion (Sim-BFF)
        num_extra = len(cfg.strides) - len(fpn_in)
        self.sim_bff = SimBFF(
            in_channels=fpn_in,
            out_channels=cfg.fpn_channels,
            num_extra_levels=max(0, num_extra),
            fusion_mode=cfg.fusion_mode,
            use_c2_for_proto=cfg.use_c2_for_proto,
            c2_channels=c2_ch,
        )

        # 3. Spatial and Channel Reconstruction Prototype Generation (SCRPG)
        self.scrpg = SCRPG(
            in_channels=cfg.fpn_channels,
            hidden_channels=cfg.fpn_channels,
            num_prototypes=cfg.num_prototypes,
            use_scconv=cfg.use_scconv,
            use_dysample=cfg.use_dysample,
            dysample_groups=cfg.dysample_groups,
        )

        # 4. Shared Prediction Head
        self.prediction_head = PredictionHead(
            in_channels=cfg.fpn_channels,
            num_classes=cfg.num_classes,
            num_priors=len(cfg.aspect_ratios),
            num_prototypes=cfg.num_prototypes,
        )

        # Auxiliary semantic segmentation supervision (training only, zero inference overhead)
        if cfg.use_semantic_loss:
            self.semantic_seg_conv = nn.Conv2d(cfg.fpn_channels, cfg.num_classes - 1, kernel_size=1)
        else:
            self.semantic_seg_conv = None

        # Precompute normalized anchor priors as a non-persistent buffer
        anchors_list: List[float] = []
        for stride, scale in zip(cfg.strides, cfg.scales):
            fm_size = math.ceil(cfg.img_size / stride)
            anchors_list.extend(make_anchors(cfg.img_size, fm_size, fm_size, scale, cfg.aspect_ratios))
        self.register_buffer(
            "anchors", torch.tensor(anchors_list, dtype=torch.float32).reshape(-1, 4), persistent=False
        )

        self._init_non_backbone_weights()

    def _init_non_backbone_weights(self) -> None:
        for name, m in self.named_modules():
            if name.startswith("backbone"):
                continue
            if isinstance(m, nn.Conv2d) and "offset" not in name and "scope" not in name:
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def init_backbone(self, weight_path: Optional[str] = None) -> None:
        if self.cfg.backbone.startswith("swin"):
            self.backbone.load_pretrained(weight_path=weight_path, variant=self.cfg.backbone)
        else:
            if weight_path:
                self.backbone.load_pretrained(weight_path=weight_path)
            elif self.cfg.pretrained_backbone:
                self.backbone = ResNetBackbone(self.cfg.backbone, pretrained=True)

    def load_weights(self, path: str | Path, strict: bool = False) -> None:
        path = Path(path)
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file
            state_dict = load_file(str(path), device="cpu")
        else:
            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
            state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt))
        missing, unexpected = self.load_state_dict(state_dict, strict=strict)
        print(
            f"[SCProtoNet] Loaded weights from {path} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "Arkanaa/SCProtoNet",
        filename: str = "scprotonet_swin_t_704_coco.safetensors",
        config_filename: str = "config.json",
        device: str = "cpu",
    ) -> "SCProtoNet":
        """Download and instantiate a pretrained SCProtoNet directly from Hugging Face Hub."""
        from huggingface_hub import hf_hub_download

        cfg_path = hf_hub_download(repo_id=repo_id, filename=config_filename)
        weight_path = hf_hub_download(repo_id=repo_id, filename=filename)
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = SCProtoNetConfig.from_dict(json.load(f))
        model = cls(cfg)
        model.load_weights(weight_path, strict=False)
        model.to(device).eval()
        return model

    def forward(
        self,
        images: torch.Tensor,
        box_classes: Optional[List[torch.Tensor]] = None,
        masks_gt: Optional[List[torch.Tensor]] = None,
    ):
        c2, c3, c4, c5 = self.backbone(images)
        pyramid_outs, proto_feat = self.sim_bff((c3, c4, c5), c2_feat=c2)

        proto_out = self.scrpg(proto_feat).permute(0, 2, 3, 1).contiguous()  # [B, Hp, Wp, K]

        cls_preds, box_preds, coef_preds = [], [], []
        for feat in pyramid_outs:
            c_p, b_p, k_p = self.prediction_head(feat)
            cls_preds.append(c_p)
            box_preds.append(b_p)
            coef_preds.append(k_p)

        class_pred = torch.cat(cls_preds, dim=1)
        box_pred = torch.cat(box_preds, dim=1)
        coef_pred = torch.cat(coef_preds, dim=1)

        if self.training and box_classes is not None and masks_gt is not None:
            seg_pred = self.semantic_seg_conv(proto_feat) if self.semantic_seg_conv is not None else None
            with torch.amp.autocast(device_type=images.device.type, enabled=False):
                return self.compute_loss(
                    class_pred.float(),
                    box_pred.float(),
                    coef_pred.float(),
                    proto_out.float(),
                    seg_pred.float() if seg_pred is not None else None,
                    box_classes,
                    masks_gt,
                )

        class_prob = F.softmax(class_pred, dim=-1)
        return class_prob, box_pred, coef_pred, proto_out

    def compute_loss(
        self,
        class_p: torch.Tensor,
        box_p: torch.Tensor,
        coef_p: torch.Tensor,
        proto_p: torch.Tensor,
        seg_p: Optional[torch.Tensor],
        box_classes: List[torch.Tensor],
        masks_gt: List[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        device = class_p.device
        bs = box_p.size(0)
        num_anchors = self.anchors.size(0)

        all_offsets = torch.zeros((bs, num_anchors, 4), dtype=torch.float32, device=device)
        conf_gt = torch.zeros((bs, num_anchors), dtype=torch.int64, device=device)
        anchor_max_gt = torch.zeros((bs, num_anchors, 4), dtype=torch.float32, device=device)
        anchor_max_i = torch.zeros((bs, num_anchors), dtype=torch.int64, device=device)
        class_gt: List[torch.Tensor] = []

        for i in range(bs):
            if box_classes[i].numel() == 0:
                class_gt.append(torch.empty(0, dtype=torch.long, device=device))
                continue
            b_gt = box_classes[i][:, :-1]
            c_gt = box_classes[i][:, -1].long()
            class_gt.append(c_gt)
            all_offsets[i], conf_gt[i], anchor_max_gt[i], anchor_max_i[i] = match(
                self.cfg.pos_iou_thresh, self.cfg.neg_iou_thresh, b_gt, self.anchors, c_gt
            )

        pos_bool = conf_gt > 0
        num_pos = torch.clamp(pos_bool.sum(), min=1)

        loss_c = self._category_loss(class_p, conf_gt, pos_bool, num_pos)
        loss_b = self._box_loss(box_p, all_offsets, anchor_max_gt, pos_bool, num_pos)
        loss_m = self._mask_loss(pos_bool, anchor_max_i, coef_p, proto_p, masks_gt, anchor_max_gt, num_pos)
        loss_s = (
            self._semantic_seg_loss(seg_p, masks_gt, class_gt)
            if seg_p is not None
            else torch.zeros((), device=device)
        )
        return {
            "loss_class": loss_c,
            "loss_box": loss_b,
            "loss_mask": loss_m,
            "loss_semantic": loss_s,
            "loss_total": loss_c + loss_b + loss_m + loss_s,
        }

    def _category_loss(
        self,
        class_p: torch.Tensor,
        conf_gt: torch.Tensor,
        pos_bool: torch.Tensor,
        num_pos: torch.Tensor,
        np_ratio: int = 3,
    ) -> torch.Tensor:
        # OHEM Cross-Entropy (stable under AMP fp16 by casting logits to float32)
        logits = class_p.float()
        batch_conf = logits.reshape(-1, self.cfg.num_classes)
        max_val = batch_conf.max()
        mark = torch.log(torch.sum(torch.exp(batch_conf - max_val), dim=1)) + max_val - batch_conf[:, 0]
        mark = mark.reshape(logits.size(0), -1)
        mark[pos_bool] = 0.0
        mark[conf_gt < 0] = 0.0

        _, idx = mark.sort(dim=1, descending=True)
        _, idx_rank = idx.sort(dim=1)
        per_img_pos = pos_bool.long().sum(dim=1, keepdim=True)
        per_img_neg = torch.clamp(np_ratio * per_img_pos, max=pos_bool.size(1) - 1)
        neg_bool = (idx_rank < per_img_neg.expand_as(idx_rank)) & (~pos_bool) & (conf_gt >= 0)

        sel = pos_bool | neg_bool
        if not sel.any():
            return torch.zeros((), device=class_p.device)
        return self.cfg.conf_alpha * F.cross_entropy(logits[sel], conf_gt[sel], reduction="sum") / num_pos

    def _box_loss(
        self,
        box_p: torch.Tensor,
        all_offsets: torch.Tensor,
        anchor_max_gt: torch.Tensor,
        pos_bool: torch.Tensor,
        num_pos: torch.Tensor,
    ) -> torch.Tensor:
        if not pos_bool.any():
            return torch.zeros((), device=box_p.device)
        pos_box_p = box_p[pos_bool].float()
        pos_offsets = all_offsets[pos_bool].float()
        smooth_l1 = F.smooth_l1_loss(pos_box_p, pos_offsets, reduction="sum") / num_pos

        # Auxiliary GIoU term for tighter localization (Section IV.A.3)
        anchors_exp = self.anchors.unsqueeze(0).expand(box_p.size(0), -1, -1)
        decoded_pred = torch.clamp(decode(pos_box_p, anchors_exp[pos_bool]), min=0.0, max=1.0)
        giou = generalized_box_iou_loss(decoded_pred, anchor_max_gt[pos_bool].float()) / num_pos
        return self.cfg.bbox_alpha * (smooth_l1 + 0.5 * giou)

    def _mask_loss(
        self,
        pos_bool: torch.Tensor,
        anchor_max_i: torch.Tensor,
        coef_p: torch.Tensor,
        proto_p: torch.Tensor,
        mask_gt: List[torch.Tensor],
        anchor_max_gt: torch.Tensor,
        num_pos: torch.Tensor,
    ) -> torch.Tensor:
        proto_h, proto_w = proto_p.shape[1:3]
        loss_m = torch.zeros((), device=coef_p.device)
        proto_f = proto_p.float()
        coef_f = coef_p.float()

        for i in range(coef_p.size(0)):
            pos_idx = pos_bool[i]
            if not pos_idx.any() or mask_gt[i].numel() == 0:
                continue

            downsampled = (
                F.interpolate(
                    mask_gt[i].unsqueeze(0).float(),
                    size=(proto_h, proto_w),
                    mode="bilinear",
                    align_corners=False,
                )
                .squeeze(0)
                .permute(1, 2, 0)
                .contiguous()
            )
            downsampled = (downsampled > 0.5).float()

            pos_anchor_i = anchor_max_i[i][pos_idx]
            pos_boxes = anchor_max_gt[i][pos_idx]
            pos_coefs = coef_f[i][pos_idx]

            if pos_anchor_i.size(0) > self.cfg.masks_to_train:
                perm = torch.randperm(pos_anchor_i.size(0), device=coef_p.device)[: self.cfg.masks_to_train]
                pos_anchor_i = pos_anchor_i[perm]
                pos_boxes = pos_boxes[perm]
                pos_coefs = pos_coefs[perm]

            gt_m = downsampled[:, :, pos_anchor_i]
            pred_logits = torch.matmul(proto_f[i], pos_coefs.t())
            pred_m = torch.sigmoid(pred_logits)
            pred_m = crop(pred_m, pos_boxes)

            # Area-normalized BCE + Dice loss
            pre_loss = F.binary_cross_entropy(
                torch.clamp(pred_m, 1e-6, 1.0 - 1e-6), gt_m, reduction="none"
            )
            pos_box_area = torch.clamp(
                (pos_boxes[:, 2] - pos_boxes[:, 0]) * (pos_boxes[:, 3] - pos_boxes[:, 1]),
                min=1e-4,
            )
            bce_term = (pre_loss.sum(dim=(0, 1)) / pos_box_area).sum() / (proto_h * proto_w)

            # Soft Dice term (Section IV.A.3)
            inter = (pred_m * gt_m).sum(dim=(0, 1))
            denom = pred_m.sum(dim=(0, 1)) + gt_m.sum(dim=(0, 1)) + 1.0
            dice_term = (1.0 - (2.0 * inter + 1.0) / denom).sum()

            # Morphological Boundary Refinement term (Section IV.A.3)
            boundary_term = torch.zeros((), device=coef_p.device)
            if self.cfg.boundary_alpha > 0.0:
                p_n = pred_m.permute(2, 0, 1).unsqueeze(1)  # [N, 1, H, W]
                g_n = gt_m.permute(2, 0, 1).unsqueeze(1)
                p_edge = F.max_pool2d(p_n, 3, stride=1, padding=1) + F.max_pool2d(-p_n, 3, stride=1, padding=1)
                g_edge = F.max_pool2d(g_n, 3, stride=1, padding=1) + F.max_pool2d(-g_n, 3, stride=1, padding=1)
                b_inter = (p_edge * g_edge).sum(dim=(1, 2, 3))
                b_denom = p_edge.sum(dim=(1, 2, 3)) + g_edge.sum(dim=(1, 2, 3)) + 1.0
                boundary_term = (1.0 - (2.0 * b_inter + 1.0) / b_denom).sum()

            loss_m = (
                loss_m
                + self.cfg.mask_alpha * bce_term
                + self.cfg.dice_alpha * dice_term
                + self.cfg.boundary_alpha * boundary_term
            )

        return loss_m / num_pos

    def _semantic_seg_loss(
        self,
        seg_p: torch.Tensor,
        mask_gt: List[torch.Tensor],
        class_gt: List[torch.Tensor],
    ) -> torch.Tensor:
        bs, num_c, h, w = seg_p.shape
        seg_f = seg_p.float()
        loss_s = torch.zeros((), device=seg_p.device)
        for i in range(bs):
            if mask_gt[i].numel() == 0:
                continue
            downsampled = F.interpolate(
                mask_gt[i].unsqueeze(0).float(), size=(h, w), mode="bilinear", align_corners=False
            ).squeeze(0)
            downsampled = (downsampled > 0.5).float()
            target = torch.zeros((num_c, h, w), device=seg_p.device)
            for obj_idx in range(downsampled.size(0)):
                cls_id = int(class_gt[i][obj_idx].item())
                if 0 <= cls_id < num_c:
                    target[cls_id] = torch.maximum(target[cls_id], downsampled[obj_idx])
            loss_s = loss_s + F.binary_cross_entropy_with_logits(seg_f[i], target, reduction="sum")
        return self.cfg.semantic_alpha * loss_s / (h * w * bs)

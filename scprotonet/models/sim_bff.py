"""
Simplified Bi-directional Feature Fusion (Sim-BFF) Module.

Implements Section III.B (Eqs. 5-7):
  - Top-Down pathway:    P_td^i = P^i + Up(P^{i+1})
  - Bottom-Up pathway:   P_bu^i = P^i + Down(P^{i-1})
  - Adaptive Fusion:     F_i = lambda_i * P_td^i + (1 - lambda_i) * P_bu^i

Also supports ablation modes from Tables III & VI:
  - fusion_mode="adaptive" : Learnable per-level sigmoid weight lambda_i (SCProtoNet default)
  - fusion_mode="equal"    : Fixed 0.5 / 0.5 equal-weighted summation
  - fusion_mode="concat"   : Channel concatenation + 1x1 projection
  - fusion_mode="fpn_only" : Unidirectional top-down FPN (w/o Sim-BFF ablation)
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimBFF(nn.Module):
    """Simplified Bi-directional Feature Fusion pyramid."""

    def __init__(
        self,
        in_channels: Sequence[int] = (192, 384, 768),
        out_channels: int = 256,
        num_extra_levels: int = 2,
        fusion_mode: str = "adaptive",
        use_c2_for_proto: bool = False,
        c2_channels: int = 96,
    ) -> None:
        super().__init__()
        assert fusion_mode in ("adaptive", "equal", "concat", "fpn_only"), (
            f"Unsupported fusion_mode: {fusion_mode}"
        )
        self.num_in = len(in_channels)
        self.num_extra = num_extra_levels
        self.num_levels = self.num_in + num_extra_levels
        self.out_channels = out_channels
        self.fusion_mode = fusion_mode
        self.use_c2_for_proto = use_c2_for_proto

        # Lateral 1x1 projections for backbone features
        self.lat_layers = nn.ModuleList(
            [nn.Conv2d(ch, out_channels, kernel_size=1) for ch in in_channels]
        )
        if self.use_c2_for_proto:
            self.c2_lat = nn.Conv2d(c2_channels, out_channels, kernel_size=1)
            self.c2_fuse_alpha = nn.Parameter(torch.tensor(0.0))

        # Top-down refinement convs
        self.td_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                )
                for _ in range(self.num_in)
            ]
        )

        # Extra higher-level stride-2 pyramid levels (e.g., P6, P7)
        self.extra_downs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(inplace=True),
                )
                for _ in range(num_extra_levels)
            ]
        )

        if self.fusion_mode != "fpn_only":
            # Bottom-up downsampling convs between adjacent pyramid levels
            self.bu_downs = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1),
                        nn.ReLU(inplace=True),
                    )
                    for _ in range(self.num_levels - 1)
                ]
            )
            self.bu_convs = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                        nn.ReLU(inplace=True),
                    )
                    for _ in range(self.num_levels)
                ]
            )

            if self.fusion_mode == "adaptive":
                # Learnable logits -> lambda_i = sigmoid(logit_i) in (0, 1)
                self.fusion_logits = nn.Parameter(torch.zeros(self.num_levels))
            elif self.fusion_mode == "concat":
                self.concat_projs = nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1),
                            nn.ReLU(inplace=True),
                        )
                        for _ in range(self.num_levels)
                    ]
                )

    def forward(
        self,
        backbone_feats: Sequence[torch.Tensor],
        c2_feat: torch.Tensor | None = None,
    ) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor]:
        """
        Args:
            backbone_feats: Feature maps ordered from high-res to low-res (e.g., C3, C4, C5).
            c2_feat: Optional Stage-1 high-resolution feature map (stride 4) for proto enrichment.

        Returns:
            pyramid_outs: Tuple of multi-scale fused features (N3..N7 or N2..N6).
            proto_feat: High-resolution feature map feeding the SCRPG branch.
        """
        # 1. Lateral projections
        laterals = [lat(feat) for lat, feat in zip(self.lat_layers, backbone_feats)]

        # 2. Top-Down pathway: P_td^i = P^i + Up(P^{i+1})
        td = [None] * self.num_in
        td[-1] = laterals[-1]
        for i in range(self.num_in - 2, -1, -1):
            up = F.interpolate(
                td[i + 1], size=laterals[i].shape[-2:], mode="bilinear", align_corners=False
            )
            td[i] = laterals[i] + up

        p_td = [conv(feat) for conv, feat in zip(self.td_convs, td)]

        # Extra downsampled pyramid levels
        cur = p_td[-1]
        for down in self.extra_downs:
            cur = down(cur)
            p_td.append(cur)

        if self.fusion_mode == "fpn_only":
            fused = p_td
        else:
            # 3. Bottom-Up pathway: P_bu^i = P^i + Down(P^{i-1})
            p_bu = [self.bu_convs[0](p_td[0])]
            for i in range(1, self.num_levels):
                down_prev = self.bu_downs[i - 1](p_bu[-1])
                if down_prev.shape[-2:] != p_td[i].shape[-2:]:
                    down_prev = F.interpolate(
                        down_prev, size=p_td[i].shape[-2:], mode="bilinear", align_corners=False
                    )
                p_bu.append(self.bu_convs[i](p_td[i] + down_prev))

            # 4. Adaptive / Equal / Concat bi-directional fusion
            fused = []
            if self.fusion_mode == "adaptive":
                lambdas = torch.sigmoid(self.fusion_logits)
                for i in range(self.num_levels):
                    lam = lambdas[i]
                    fused.append(lam * p_td[i] + (1.0 - lam) * p_bu[i])
            elif self.fusion_mode == "equal":
                for i in range(self.num_levels):
                    fused.append(0.5 * p_td[i] + 0.5 * p_bu[i])
            elif self.fusion_mode == "concat":
                for i in range(self.num_levels):
                    fused.append(self.concat_projs[i](torch.cat([p_td[i], p_bu[i]], dim=1)))

        proto_feat = fused[0]
        if self.use_c2_for_proto and c2_feat is not None:
            c2_down = F.interpolate(
                self.c2_lat(c2_feat), size=proto_feat.shape[-2:], mode="bilinear", align_corners=False
            )
            proto_feat = proto_feat + torch.sigmoid(self.c2_fuse_alpha) * c2_down

        return tuple(fused), proto_feat

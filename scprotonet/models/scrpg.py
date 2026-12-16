"""
Spatial and Channel Reconstruction Prototype Generation (SCRPG) Module.

Architecture (Fig. 2 / Section III.A):
    Input (256xHxW) -> Proto1 (3x Conv3x3+ReLU)
                    -> [Identity Residual + SCConv(SRU -> CRU)]
                    -> Proto2 (Conv3x3+ReLU -> Conv1x1 -> k prototypes)
                    -> DySample (x2 dynamic upsampling)
                    -> Prototype Masks (k x 2H x 2W)

Supports ablation toggles:
  - use_scconv=False: disables SCConv (reverts to vanilla ProtoNet)
  - use_dysample=False: replaces DySample with bilinear upsampling
"""

from __future__ import annotations

import torch
import torch.nn as nn

from scprotonet.models.dysample import DySample
from scprotonet.models.scconv import SCConv


class SCRPG(nn.Module):
    """Spatial and Channel Reconstruction Prototype Generation module."""

    def __init__(
        self,
        in_channels: int = 256,
        hidden_channels: int = 256,
        num_prototypes: int = 32,
        use_scconv: bool = True,
        use_dysample: bool = True,
        dysample_groups: int = 4,
    ) -> None:
        super().__init__()
        self.use_scconv = use_scconv
        self.use_dysample = use_dysample

        self.proto1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )

        if self.use_scconv:
            self.scconv = SCConv(hidden_channels)

        if self.use_dysample:
            self.upsample: nn.Module = DySample(
                hidden_channels, scale=2, style="lp", groups=dysample_groups, dyscope=True
            )
        else:
            self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        self.proto2 = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, num_prototypes, kernel_size=1, stride=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.proto1(x)
        if self.use_scconv:
            feat = feat + self.scconv(feat)
        feat = self.upsample(feat)
        return self.proto2(feat)

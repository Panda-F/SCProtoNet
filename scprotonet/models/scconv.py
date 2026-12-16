"""
Spatial and Channel Reconstruction Convolution (SCConv) for SCProtoNet.

Implements:
  - SRU: Spatial Reconstruction Unit (Spatial Separate -> Cross Reconstruction)
  - CRU: Channel Reconstruction Unit (Channel Split -> Transform -> Fuse)
  - SCConv: Sequential SRU + CRU with learnable residual modulation (Paper Eqs. 1-2).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupBatchNorm2d(nn.Module):
    """Group-wise normalization with per-channel affine weights for SRU gating."""

    def __init__(self, c_num: int, group_num: int = 16, eps: float = 1e-10) -> None:
        super().__init__()
        assert c_num >= group_num and c_num % group_num == 0, (
            f"c_num ({c_num}) must be divisible by group_num ({group_num})."
        )
        self.group_num = group_num
        self.gamma = nn.Parameter(torch.randn(c_num, 1, 1))
        self.beta = nn.Parameter(torch.zeros(c_num, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        x_g = x.reshape(b, self.group_num, -1)
        mean = x_g.mean(dim=2, keepdim=True)
        std = x_g.std(dim=2, keepdim=True)
        x_g = (x_g - mean) / (std + self.eps)
        x_norm = x_g.reshape(b, c, h, w)
        return x_norm * self.gamma + self.beta


class SRU(nn.Module):
    """
    Spatial Reconstruction Unit (SRU).

    Separates informative vs. redundant spatial features via GroupNorm scaling weights
    and cross-reconstructs them to suppress spatial redundancy (Paper Eq. 1).
    """

    def __init__(
        self,
        channels: int,
        group_num: int = 16,
        gate_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.gn = GroupBatchNorm2d(channels, group_num=group_num)
        self.gate_threshold = gate_threshold
        self.alpha = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _reconstruct(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x11, x12 = torch.split(x1, x1.size(1) // 2, dim=1)
        x21, x22 = torch.split(x2, x2.size(1) // 2, dim=1)
        return torch.cat([x11 + x22, x12 + x21], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gn_x = self.gn(x)
        w_gamma = self.gn.gamma / (self.gn.gamma.abs().sum() + 1e-8)
        reweights = torch.sigmoid(gn_x * w_gamma)

        info_mask = reweights >= self.gate_threshold
        noninfo_mask = reweights < self.gate_threshold
        w1 = torch.where(info_mask, torch.ones_like(reweights), reweights)
        w2 = torch.where(noninfo_mask, torch.zeros_like(reweights), reweights)

        x_reconstructed = self._reconstruct(w1 * x, w2 * x)
        return self.alpha * x_reconstructed + self.beta * x


class CRU(nn.Module):
    """
    Channel Reconstruction Unit (CRU).

    Splits channels into rich (upper, alpha*C) and lightweight (lower, (1-alpha)*C)
    branches, transforms them with GWC+PWC / 1x1 PWC, and adaptively fuses via
    global average pooling + Softmax channel attention (Paper Eq. 2).
    """

    def __init__(
        self,
        channels: int,
        alpha: float = 0.5,
        squeeze_radio: int = 2,
        group_size: int = 2,
        group_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.up_channel = int(alpha * channels)
        self.low_channel = channels - self.up_channel
        self.squeeze1 = nn.Conv2d(
            self.up_channel, self.up_channel // squeeze_radio, kernel_size=1, bias=False
        )
        self.squeeze2 = nn.Conv2d(
            self.low_channel, self.low_channel // squeeze_radio, kernel_size=1, bias=False
        )

        # Upper branch: rich feature extraction (GWC + PWC)
        up_sq = self.up_channel // squeeze_radio
        g = min(group_size, up_sq)
        while up_sq % g != 0 or channels % g != 0:
            g -= 1
        self.gwc = nn.Conv2d(
            up_sq,
            channels,
            kernel_size=group_kernel_size,
            stride=1,
            padding=group_kernel_size // 2,
            groups=max(1, g),
        )
        self.pwc1 = nn.Conv2d(up_sq, channels, kernel_size=1, bias=False)

        # Lower branch: lightweight complementary features
        low_sq = self.low_channel // squeeze_radio
        self.pwc2 = nn.Conv2d(low_sq, channels - low_sq, kernel_size=1, bias=False)
        self.advavg = nn.AdaptiveAvgPool2d(1)

        self.gamma = nn.Parameter(torch.ones(1))
        self.delta = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up, low = torch.split(x, [self.up_channel, self.low_channel], dim=1)
        up = self.squeeze1(up)
        low = self.squeeze2(low)

        y1 = self.gwc(up) + self.pwc1(up)
        y2 = torch.cat([self.pwc2(low), low], dim=1)

        out = torch.cat([y1, y2], dim=1)
        weights = F.softmax(self.advavg(out), dim=1)
        y1_w, y2_w = torch.split(weights, weights.size(1) // 2, dim=1)
        fused = y1 * y1_w + y2 * y2_w
        return self.gamma * fused + self.delta * x


class SCConv(nn.Module):
    """Combined Spatial & Channel Reconstruction Convolution (SRU -> CRU)."""

    def __init__(
        self,
        channels: int,
        group_num: int = 16,
        gate_threshold: float = 0.5,
        alpha: float = 0.5,
        squeeze_radio: int = 2,
        group_size: int = 2,
        group_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.sru = SRU(channels, group_num=group_num, gate_threshold=gate_threshold)
        self.cru = CRU(
            channels,
            alpha=alpha,
            squeeze_radio=squeeze_radio,
            group_size=group_size,
            group_kernel_size=group_kernel_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.sru(x)
        x = self.cru(x)
        return x

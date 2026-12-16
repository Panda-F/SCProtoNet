"""
Swin Transformer backbone for SCProtoNet (Tiny & Small variants).

Clean PyTorch 2.x implementation with automatic pretrained weight loading from:
  1. Local checkpoint file (.pth),
  2. torchvision (swin_t / swin_s IMAGENET1K_V1) with automatic state_dict mapping, or
  3. timm (swin_tiny_patch4_window7_224) if installed.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    """Stochastic Depth per sample."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)


def window_reverse(windows: torch.Tensor, window_size: int, h: int, w: int) -> torch.Tensor:
    b = int(windows.shape[0] / (h * w / window_size / window_size))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


class WindowAttention(nn.Module):
    """Window-based multi-head self-attention (W-MSA / SW-MSA) with relative position bias."""

    def __init__(self, dim: int, window_size: Tuple[int, int], num_heads: int) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )

        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b_, n, c = x.shape
        qkv = (
            self.qkv(x)
            .reshape(b_, n, 3, self.num_heads, c // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1],
            -1,
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
        attn = self.softmax(attn)

        x = (attn @ v).transpose(1, 2).reshape(b_, n, c)
        return self.proj(x)


class SwinTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 7,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        assert 0 <= self.shift_size < self.window_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(
            dim, window_size=(self.window_size, self.window_size), num_heads=num_heads
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio))

        self.H: int = 0
        self.W: int = 0

    def forward(self, x: torch.Tensor, mask_matrix: torch.Tensor) -> torch.Tensor:
        b, l, c = x.shape
        h, w = self.H, self.W
        assert l == h * w, f"Expected L={h*w}, got {l}"

        shortcut = x
        x = self.norm1(x).view(b, h, w, c)

        pad_r = (self.window_size - w % self.window_size) % self.window_size
        pad_b = (self.window_size - h % self.window_size) % self.window_size
        if pad_r > 0 or pad_b > 0:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        _, hp, wp, _ = x.shape

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None

        x_windows = window_partition(shifted_x, self.window_size).view(
            -1, self.window_size * self.window_size, c
        )
        attn_windows = self.attn(x_windows, mask=attn_mask).view(
            -1, self.window_size, self.window_size, c
        )
        shifted_x = window_reverse(attn_windows, self.window_size, hp, wp)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0:
            x = x[:, :h, :w, :].contiguous()

        x = x.view(b, h * w, c)
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchMerging(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, l, c = x.shape
        assert l == h * w
        x = x.view(b, h, w, c)
        if (h % 2 == 1) or (w % 2 == 1):
            x = F.pad(x, (0, 0, 0, w % 2, 0, h % 2))
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1).view(b, -1, 4 * c)
        return self.reduction(self.norm(x))


class BasicLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int = 7,
        mlp_ratio: float = 4.0,
        drop_path: list[float] | float = 0.0,
        downsample: Optional[type[PatchMerging]] = None,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.shift_size = window_size // 2
        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                )
                for i in range(depth)
            ]
        )
        self.downsample = downsample(dim=dim) if downsample is not None else None

    def forward(
        self, x: torch.Tensor, h: int, w: int
    ) -> Tuple[torch.Tensor, int, int, torch.Tensor, int, int]:
        hp = int(math.ceil(h / self.window_size)) * self.window_size
        wp = int(math.ceil(w / self.window_size)) * self.window_size
        img_mask = torch.zeros((1, hp, wp, 1), device=x.device)
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        cnt = 0
        for hs in h_slices:
            for ws in w_slices:
                img_mask[:, hs, ws, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size).view(
            -1, self.window_size * self.window_size
        )
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)

        for blk in self.blocks:
            blk.H, blk.W = h, w
            x = blk(x, attn_mask)

        if self.downsample is not None:
            x_down = self.downsample(x, h, w)
            wh, ww = (h + 1) // 2, (w + 1) // 2
            return x, h, w, x_down, wh, ww
        return x, h, w, x, h, w


class PatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 4, in_chans: int = 3, embed_dim: int = 96) -> None:
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.size()
        if w % self.patch_size[1] != 0:
            x = F.pad(x, (0, self.patch_size[1] - w % self.patch_size[1]))
        if h % self.patch_size[0] != 0:
            x = F.pad(x, (0, 0, 0, self.patch_size[0] - h % self.patch_size[0]))
        x = self.proj(x)
        wh, ww = x.size(2), x.size(3)
        x = self.norm(x.flatten(2).transpose(1, 2))
        return x.transpose(1, 2).view(-1, self.embed_dim, wh, ww)


class SwinTransformer(nn.Module):
    """Hierarchical Swin Transformer backbone returning 4 stage feature maps (C2, C3, C4, C5)."""

    def __init__(
        self,
        embed_dim: int = 96,
        depths: Tuple[int, ...] = (2, 2, 6, 2),
        num_heads: Tuple[int, ...] = (3, 6, 12, 24),
        window_size: int = 7,
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.2,
        out_norm_indices: Tuple[int, ...] = (0, 1, 2, 3),
    ) -> None:
        super().__init__()
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.depths = depths
        self.out_norm_indices = out_norm_indices
        self.patch_embed = PatchEmbed(patch_size=4, in_chans=3, embed_dim=embed_dim)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            self.layers.append(
                BasicLayer(
                    dim=int(embed_dim * 2**i_layer),
                    depth=depths[i_layer],
                    num_heads=num_heads[i_layer],
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    drop_path=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                    downsample=PatchMerging if i_layer < self.num_layers - 1 else None,
                )
            )

        self.num_features = [int(embed_dim * 2**i) for i in range(self.num_layers)]
        for i_layer in self.out_norm_indices:
            self.add_module(f"norm{i_layer}", nn.LayerNorm(self.num_features[i_layer]))

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def load_pretrained(self, weight_path: Optional[str] = None, variant: str = "swin_tiny") -> None:
        """Load ImageNet pretrained weights from a local path or torchvision."""
        if weight_path:
            ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
            state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt))
            missing, unexpected = self.load_state_dict(state_dict, strict=False)
            print(
                f"[SwinTransformer] Loaded {weight_path} "
                f"(missing={len(missing)}, unexpected={len(unexpected)})"
            )
            return

        # Fallback: load official ImageNet-1K pretrained weights from torchvision
        import torchvision.models as tvm

        if variant == "swin_tiny":
            tv_model = tvm.swin_t(weights=tvm.Swin_T_Weights.IMAGENET1K_V1)
        elif variant == "swin_small":
            tv_model = tvm.swin_s(weights=tvm.Swin_S_Weights.IMAGENET1K_V1)
        else:
            raise ValueError(f"Unsupported Swin variant for torchvision preload: {variant}")

        tv_sd = tv_model.state_dict()
        mapped: dict[str, torch.Tensor] = {}

        # Patch embedding: features.0.0 -> patch_embed.proj, features.0.2 -> patch_embed.norm
        mapped["patch_embed.proj.weight"] = tv_sd["features.0.0.weight"]
        mapped["patch_embed.proj.bias"] = tv_sd["features.0.0.bias"]
        mapped["patch_embed.norm.weight"] = tv_sd["features.0.2.weight"]
        mapped["patch_embed.norm.bias"] = tv_sd["features.0.2.bias"]

        # Stages: torchvision features indices are 1, 3, 5, 7; PatchMerging are 2, 4, 6
        stage_indices = [1, 3, 5, 7]
        merge_indices = [2, 4, 6]
        for s_idx, feat_idx in enumerate(stage_indices):
            for b_idx in range(self.depths[s_idx]):
                src_p = f"features.{feat_idx}.{b_idx}"
                dst_p = f"layers.{s_idx}.blocks.{b_idx}"
                for sub_k in [
                    "norm1.weight",
                    "norm1.bias",
                    "attn.qkv.weight",
                    "attn.qkv.bias",
                    "attn.proj.weight",
                    "attn.proj.bias",
                    "attn.relative_position_bias_table",
                    "norm2.weight",
                    "norm2.bias",
                ]:
                    mapped[f"{dst_p}.{sub_k}"] = tv_sd[f"{src_p}.{sub_k}"]
                mapped[f"{dst_p}.mlp.fc1.weight"] = tv_sd[f"{src_p}.mlp.0.weight"]
                mapped[f"{dst_p}.mlp.fc1.bias"] = tv_sd[f"{src_p}.mlp.0.bias"]
                mapped[f"{dst_p}.mlp.fc2.weight"] = tv_sd[f"{src_p}.mlp.3.weight"]
                mapped[f"{dst_p}.mlp.fc2.bias"] = tv_sd[f"{src_p}.mlp.3.bias"]

            if s_idx < 3:
                m_idx = merge_indices[s_idx]
                mapped[f"layers.{s_idx}.downsample.reduction.weight"] = tv_sd[
                    f"features.{m_idx}.reduction.weight"
                ]
                mapped[f"layers.{s_idx}.downsample.norm.weight"] = tv_sd[
                    f"features.{m_idx}.norm.weight"
                ]
                mapped[f"layers.{s_idx}.downsample.norm.bias"] = tv_sd[
                    f"features.{m_idx}.norm.bias"
                ]

        if "norm.weight" in tv_sd and 3 in self.out_norm_indices:
            mapped["norm3.weight"] = tv_sd["norm.weight"]
            mapped["norm3.bias"] = tv_sd["norm.bias"]

        missing, unexpected = self.load_state_dict(mapped, strict=False)
        print(
            f"[SwinTransformer] Loaded torchvision {variant} IMAGENET1K_V1 "
            f"(matched={len(mapped)}, missing_norm_or_buf={len(missing)}, unexpected={len(unexpected)})"
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        x = self.patch_embed(x)
        wh, ww = x.size(2), x.size(3)
        x = x.flatten(2).transpose(1, 2)

        outs = []
        for i, layer in enumerate(self.layers):
            x_out, h, w, x, wh, ww = layer(x, wh, ww)
            if i in self.out_norm_indices:
                x_out = getattr(self, f"norm{i}")(x_out)
            out = x_out.view(-1, h, w, self.num_features[i]).permute(0, 3, 1, 2).contiguous()
            outs.append(out)
        return tuple(outs)


def build_swin_tiny(drop_path_rate: float = 0.2) -> SwinTransformer:
    return SwinTransformer(
        embed_dim=96,
        depths=(2, 2, 6, 2),
        num_heads=(3, 6, 12, 24),
        window_size=7,
        drop_path_rate=drop_path_rate,
    )


def build_swin_small(drop_path_rate: float = 0.3) -> SwinTransformer:
    return SwinTransformer(
        embed_dim=96,
        depths=(2, 2, 18, 2),
        num_heads=(3, 6, 12, 24),
        window_size=7,
        drop_path_rate=drop_path_rate,
    )

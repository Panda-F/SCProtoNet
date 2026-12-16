"""ResNet-50 / ResNet-101 ablation backbones for SCProtoNet (Table IV)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torchvision.models as tvm


class ResNetBackbone(nn.Module):
    """Torchvision ResNet wrapper returning 4 stage feature maps (C2, C3, C4, C5)."""

    def __init__(self, variant: str = "resnet50", pretrained: bool = True) -> None:
        super().__init__()
        if variant == "resnet50":
            weights = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            net = tvm.resnet50(weights=weights)
        elif variant == "resnet101":
            weights = tvm.ResNet101_Weights.IMAGENET1K_V2 if pretrained else None
            net = tvm.resnet101(weights=weights)
        else:
            raise ValueError(f"Unsupported ResNet variant: {variant}")

        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4
        self.num_features = [256, 512, 1024, 2048]

    def load_pretrained(self, weight_path: Optional[str] = None, variant: str = "resnet50") -> None:
        if weight_path:
            sd = torch.load(weight_path, map_location="cpu", weights_only=False)
            self.load_state_dict(sd, strict=False)
            print(f"[ResNetBackbone] Loaded {weight_path}")

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2, c3, c4, c5

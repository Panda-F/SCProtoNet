"""Unit tests for SCProtoNet modules and end-to-end forward/backward passes."""

import torch

from scprotonet.config import SCProtoNetConfig
from scprotonet.models import CRU, DySample, SCConv, SCProtoNet, SCRPG, SimBFF, SRU


def test_scconv_shapes():
    x = torch.randn(2, 64, 16, 16)
    assert SRU(64)(x).shape == x.shape
    assert CRU(64)(x).shape == x.shape
    assert SCConv(64)(x).shape == x.shape


def test_dysample_upsample_factor():
    x = torch.randn(2, 64, 16, 16)
    y = DySample(64, scale=2, style="lp", groups=4, dyscope=True)(x)
    assert y.shape == (2, 64, 32, 32)


def test_scrpg_output_shape():
    x = torch.randn(2, 256, 32, 32)
    y = SCRPG(256, 256, num_prototypes=32, use_scconv=True, use_dysample=True)(x)
    assert y.shape == (2, 32, 64, 64)


def test_sim_bff_all_modes():
    feats = [
        torch.randn(1, 192, 32, 32),
        torch.randn(1, 384, 16, 16),
        torch.randn(1, 768, 8, 8),
    ]
    c2 = torch.randn(1, 96, 64, 64)
    for mode in ("adaptive", "equal", "concat", "fpn_only"):
        neck = SimBFF(in_channels=(192, 384, 768), out_channels=256, fusion_mode=mode, use_c2_for_proto=True)
        outs, proto_feat = neck(feats, c2_feat=c2)
        assert len(outs) == 5
        assert proto_feat.shape == (1, 256, 32, 32)


def test_scprotonet_train_and_eval():
    cfg = SCProtoNetConfig(img_size=256, pretrained_backbone=False)
    model = SCProtoNet(cfg)

    imgs = torch.randn(2, 3, 256, 256)
    targets = [
        torch.tensor([[0.1, 0.1, 0.5, 0.6, 0.0]]),
        torch.tensor([[0.2, 0.2, 0.7, 0.8, 3.0]]),
    ]
    masks = [
        torch.randint(0, 2, (1, 256, 256), dtype=torch.float32),
        torch.randint(0, 2, (1, 256, 256), dtype=torch.float32),
    ]

    model.train()
    losses = model(imgs, targets, masks)
    assert torch.isfinite(losses["loss_total"])
    losses["loss_total"].backward()

    model.eval()
    with torch.no_grad():
        cls_p, box_p, coef_p, proto_p = model(imgs[:1])
    assert proto_p.shape == (1, 64, 64, 32)
    assert cls_p.shape[-1] == cfg.num_classes
    assert box_p.shape[-1] == 4
    assert coef_p.shape[-1] == 32

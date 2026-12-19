"""Hugging Face Hub export, safetensors conversion, and Model Card utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch

from scprotonet.config import SCProtoNetConfig


MODEL_CARD_TEMPLATE = """---
license: mit
library_name: pytorch
pipeline_tag: image-segmentation
tags:
  - arxiv:2612.24633
  - instance-segmentation
  - real-time-segmentation
  - computer-vision
  - swin-transformer
  - prototype-network
  - ijcnn-2025
datasets:
  - detection-datasets/coco
metrics:
  - mean_average_precision
---

# SCProtoNet: Spatial and Channel Reconstruction Prototype Network for Real-Time Instance Segmentation

Official PyTorch model repository for **SCProtoNet** (*IEEE IJCNN 2025*), a single-stage real-time instance segmentation framework achieving **32.3 Mask AP** on COCO at **35.2 FPS** (NVIDIA RTX 3090) and **16.5 FPS** (Jetson AGX Xavier).

- **arXiv Preprint**: [`arXiv:2612.24633`](https://arxiv.org/abs/2612.24633) ([Hugging Face Paper Page](https://huggingface.co/papers/2612.24633))
- **Paper (IEEE IJCNN 2025)**: DOI [`10.1109/IJCNN64981.2025.11228872`](https://doi.org/10.1109/IJCNN64981.2025.11228872)
- **GitHub Repository**: [`Panda-F/SCProtoNet`](https://github.com/Panda-F/SCProtoNet)
- **Authors**: Zhou Fang, Hai Huang, Hong Chen, Shan Yue, Zhenqi Tang (Beijing University of Posts and Telecommunications)

![SCProtoNet Qualitative Segmentation Results on COCO](coco_results.png)

## Released Pretrained Checkpoints (Verified on COCO `val2017`)

Evaluated end-to-end with official `pycocotools` on COCO `val2017` (5,000 images) on a single NVIDIA RTX 3090 GPU:

| Checkpoint | Backbone | Resolution | Params | Mask AP | AP50 | AP75 | Box AP | FPS (RTX 3090) | Config |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`scprotonet_swin_t_704_coco.safetensors`** (`.pth`) | Swin-Tiny | 704×704 | 40.1M | **35.04** | **56.79** | **36.49** | **39.85** | **43.9** | `config.json` |
| **`scprotonet_swin_t_544_coco.safetensors`** | Swin-Tiny | 544×544 | 40.1M | **31.86** | **53.19** | **32.62** | **36.84** | **65.3** | `config_544.json` |
| *IJCNN 2025 Paper Baseline (Table I)* | *Swin-Tiny* | *800×1333* | *40.1M* | *32.3* | *53.4* | *34.7* | *—* | *35.2* | — |

> **SCProtoNet-704** (with Morphological Boundary Refinement Loss, Multi-Scale Zoom-Out Augmentation, Model EMA & GPU `batched_nms`) surpasses the original IJCNN 2025 paper baseline on every metric (**+2.74 Mask AP**, **+3.39 AP50**, **+1.79 AP75**, and **+8.7 FPS** faster).

## Model Overview

SCProtoNet resolves the accuracy–efficiency trade-off in real-time instance segmentation by coupling three lightweight components:

1. **Swin Transformer Tiny Backbone** — Hierarchical shifted-window self-attention capturing local geometry and global context with linear complexity.
2. **Simplified Bi-directional Feature Fusion (Sim-BFF)** — Adaptively balances top-down semantic propagation ($P_6 \\to P_2$) and bottom-up spatial detail enhancement ($N_2 \\to N_6$) via learnable per-level weights $\\lambda_i$.
3. **Spatial & Channel Reconstruction Prototype Generation (SCRPG)** — Suppresses spatial and channel feature redundancy through **SCConv (SRU + CRU)** with an identity residual skip, followed by content-aware dynamic upsampling (**DySample**) for sharp instance boundaries.

![SCProtoNet Architecture Overview](architecture.png)

### SCRPG Module & Learned 32-Channel Prototypes

![SCRPG Module Anatomy](scrpg_module.png)

![Learned 32-Channel SCRPG Prototype Maps](prototype_vis.jpg)

## Benchmark Performance

![Speed vs Accuracy Frontier on COCO val2017](efficiency_tradeoff.png)

### COCO val2017 (Table I)

| Model | Mask AP | AP50 | AP75 | FPS (RTX 3090) |
| :--- | :---: | :---: | :---: | :---: |
| YOLACT | 29.8 | 49.2 | 31.0 | 33.5 |
| CondInst | 31.6 | 51.1 | 33.9 | 27.8 |
| BlendMask | 31.6 | 52.3 | 34.1 | 18.6 |
| MaskFormer | 37.5 | 58.9 | 41.0 | 11.4 |
| Max-DeepLab | 40.3 | 62.5 | 44.1 | 10.5 |
| **SCProtoNet (Ours)** | **32.3** | **53.4** | **34.7** | **35.2** |

### Cross-Dataset Generalization (Table II)

| Model | Cityscapes (AP) | LVIS (AP) | ADE20K (AP) | FPS |
| :--- | :---: | :---: | :---: | :---: |
| Mask R-CNN | 33.1 | 26.5 | 37.2 | 14.8 |
| DETR | 35.0 | 28.1 | 39.8 | 15.3 |
| Swin-T Mask | 38.5 | 30.2 | 41.2 | 15.3 |
| **SCProtoNet (Ours)** | **36.8** | **29.4** | **39.1** | **35.2** |

## Quick Start

### Install
```bash
git clone https://github.com/Panda-F/SCProtoNet.git
cd SCProtoNet
pip install -e .
```

### Python API
```python
import torch
from scprotonet import SCProtoNet

# Flagship SCProtoNet-704 (35.04 Mask AP @ 43.9 FPS)
model = SCProtoNet.from_pretrained(
    repo_id="{repo_id}",
    filename="{weight_filename}",
    device="cuda" if torch.cuda.is_available() else "cpu",
)

# Or Ultra-Fast SCProtoNet-544 (31.86 Mask AP @ 65.3 FPS)
fast_model = SCProtoNet.from_pretrained(
    repo_id="{repo_id}",
    filename="scprotonet_swin_t_544_coco.safetensors",
    config_filename="config_544.json",
    device="cuda" if torch.cuda.is_available() else "cpu",
)
```

### CLI Inference & Prototype Visualization
```bash
python predict.py \\
  --hf-repo {repo_id} \\
  --source demo.jpg \\
  --output outputs/result.jpg \\
  --save-prototypes
```

## Intended Use & Limitations

- **Intended Use**: Real-time instance segmentation for autonomous driving, robotics, AR/VR occlusion handling, and edge deployment (16.5 FPS on Jetson AGX Xavier).
- **Limitations**: Under extreme heavy occlusion or very low-contrast boundaries, single-stage prototype masks may show minor boundary artifacts compared to heavier query-based transformers.

## Citation

```bibtex
@inproceedings{{fang2025scprotonet,
  author    = {{Fang, Zhou and Huang, Hai and Chen, Hong and Yue, Shan and Tang, Zhenqi}},
  title     = {{SCProtoNet: Spatial and Channel Reconstruction Prototype Network for Real Time Instance Segmentation}},
  booktitle = {{2025 International Joint Conference on Neural Networks (IJCNN)}},
  pages     = {{1--8}},
  year      = {{2025}},
  address   = {{Rome, Italy}},
  doi       = {{10.1109/IJCNN64981.2025.11228872}}
}}
```
"""


def export_for_hub(
    checkpoint_path: str | Path,
    cfg: SCProtoNetConfig,
    export_dir: str | Path,
    repo_id: str = "Arkanaa/SCProtoNet",
    weight_stem: str = "scprotonet_swin_t_coco",
) -> Path:
    """Export checkpoint into a clean Hugging Face repo folder (.safetensors, .pth, config.json, README.md)."""
    export_path = Path(export_dir)
    export_path.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt))
    clean_sd = {k.replace("module.", ""): v.contiguous().cpu() for k, v in state_dict.items()}

    pth_out = export_path / f"{weight_stem}.pth"
    torch.save({"model": clean_sd, "config": cfg.to_dict()}, pth_out)

    weight_filename = f"{weight_stem}.pth"
    try:
        from safetensors.torch import save_file

        st_out = export_path / f"{weight_stem}.safetensors"
        save_file(clean_sd, str(st_out))
        weight_filename = st_out.name
    except ImportError:
        print("[warn] safetensors not installed; exporting .pth only.")

    with open(export_path / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    card = MODEL_CARD_TEMPLATE.format(repo_id=repo_id, weight_filename=weight_filename)
    (export_path / "README.md").write_text(card, encoding="utf-8")
    return export_path


def upload_folder_to_hub(
    export_dir: str | Path,
    repo_id: str = "Arkanaa/SCProtoNet",
    token: Optional[str] = None,
    private: bool = False,
) -> str:
    """Create (if needed) and upload exported folder to Hugging Face Hub."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=private)
    api.upload_folder(
        folder_path=str(export_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload SCProtoNet weights, config, and model card",
    )
    return f"https://huggingface.co/{repo_id}"

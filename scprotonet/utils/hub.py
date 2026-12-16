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
tags:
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

Official pretrained weights for **SCProtoNet** (*IJCNN 2025*), a real-time instance segmentation framework combining a **Swin Transformer Tiny** backbone, **Simplified Bi-directional Feature Fusion (Sim-BFF)**, and **Spatial and Channel Reconstruction Prototype Generation (SCRPG)**.

- **Paper (IEEE / IJCNN 2025)**: DOI [`10.1109/IJCNN64981.2025.11228872`](https://doi.org/10.1109/IJCNN64981.2025.11228872)
- **Code Repository**: [Panda-F/SCProtoNet](https://github.com/Panda-F/SCProtoNet)
- **Authors**: Zhou Fang, Hai Huang, Hong Chen, Shan Yue, Zhenqi Tang (Beijing University of Posts and Telecommunications)

## Model Summary

| Model | Backbone | Resolution | COCO Mask AP | AP50 | AP75 | FPS (RTX 3090) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SCProtoNet** | Swin-Tiny | 544×544 / 800×1333 | **32.3** | **53.4** | **34.7** | **35.2** |

### Key Architectural Components
1. **SCRPG (Spatial & Channel Reconstruction Prototype Generation)**: Integrates Spatial Reconstruction Unit (SRU), Channel Reconstruction Unit (CRU), and content-aware dynamic upsampling (`DySample`) to eliminate spatial/channel redundancy and sharpen instance mask boundaries.
2. **Sim-BFF (Simplified Bi-directional Feature Fusion)**: Adaptively balances top-down semantic propagation and bottom-up spatial detail preservation via learnable per-level fusion weights $\\lambda_i$.
3. **Swin Transformer Tiny Backbone**: Hierarchical shifted-window self-attention with linear computational scaling.

## Quick Start

```python
import torch
from scprotonet import SCProtoNet

model = SCProtoNet.from_pretrained(
    repo_id="{repo_id}",
    filename="{weight_filename}",
    device="cuda" if torch.cuda.is_available() else "cpu",
)
```

Or via CLI:
```bash
git clone https://github.com/Panda-F/SCProtoNet.git
cd SCProtoNet
pip install -e .
python predict.py --hf-repo {repo_id} --source demo.jpg --output out.jpg --save-prototypes
```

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
    # Strip auxiliary training-only semantic conv if desired? Keep full weights for reproducibility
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

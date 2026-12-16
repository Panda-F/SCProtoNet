<div align="center">

# SCProtoNet: Spatial and Channel Reconstruction Prototype Network for Real-Time Instance Segmentation

**Zhou Fang<sup>1*</sup>, Hai Huang<sup>1*✉</sup>, Hong Chen<sup>2</sup>, Shan Yue<sup>1</sup>, Zhenqi Tang<sup>1</sup>**

<sup>1</sup>School of Information and Communication Engineering, Beijing University of Posts and Telecommunications<br>
<sup>2</sup>School of Computer Science, Beijing University of Posts and Telecommunications

[![IJCNN 2025](https://img.shields.io/badge/IEEE%20IJCNN%202025-10.1109%2FIJCNN64981.2025.11228872-00629B?logo=ieee)](https://doi.org/10.1109/IJCNN64981.2025.11228872)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Arkanaa%2FSCProtoNet-FFD21E)](https://huggingface.co/Arkanaa/SCProtoNet)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

*Official PyTorch implementation of **SCProtoNet** (IJCNN 2025, Rome, Italy) — achieving **32.3 Mask AP** on COCO at **35.2 FPS** on an NVIDIA RTX 3090.*

</div>

---

## Architecture Overview

<p align="center">
  <img src="assets/architecture.png" alt="SCProtoNet Architecture" width="100%"/>
</p>

**SCProtoNet** bridges the accuracy–efficiency gap in real-time instance segmentation through three synergistic components:

1. **Swin Transformer Tiny Backbone**: Hierarchical shifted-window self-attention captures both fine-grained local geometry and global scene context with linear computational complexity.
2. **Simplified Bi-directional Feature Fusion (Sim-BFF)**: Combines a top-down semantic pathway ($P_6 \to P_2$) and bottom-up spatial enhancement pathway ($N_2 \to N_6$) via learnable per-level adaptive fusion weights:
   $$F_i = \lambda_i P_{\text{td}}^i + (1 - \lambda_i) P_{\text{bu}}^i$$
3. **Spatial & Channel Reconstruction Prototype Generation (SCRPG)**: Eliminates spatial and channel redundancy using **SCConv (SRU + CRU)** with an identity residual connection, followed by content-aware dynamic upsampling (**DySample**) to preserve crisp instance boundaries.

<p align="center">
  <img src="assets/scrpg_module.png" alt="SCRPG Module Architecture" width="96%"/>
</p>

---

## Main Results

### COCO Instance Segmentation (Table I)

<p align="center">
  <img src="assets/efficiency_tradeoff.png" alt="Speed vs. Accuracy Trade-off on COCO" width="76%"/>
</p>

| Model | Mask AP | AP<sub>50</sub> | AP<sub>75</sub> | FPS (RTX 3090) |
| :--- | :---: | :---: | :---: | :---: |
| YOLACT | 29.8 | 49.2 | 31.0 | 33.5 |
| CondInst | 31.6 | 51.1 | 33.9 | 27.8 |
| BlendMask | 31.6 | 52.3 | 34.1 | 18.6 |
| Max-DeepLab | 40.3 | 62.5 | 44.1 | 10.5 |
| MaskFormer | 37.5 | 58.9 | 41.0 | 11.4 |
| **SCProtoNet (Ours)** | **32.3** | **53.4** | **34.7** | **35.2** |

### Cross-Dataset Generalization (Table II)

| Model | Cityscapes (AP) | LVIS (AP) | ADE20K (AP) | FPS |
| :--- | :---: | :---: | :---: | :---: |
| Mask R-CNN | 33.1 | 26.5 | 37.2 | 14.8 |
| DETR | 35.0 | 28.1 | 39.8 | 15.3 |
| Swin-T Mask | 38.5 | 30.2 | 41.2 | 15.3 |
| **SCProtoNet (Ours)** | **36.8** | **29.4** | **39.1** | **35.2** |

### Key Ablations on COCO (Tables III–VI)

| Variant | Mask AP | AP<sub>50</sub> | FPS | Config |
| :--- | :---: | :---: | :---: | :--- |
| Full SCProtoNet (Swin-Tiny + Sim-BFF + SCRPG) | **32.3** | **53.4** | **35.2** | [`scprotonet_swin_t_coco.yaml`](configs/scprotonet_swin_t_coco.yaml) |
| w/o SCRPG | 30.4 (-1.9) | 50.8 | 36.5 | [`scprotonet_no_scrpg.yaml`](configs/scprotonet_no_scrpg.yaml) |
| w/o Sim-BFF (FPN only) | 30.7 (-1.6) | 51.3 | 37.1 | [`scprotonet_no_simbff.yaml`](configs/scprotonet_no_simbff.yaml) |
| w/o Dynamic Sampling (Bilinear) | 30.9 (-1.4) | 51.7 | 34.6 | `use_dysample: false` |
| ResNet-50 Backbone | 30.1 (-2.2) | 50.4 | 38.2 | [`scprotonet_r50_coco.yaml`](configs/scprotonet_r50_coco.yaml) |

---

## Installation

```bash
git clone https://github.com/Panda-F/SCProtoNet.git
cd SCProtoNet
pip install -e .
```

Verify the installation with the self-contained smoke test (checks forward/backward pass, Fast NMS, mask assembly, and all ablation modes):

```bash
python scripts/smoke_test.py
```

---

## Pretrained Weights & Quick Start

Pretrained checkpoints are hosted on Hugging Face Hub: **[`Arkanaa/SCProtoNet`](https://huggingface.co/Arkanaa/SCProtoNet)**.

### Python API

```python
import torch
from scprotonet import SCProtoNet

model = SCProtoNet.from_pretrained(
    repo_id="Arkanaa/SCProtoNet",
    filename="scprotonet_swin_t_coco.safetensors",
    device="cuda" if torch.cuda.is_available() else "cpu",
)
```

### CLI Inference & Prototype Visualization

```bash
# Run from Hugging Face Hub directly
python predict.py \
  --hf-repo Arkanaa/SCProtoNet \
  --source path/to/image.jpg \
  --output outputs/result.jpg \
  --save-prototypes

# Or run from a local checkpoint
python predict.py \
  --config configs/scprotonet_swin_t_coco.yaml \
  --weights runs/scprotonet_swin_t_coco/best.pth \
  --source path/to/images/ \
  --output outputs/
```

---

## Training & Evaluation

### 1. Prepare COCO 2017

```bash
bash scripts/download_coco.sh data/coco2017
```

### 2. Train SCProtoNet

Backbone ImageNet-1K weights (`Swin-Tiny`) are automatically downloaded via `torchvision` if `--backbone-weight` is not specified.

```bash
# Single GPU (e.g., NVIDIA RTX 3090, AMP enabled, 36 epochs, bs=16)
python train.py \
  --config configs/scprotonet_swin_t_coco.yaml \
  --data-root data/coco2017 \
  --output-dir runs/scprotonet_swin_t_coco

# Multi-GPU Distributed Data Parallel (DDP)
torchrun --nproc_per_node=2 train.py \
  --config configs/scprotonet_swin_t_coco.yaml \
  --data-root data/coco2017 \
  --output-dir runs/scprotonet_swin_t_coco
```

### 3. Evaluate (COCO mAP & FPS)

```bash
python eval.py \
  --config configs/scprotonet_swin_t_coco.yaml \
  --weights runs/scprotonet_swin_t_coco/best.pth \
  --data-root data/coco2017
```

### 4. Export to ONNX / Publish to Hugging Face Hub

```bash
# Export ONNX
python export_onnx.py --weights runs/scprotonet_swin_t_coco/best.pth --output weights/scprotonet.onnx

# Export safetensors + Model Card and upload to Hugging Face Hub
python scripts/upload_to_hf.py \
  --checkpoint runs/scprotonet_swin_t_coco/best.pth \
  --repo-id Arkanaa/SCProtoNet
```

---

## Repository Structure

```text
SCProtoNet/
├── assets/                 # Publication-grade vector diagrams (SVG / PDF / PNG)
├── configs/                # Full & ablation YAML configurations
├── scprotonet/
│   ├── config.py           # Unified dataclass configuration & class maps
│   ├── models/
│   │   ├── swin_transformer.py  # Swin-Tiny / Swin-Small backbone + auto preload
│   │   ├── resnet.py            # ResNet-50 / 101 ablation backbones
│   │   ├── sim_bff.py           # Simplified Bi-directional Feature Fusion
│   │   ├── scconv.py            # Spatial & Channel Reconstruction Conv (SRU + CRU)
│   │   ├── dysample.py          # Content-aware dynamic upsampling (DySample)
│   │   ├── scrpg.py             # SCRPG prototype generation branch
│   │   └── scprotonet.py        # Full SCProtoNet + losses + HF Hub loader
│   ├── data/               # COCO dataset & multi-scale augmentations
│   └── utils/              # Box/GIoU ops, pure-PyTorch Fast NMS, HF Hub export
├── scripts/                # Figure generator, COCO download, smoke test, HF upload
├── tests/                  # Unit tests
├── train.py                # Single-GPU / DDP training with AMP & Cosine LR
├── eval.py                 # Official pycocotools mAP & FPS benchmark
├── predict.py              # Image/folder inference & prototype map visualization
└── export_onnx.py          # ONNX deployment exporter
```

---

## Acknowledgements

This codebase builds upon and acknowledges the following open-source works:
- [YOLACT](https://github.com/dbolya/yolact) and [Yolact_minimal](https://github.com/feiyuhuahuo/Yolact_minimal)
- [Swin Transformer](https://github.com/microsoft/Swin-Transformer)
- [SCConv](https://github.com/cheng-li/SCConv) (CVPR 2023)
- [DySample](https://github.com/tiny-smart/dysample) (ICCV 2023)

---

## Citation

If you find **SCProtoNet** useful in your research, please consider citing our IJCNN 2025 paper:

```bibtex
@inproceedings{fang2025scprotonet,
  author    = {Fang, Zhou and Huang, Hai and Chen, Hong and Yue, Shan and Tang, Zhenqi},
  title     = {SCProtoNet: Spatial and Channel Reconstruction Prototype Network for Real Time Instance Segmentation},
  booktitle = {2025 International Joint Conference on Neural Networks (IJCNN)},
  pages     = {1--8},
  year      = {2025},
  address   = {Rome, Italy},
  doi       = {10.1109/IJCNN64981.2025.11228872}
}
```

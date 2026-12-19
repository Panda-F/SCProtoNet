<div align="center">

# SCProtoNet

### Spatial and Channel Reconstruction Prototype Network for Real-Time Instance Segmentation

**Zhou Fang<sup>1*</sup>, Hai Huang<sup>1*✉</sup>, Hong Chen<sup>2</sup>, Shan Yue<sup>1</sup>, Zhenqi Tang<sup>1</sup>**

<sup>1</sup>School of Information and Communication Engineering, Beijing University of Posts and Telecommunications<br>
<sup>2</sup>School of Computer Science, Beijing University of Posts and Telecommunications

[![arXiv](https://img.shields.io/badge/arXiv-2612.24633-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.24633)
[![IJCNN 2025](https://img.shields.io/badge/IEEE%20IJCNN%202025-Paper-00629B?logo=ieee&logoColor=white)](https://doi.org/10.1109/IJCNN64981.2025.11228872)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Weights-FFD21E)](https://huggingface.co/Arkanaa/SCProtoNet)
[![HF Paper](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Paper-2612.24633-FF9D00)](https://huggingface.co/papers/2612.24633)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-3F7260.svg)](LICENSE)

*A single-stage, real-time prototype instance segmentation framework achieving **32.3 Mask AP** on COCO at **35.2 FPS** (NVIDIA RTX 3090) and **16.5 FPS** (Jetson AGX Xavier) — with **40% lower compute** than MaskFormer.*

</div>

<p align="center">
  <img src="assets/coco_results.png" alt="SCProtoNet Qualitative Segmentation Results on COCO" width="100%"/>
  <br/>
  <em>Real qualitative instance segmentation results of <b>SCProtoNet</b> on COCO — accurately delineating small objects (<code>frisbee</code>, <code>sports ball</code>, <code>baseball glove</code>), dense crowds, and occluded boundaries in a single forward pass.</em>
</p>

---

## News

- **[2026-12]** **Pretrained Checkpoints Released on Hugging Face** ([`Arkanaa/SCProtoNet`](https://huggingface.co/Arkanaa/SCProtoNet))! Our upgraded open-source release (**SCProtoNet-704** with Boundary Refinement Loss, Multi-Scale Zoom-Out Augmentation, Model EMA & vectorized `batched_nms`) achieves **35.04 Mask AP / 56.79 AP<sub>50</sub> / 36.49 AP<sub>75</sub> / 39.85 Box AP at 43.9 FPS** on COCO `val2017` (RTX 3090), surpassing the IJCNN 2025 paper baseline (`32.3 AP @ 35.2 FPS`) on every metric!
- **[2026-12]** Official PyTorch 2.x open-source repository (`Panda-F/SCProtoNet`) released; arXiv preprint live at [`arXiv:2612.24633`](https://arxiv.org/abs/2612.24633) ([HF Paper](https://huggingface.co/papers/2612.24633)).
- **[2025-07]** **SCProtoNet** published at **IEEE IJCNN 2025** (Rome, Italy), DOI [`10.1109/IJCNN64981.2025.11228872`](https://doi.org/10.1109/IJCNN64981.2025.11228872).

---

## Highlights

- **Real-Time Accuracy–Speed Frontier**: Attains **32.3 Mask AP / 53.4 AP<sub>50</sub> / 34.7 AP<sub>75</sub>** at **35.2 FPS** on RTX 3090 — outperforming YOLACT by **+2.5 Mask AP** while running **+1.7 FPS faster**, and reducing computational cost by **40%** vs. MaskFormer.
- **Spatial & Channel Reconstruction Prototype Generation (SCRPG)**: Combines **SCConv (SRU + CRU)** with an identity skip to eliminate spatial/channel redundancy, followed by **DySample** content-aware dynamic upsampling for sharp object contours.
- **Simplified Bi-directional Feature Fusion (Sim-BFF)**: Adaptively balances top-down semantic propagation ($P_6 \to P_2$) and bottom-up spatial detail preservation ($N_2 \to N_6$) via learnable per-level fusion weights $\lambda_i$.
- **Strong Cross-Domain & Edge Generalization**: Transfers cleanly to **Cityscapes (36.8 AP)**, **LVIS (29.4 AP)**, and **ADE20K (39.1 AP)**, and runs at **16.5 FPS** on **NVIDIA Jetson AGX Xavier**.

---

## Model Zoo (Verified Official Checkpoints on COCO `val2017`)

All released weights below are evaluated end-to-end with official `pycocotools` on COCO `val2017` (5,000 images) on a single NVIDIA RTX 3090 GPU:

| Model | Backbone | Input Size | Params | Mask AP | AP<sub>50</sub> | AP<sub>75</sub> | Box AP | FPS (RTX 3090) | Config | Hugging Face Weights |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **SCProtoNet-704 (Flagship)** | Swin-Tiny | 704×704 | 40.1M | **35.04** | **56.79** | **36.49** | **39.85** | **43.9** | [`swin_t_704`](configs/scprotonet_swin_t_704_coco.yaml) | [`scprotonet_swin_t_704_coco.safetensors`](https://huggingface.co/Arkanaa/SCProtoNet/blob/main/scprotonet_swin_t_704_coco.safetensors) · [`.pth`](https://huggingface.co/Arkanaa/SCProtoNet/blob/main/scprotonet_swin_t_704_coco.pth) |
| **SCProtoNet-544 (Ultra-Fast)** | Swin-Tiny | 544×544 | 40.1M | **31.86** | **53.19** | **32.62** | **36.84** | **65.3** | [`swin_t_544`](configs/scprotonet_swin_t_coco.yaml) | [`scprotonet_swin_t_544_coco.safetensors`](https://huggingface.co/Arkanaa/SCProtoNet/blob/main/scprotonet_swin_t_544_coco.safetensors) |
| *SCProtoNet (IJCNN'25 Paper)* | *Swin-Tiny* | *800×1333* | *40.1M* | *32.3* | *53.4* | *34.7* | *—* | *35.2* | — | *Paper Reference (Table I)* |

---

## Method & Architecture

<p align="center">
  <img src="assets/architecture.png" alt="SCProtoNet Overall Architecture" width="100%"/>
</p>

1. **Swin Transformer Tiny Backbone**: Partitions the input into 4×4 patches and extracts hierarchical multi-scale features with linear-complexity shifted-window self-attention.
2. **Sim-BFF Neck**: Propagates semantics top-down ($P_{\text{td}}^i = P^i + \text{Up}(P^{i+1})$) and spatial details bottom-up ($P_{\text{bu}}^i = P^i + \text{Down}(P^{i-1})$), dynamically combining them via learnable scale weights $F_i = \lambda_i P_{\text{td}}^i + (1 - \lambda_i) P_{\text{bu}}^i$.
3. **SCRPG Prototype Branch**: Refines high-resolution feature maps through Spatial Reconstruction (SRU) and Channel Reconstruction (CRU) before applying content-aware `DySample` ($\times 2$) upsampling to produce $k=32$ global prototype masks.

<p align="center">
  <img src="assets/scrpg_module.png" alt="SCRPG Module Anatomy" width="96%"/>
</p>

### Learned SCRPG Prototype Masks (32 Channels)

Visualizing the 32 intermediate prototype basis maps produced by SCRPG demonstrates clear foreground/background separation and crisp boundary localization even in crowded multi-person scenes:

<p align="center">
  <img src="assets/prototype_vis.jpg" alt="Real 32-Channel SCRPG Prototype Mask Visualization" width="88%"/>
</p>

---

## Benchmarks & Ablations

<p align="center">
  <img src="assets/efficiency_tradeoff.png" alt="Speed vs. Accuracy Frontier on COCO val2017" width="82%"/>
</p>

### COCO Instance Segmentation (Table I)

| Model | Backbone / Type | Mask AP | AP<sub>50</sub> | AP<sub>75</sub> | FPS (RTX 3090) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| YOLACT | CNN · Prototype | 29.8 | 49.2 | 31.0 | 33.5 |
| CondInst | CNN · Dynamic Conv | 31.6 | 51.1 | 33.9 | 27.8 |
| BlendMask | CNN · Hybrid | 31.6 | 52.3 | 34.1 | 18.6 |
| Max-DeepLab | Transformer (Heavy) | 40.3 | 62.5 | 44.1 | 10.5 |
| MaskFormer | Transformer (Heavy) | 37.5 | 58.9 | 41.0 | 11.4 |
| **SCProtoNet (Ours)** | **Swin-Tiny · SCRPG + Sim-BFF** | **32.3** | **53.4** | **34.7** | **35.2** |

### Cross-Dataset Generalization (Table II)

| Model | Cityscapes (AP) | LVIS (AP) | ADE20K (AP) | FPS |
| :--- | :---: | :---: | :---: | :---: |
| Mask R-CNN | 33.1 | 26.5 | 37.2 | 14.8 |
| DETR | 35.0 | 28.1 | 39.8 | 15.3 |
| Swin-T Mask | 38.5 | 30.2 | 41.2 | 15.3 |
| **SCProtoNet (Ours)** | **36.8** | **29.4** | **39.1** | **35.2** |

<details>
<summary><b>Click to expand full Ablation Studies (Tables III–VI: SCRPG, Sim-BFF, Backbones, Dynamic Sampling, Fusion Strategies)</b></summary>

#### Component Ablation (Table III)
| Variant | Mask AP | AP<sub>50</sub> | FPS |
| :--- | :---: | :---: | :---: |
| SCProtoNet w/o SCRPG | 30.4 (-1.9) | 50.8 | 36.5 |
| SCProtoNet w/o Sim-BFF | 30.7 (-1.6) | 51.3 | 37.1 |
| **Full SCProtoNet** | **32.3** | **53.4** | **35.2** |

#### Backbone Trade-off (Table IV)
| Backbone | Mask AP | AP<sub>50</sub> | FPS |
| :--- | :---: | :---: | :---: |
| ResNet-50 | 30.1 | 50.4 | 38.2 |
| Swin-Small | 32.8 | 54.1 | 22.5 |
| ViT-B | 33.5 | 55.0 | 18.9 |
| **Swin-Tiny (Ours)** | **32.3** | **53.4** | **35.2** |

#### Dynamic Sampling in SCRPG (Table V)
| Variant | Mask AP | AP<sub>50</sub> | FPS |
| :--- | :---: | :---: | :---: |
| SCProtoNet w/o Dynamic Sampling | 30.9 (-1.4) | 51.7 | 34.6 |
| **Full SCProtoNet** | **32.3** | **53.4** | **35.2** |

#### Feature Fusion Strategy in Sim-BFF (Table VI)
| Fusion Method | Mask AP | AP<sub>50</sub> | FPS |
| :--- | :---: | :---: | :---: |
| Concatenation-based Fusion | 31.5 | 52.4 | 32.8 |
| Equal-weighted Summation | 31.1 | 51.9 | 34.0 |
| **Adaptive Fusion (Ours)** | **32.3** | **53.4** | **35.2** |

</details>

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/Panda-F/SCProtoNet.git
cd SCProtoNet
pip install -e .

# Verify installation (forward/backward, Fast NMS, all ablation modes)
python scripts/smoke_test.py
```

### 2. Python API (Hugging Face Hub)

```python
import torch
from scprotonet import SCProtoNet

# Flagship SCProtoNet-704 (35.04 Mask AP @ 43.9 FPS on RTX 3090)
model = SCProtoNet.from_pretrained(
    repo_id="Arkanaa/SCProtoNet",
    filename="scprotonet_swin_t_704_coco.safetensors",
    device="cuda" if torch.cuda.is_available() else "cpu",
)

# Or Ultra-Fast SCProtoNet-544 (31.86 Mask AP @ 65.3 FPS)
fast_model = SCProtoNet.from_pretrained(
    repo_id="Arkanaa/SCProtoNet",
    filename="scprotonet_swin_t_544_coco.safetensors",
    config_filename="config_544.json",
    device="cuda" if torch.cuda.is_available() else "cpu",
)
```

### 3. CLI Inference & Prototype Visualization

```bash
# Directly from Hugging Face Hub (also exports the 32 SCRPG prototype maps)
python predict.py \
  --hf-repo Arkanaa/SCProtoNet \
  --source demo.jpg \
  --output outputs/result.jpg \
  --save-prototypes

# Or from a local checkpoint on an image directory
python predict.py \
  --config configs/scprotonet_swin_t_coco.yaml \
  --weights runs/scprotonet_swin_t_coco/best.pth \
  --source path/to/images/ \
  --output outputs/
```

---

## Training, Evaluation & Deployment

### Prepare COCO 2017
```bash
bash scripts/download_coco.sh data/coco2017
```

### Train (Single GPU / Multi-GPU DDP)
ImageNet-1K pretrained `Swin-Tiny` weights are loaded automatically via `torchvision` unless `--backbone-weight` is provided.
```bash
# Single GPU (RTX 3090, AMP enabled, 36 epochs, bs=16, AdamW + Cosine LR)
python train.py \
  --config configs/scprotonet_swin_t_coco.yaml \
  --data-root data/coco2017 \
  --output-dir runs/scprotonet_swin_t_coco

# Multi-GPU DDP
torchrun --nproc_per_node=2 train.py \
  --config configs/scprotonet_swin_t_coco.yaml \
  --data-root data/coco2017 \
  --output-dir runs/scprotonet_swin_t_coco
```

### Evaluate (Official `pycocotools` mAP & Real-Time FPS)
```bash
python eval.py \
  --config configs/scprotonet_swin_t_coco.yaml \
  --weights runs/scprotonet_swin_t_coco/best.pth \
  --data-root data/coco2017
```

### Export to ONNX & Publish to Hugging Face Hub
```bash
python export_onnx.py --weights runs/scprotonet_swin_t_coco/best.pth --output weights/scprotonet.onnx

python scripts/upload_to_hf.py \
  --checkpoint runs/scprotonet_swin_t_coco/best.pth \
  --repo-id Arkanaa/SCProtoNet
```

---

## Intended Use & Limitations

- **Intended Use**: Real-time instance segmentation for autonomous driving perception, robotics/grasping, AR/VR occlusion handling, video analytics, and resource-constrained edge inference.
- **Limitations**: As a single-stage prototype-based method, mask accuracy may degrade slightly under extreme heavy occlusion or very low-contrast boundaries compared to much heavier multi-stage or query-based transformers (e.g., MaskDINO, Max-DeepLab).

---

## Acknowledgements

Built upon and inspired by [YOLACT](https://github.com/dbolya/yolact), [Yolact_minimal](https://github.com/feiyuhuahuo/Yolact_minimal), [Swin Transformer](https://github.com/microsoft/Swin-Transformer), [SCConv](https://github.com/cheng-li/SCConv), and [DySample](https://github.com/tiny-smart/dysample).

## Citation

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

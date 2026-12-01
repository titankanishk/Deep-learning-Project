# DeepGlobe Satellite Road Extraction & Vector Graph Reconstruction

Deep learning models for binary road segmentation and vectorized road-network spline extraction on the **DeepGlobe Road Extraction** dataset (`1024 × 1024` satellite imagery).

---

## Repository Structure

```text
.
├── UNet-3plus-pytorch/     # UNet 3+ (ResNet-34 + Full-Scale Skip Connections) for road segmentation
├── unet_sam_combine/       # SAM 2 (Hiera) + UNet+++ + TopoNet for road segmentation & spline graphs
├── deep_globe/             # Local DeepGlobe dataset directory (git-ignored)
└── README.md               # Project overview
```

> **Note:** The `deep_globe/` dataset, model checkpoints (`*.pth`, `*.pt`, `*.ckpt`), training run logs (`runs/`), and environment files are excluded via `.gitignore`.

---

## Models Overview

| Model | Directory | Backbone / Architecture | Output | Key Validation Result | Documentation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **UNet 3+** | [`UNet-3plus-pytorch/`](UNet-3plus-pytorch/README.md) | ResNet-34 + UNet 3+ full-scale skip connections + deep supervision | Binary road segmentation mask & overlay | **71.31% mIoU** / **46.80% Road IoU** (10 saved val samples) | [UNet-3plus-pytorch/README.md](UNet-3plus-pytorch/README.md) |
| **SAM 2 + UNet+++ + TopoNet** | [`unet_sam_combine/`](unet_sam_combine/README.md) | SAM 2 Hiera (`tiny`/`small`) with bottleneck adapters + UNet+++ decoder + `TopoNetHead` | Road segmentation, keypoint heatmap, connectivity graph & cubic B-spline GeoJSON | **50.51% Best Road IoU** (Phase 1, epoch 18) | [unet_sam_combine/README.md](unet_sam_combine/README.md) |

---

## Dataset Setup (`deep_globe/`)

Both models expect the **DeepGlobe Road Extraction** dataset in `deep_globe/` at the repository root (adjacent to both model directories):

```text
deep_globe/
├── train/
│   ├── <id>_sat.jpg        # 1024×1024 RGB satellite tile
│   └── <id>_mask.png       # Binary road mask (white = road)
├── valid/
│   └── <id>_sat.jpg
└── test/
    └── <id>_sat.jpg
```

Both pipelines construct a deterministic `80%` train / `20%` validation split (`seed = 42`) from `deep_globe/train/`.

---

## Quick Start

### 1. UNet 3+ (`UNet-3plus-pytorch/`)

```bash
cd UNet-3plus-pytorch
pip install -r requirements.txt

# Train
python train_deepglobe.py --cfg config/deepglobe.yaml --data_dir ../deep_globe

# Evaluate
python evaluate.py --checkpoint runs/u3p_deepglobe_road/last.pth --data_dir ../deep_globe --split valid
```

See [UNet-3plus-pytorch/README.md](UNet-3plus-pytorch/README.md) for architecture details, loss progression, and inference scripts.

### 2. SAM 2 + UNet+++ + TopoNet (`unet_sam_combine/`)

```bash
cd unet_sam_combine
pip install -r requirements.txt

# Optional: precompute road graph targets
python prepare_graphs.py --data_dir ../deep_globe --num_workers 8

# Phase 1: Dense segmentation + keypoint heatmap training
python train.py --phase 1 --model_cfg tiny --data_dir ../deep_globe

# Phase 2: Topology graph fine-tuning
python train.py --phase 2 --model_cfg tiny --resume runs/sam2_unet3plus_road/phase_1/best.pth --data_dir ../deep_globe

# Cubic B-spline & GeoJSON inference
python infer_splines.py --checkpoint runs/sam2_unet3plus_road/phase_2/best.pth --data_dir ../deep_globe --split valid
```

See [unet_sam_combine/README.md](unet_sam_combine/README.md) for full architecture, two-phase training details, and evaluation commands.

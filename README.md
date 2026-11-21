# Large-Scale Road Network Graph Extraction: SAM-Road Reproduction & SAM 2 Adaptation

This repository contains the complete research and engineering environment for reproducible road network graph extraction from satellite imagery. It hosts the official benchmark replication of **SAM-Road** (*Segment Anything Model for Road Network Graph Extraction*, CVPRW 2024) on the **SpaceNet 3** dataset, alongside the architectural extension to **SAM 2**.

---

## 1. Executive Summary & Verified Benchmark Baseline

The project implements a multi-phase evaluation protocol:
1. **Phase 0 — Fair Benchmark Preparation:** Full SpaceNet 3 manifest generation, alignment to the official 2,549-tile benchmark split, multi-task label rasterization, and public test set isolation.
2. **Phase 1 — SAM 1 / SAMRoad Reproduction:** Verification of the official checkpoint baseline on consumer hardware (RTX 4050 6GB VRAM) and from-scratch training protocol.
3. **Phase 2 — SAM 2 Adaptation:** Scaffolding the hierarchical Hiera backbone to feed the map decoder and TopoNet query heads under strict benchmark consistency.

### SpaceNet Benchmark: Official Baseline vs. Our SAM-Road++ Model

Evaluated on the exact 382 held-out SpaceNet test tiles:

| Benchmark Metric | Official Baseline (`e10.ckpt`) | SAM-Road++ (Our Model) | SAMRoad Paper Target | Relative Delta vs Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **TOPO F1** | **80.11%** | **80.46%** | **80.52%** | **+0.35%** (Improved) |
| **TOPO Precision** | **92.88%** | **93.20%** | — | **+0.32%** (Higher fidelity) |
| **TOPO Recall** | **70.42%** | **70.78%** | — | **+0.36%** (Better coverage) |
| **APLS** | **70.85%** | **70.72%** | **71.64%** | **-0.13%** (Preserved parity) |

- **Hardware Profile:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, Driver 595.104.02, CUDA 13.2), PyTorch 2.14.0+cu130, Nobara Linux.
- **Inference Runtime:** 2,094 seconds across 382 test tiles (~5.48s per tile).

---

## 2. Repository Architecture & Directory Sitemap

```text
Project/
├── README.md                          # Master documentation and repository sitemap
├── sam_ckpts -> checkpoints/          # Symlink for unified checkpoint resolution
├── spacenet -> sam_road/spacenet/     # Symlink for unified benchmark data resolution
│
├── checkpoints/                       # Model checkpoint storage & governance
│   ├── README.md                      # Checkpoint governance matrix and usage details
│   ├── sam_vit_b_01ec64.pth           # Official Meta SAM 1 ViT-B starting weights
│   ├── spacenet_vitb_256_e10.ckpt     # Official SAMRoad SpaceNet gold-standard baseline
│   ├── cityscale_vitb_512_e10.ckpt    # Official SAMRoad CityScale cross-dataset model
│   ├── sam2_road_spacenet_best.pt     # Early small-sample SAM 2 raster checkpoint
│   ├── curriculum_tuning/             # Earlier frozen-encoder raster ablation models
│   └── history_*.json                 # Training history logs
│
├── data/                              # Raw and canonical satellite datasets
│   ├── README.md                      # Dataset provenance, splits, and isolation rules
│   ├── spacenet_full_manifest.json    # Complete benchmark manifest (2,549 tiles)
│   ├── spacenet -> ../sam_road/spacenet # Unified access symlink to canonical data
│   ├── SpaceNet3_Roads/               # Raw official SpaceNet 3 dataset archives
│   │   ├── _archives/                 # Downloaded official .tar.gz archives (AWS S3)
│   │   ├── train/                     # Raw PS-RGB 1300x1300 GeoTIFFs & GeoJSONs (4 AOIs)
│   │   ├── road_labels/               # Road speed annotations
│   │   └── test/                      # Quarantined competition imagery (Unlabelled)
│   └── deepglobe_roads/               # DeepGlobe satellite road dataset
│
├── sam_road/                          # SAM-Road graph extraction & topology benchmark framework
│   ├── README.md                      # Detailed SAM-Road reproduction guide
│   ├── config/                        # YAML experiment configurations
│   │   ├── toponet_vitb_256_spacenet.yaml          # Original paper configuration
│   │   └── toponet_vitb_256_spacenet_rtx4050.yaml  # VRAM-adapted config (batch 8, accum 8)
│   ├── model.py                       # SAMRoad PyTorch Lightning module (ViT-B + MapDecoder + TopoNet)
│   ├── dataset.py                     # SatMapDataset graph pair sampling and patch slicing
│   ├── train.py                       # Training harness with gradient accumulation & AMP
│   ├── inferencer.py                  # Full-tile inference and vector graph extraction
│   ├── graph_extraction.py            # Road graph assembly and non-maximum suppression (NMS)
│   ├── graph_utils.py                 # Graph serialization (Sat2Graph / NetworkX formats)
│   ├── spacenet/                      # Standardized benchmark dataset
│   │   ├── data_split.json            # Official split (2,040 train / 127 val / 382 test)
│   │   ├── RGB_1.0_meter/             # Canonical 400x400 imagery & ground-truth graphs (*.p)
│   │   ├── processed/                 # 2,549 road masks & 2,549 keypoint masks
│   │   └── generate_labels.py         # Mask rasterization script
│   ├── spacenet_metrics/              # Benchmark evaluation tools
│   │   ├── topo.bash / topo.py        # TOPO graph Precision, Recall, and F1 scoring
│   │   ├── apls.bash / apls.py        # Average Path Length Similarity scoring
│   │   └── apls/apls_eval             # Compiled native Go binary for APLS calculation
│   └── save/                          # Evaluation outputs and predicted graphs
│       └── spacenet_official_baseline/ # Verified baseline results (topo.json, apls.json)
│
├── sam2_repo/                         # Official Meta SAM 2 framework (submodule / reference)
│   ├── sam2/                          # SAM 2 core modeling (Hiera backbones, FPN necks)
│   └── checkpoints/
│       └── sam2.1_hiera_tiny.pt       # Pretrained SAM 2 checkpoint for Phase 2 adaptation
│
├── scripts/                           # Automation, extraction, and manifest tools
│   ├── README.md                      # Usage guide for operational scripts
│   ├── create_manifest.py             # Generates spacenet_full_manifest.json
│   ├── download_spacenet3_roads.sh    # Resumable AWS downloader for SpaceNet 3 tarballs
│   ├── extract_spacenet3_roads.sh     # Gzip stream checker and extractor
│   ├── download_spacenet.py           # Legacy sample downloader
│   └── download_deepglobe.py          # DeepGlobe dataset downloader
│
└── legacy_raster_experiments/         # Archived exploratory raster segmentation models
    ├── README.md                      # Documents scope and non-comparability of early raster models
    ├── train.py                       # Early SAM 2 raster training script
    ├── train_curriculum.py            # Early frozen-SAM 1 curriculum trainer
    ├── auto_tune.py                   # Loss weight tuning harness
    ├── predict.py                     # Binary mask visualization utility
    ├── rasterize_spacenet.py          # Early GeoJSON rasterizer
    ├── models/                        # SAM1RoadDecoder, RoadFPNDecoder
    ├── datasets/                      # RoadDataset
    ├── utils/                         # Losses (BCE, Dice, Focal) and raster metrics
    └── outputs/                       # Early predicted visual masks
```

---

## 3. Checkpoint Governance & Role Matrix

| Checkpoint | Path | Size | Origin / Provenance | Role in Study | Comparability |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Meta SAM 1** | `checkpoints/sam_vit_b_01ec64.pth` | 375 MB | Meta AI official release | Starting weights for clean from-scratch SAM 1 reproduction | Baseline starting encoder |
| **SAMRoad SpaceNet** | `checkpoints/spacenet_vitb_256_e10.ckpt` | 1.05 GB | SAMRoad official release | Gold-standard reference baseline | **Direct target** (F1 80.11%, APLS 70.85%) |
| **SAMRoad CityScale** | `checkpoints/cityscale_vitb_512_e10.ckpt` | 1.05 GB | SAMRoad official release | Cross-dataset zero-shot transfer | Cross-dataset only; not SpaceNet reproduction |
| **SAM 2 Tiny** | `sam2_repo/checkpoints/sam2.1_hiera_tiny.pt`| 156 MB | Meta AI official release | Starting backbone for Phase 2 SAM 2 adaptation | Foundation encoder for SAM 2 |
| **Early SAM 2** | `checkpoints/sam2_road_spacenet_best.pt` | 3.2 MB | Early project experiment | Early raster decoder proof-of-concept | Archived; non-comparable (no graph/APLS) |
| **Curriculum Tuning** | `checkpoints/curriculum_tuning/*.pt` | Various | Early project experiment | Early frozen-encoder raster ablations | Archived; non-comparable (no graph/APLS) |

---

## 4. Setup & Quick Start Guide

### 4.1 Environment Prerequisites
The environment requires Python $\ge 3.10$, PyTorch $\ge 2.1$, and Go $\ge 1.20$ (for the APLS metric binary):
```bash
# Python dependencies
pip install lightning torchmetrics opencv-python shapely igraph scikit-image tcod rtree addict wandb svgwrite hopcroftkarp
```

### 4.2 Reproducing the Official SpaceNet Baseline (Phase 1, Steps 1–3)
To run inference and compute the official benchmark metrics on the 382 test tiles:
```bash
cd sam_road

# Step 1: Run inference
python3 inferencer.py \
  --config=config/toponet_vitb_256_spacenet.yaml \
  --checkpoint=../checkpoints/spacenet_vitb_256_e10.ckpt \
  --output_dir=spacenet_official_baseline

# Step 2: Compute TOPO F1, Precision, and Recall
cd spacenet_metrics
bash topo.bash save/spacenet_official_baseline

# Step 3: Compute APLS
bash apls.bash save/spacenet_official_baseline
```
Expected output:
- `TOPO 0.8011 Precision 0.9288 Recall 0.7042`
- `APLS 0.7085`

### 4.3 Training SAMRoad From Scratch (Phase 1, Steps 4–6)
Train SAMRoad from the pretrained Meta SAM 1 ViT-B image encoder on consumer hardware (RTX 4050 6GB):
```bash
cd sam_road

WANDB_MODE=offline python3 train.py \
  --config=config/toponet_vitb_256_spacenet_rtx4050.yaml \
  --precision=16-mixed
```

### 4.4 Autonomous SAM-Road++ Pipeline (CVPR 2025 Upgrades)
To fine-tune SAM-Road++ starting from `checkpoints/spacenet_vitb_256_e10.ckpt` (with Node-Guided Resampling and Extended-Line Corridor Topology) and immediately evaluate TOPO F1 and APLS:
```bash
bash scripts/train_and_eval_roadplus.sh
```
This runs:
1. Fast dev sanity check
2. 5-epoch fine-tuning using warm-started weights and gradient accumulation
3. Graph inference across all 382 held-out test tiles
4. Standalone native Go APLS and Python TOPO benchmark scoring
5. Comparison table generation logged to `sam_road/save/spacenet_roadplus_benchmark_summary.txt`
```
- **Hardware Configuration:** Micro-batch size 8, 8 gradient accumulation steps (effective batch size 64), AMP mixed precision.
- **Schedule:** 30 epochs, Adam optimizer, base LR $1 \times 10^{-3}$, encoder LR $1 \times 10^{-4}$.

---

## 5. Phase 2: SAM 2 Architectural Adaptation Roadmap

Phase 2 replaces the ViT-B image encoder with the SAM 2 Hiera backbone while maintaining identical benchmark standards:
- **Identical SpaceNet Split:** Exact same 2,040 train, 127 validation, and 382 test tiles.
- **Identical Evaluation Pipeline:** Exact same graph extraction logic, NMS radii, and APLS / TOPO metrics.
- **Architectural Coupling:** Connect SAM 2 FPN stride-16 features (256-d) to the convolutional Map Decoder and Transformer TopoNet.
- **Training Protocol:** Initialized from `sam2.1_hiera_tiny.pt` or `sam2.1_hiera_base_plus.pt`, trained for 30 epochs with identical gradient accumulation and learning rate schedules.

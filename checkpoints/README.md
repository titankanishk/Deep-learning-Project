# Checkpoint Registry & Governance

This directory houses pretrained foundation weights, official paper checkpoints, and project experimental models.

---

## 1. Checkpoint Governance Matrix

| Checkpoint File | Size | Architecture | Origin / Source | Project Role | Benchmark Comparability |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `sam_vit_b_01ec64.pth` | 375 MB | Meta SAM 1 ViT-B | Official Meta AI Release | **Starting encoder** for clean SAM 1 reproduction | Baseline starting weights |
| `spacenet_vitb_256_e10.ckpt` | 1.05 GB | SAMRoad ViT-B (Map Decoder + TopoNet) | Official SAM-Road (CVPRW 2024) | **Gold-standard reference baseline** | **Primary benchmark baseline** (TOPO F1: 80.11%, APLS: 70.85%) |
| `spacenet_vitb_256_roadplus_latest.ckpt` | 999 MB | SAM-Road++ ViT-B (Node Resampling + Corridor) | Trained in this project (5 epochs) | **Our Upgraded SAM-Road++ model** | **Directly comparable**: TOPO F1: **80.46%** (+0.35%), Precision: **93.20%**, Recall: **70.78%**, APLS: **70.72%** |
| `cityscale_vitb_512_e10.ckpt` | 1.05 GB | SAMRoad ViT-B (512px patch) | Official SAM-Road (CVPRW 2024) | Cross-dataset zero-shot transfer testing | Cross-dataset only; **do not** claim SpaceNet reproduction |
| `sam2_road_spacenet_best.pt` | 3.2 MB | SAM 2 + RoadFPNDecoder | Early project experiment | Archived decoder-only proof-of-concept | Non-comparable (raster-only, 40-tile sample, no graph heads) |
| `sam2_road_spacenet_latest.pt`| 9.8 MB | SAM 2 + RoadFPNDecoder | Early project experiment | Archived training snapshot | Non-comparable (raster-only) |
| `sam2_road_deepglobe_best.pt` | 3.3 MB | SAM 2 + RoadFPNDecoder | Early project experiment | DeepGlobe raster segmentation baseline | DeepGlobe raster only |
| `curriculum_tuning/*.pt` | Various | Frozen SAM 1 + Decoder | Early project experiment | Loss weighting and curriculum learning ablations | Non-comparable (raster-only, no graph heads, no APLS) |

---

## 2. Checkpoint Details & Usage

### 2.1 `sam_vit_b_01ec64.pth`
- **Description:** Official pre-trained weights for the Segment Anything Model (SAM 1) ViT-B image encoder trained on SA-1B.
- **Usage:** Initializer for training SAMRoad from scratch:
  ```bash
  cd sam_road
  WANDB_MODE=offline python3 train.py --config=config/toponet_vitb_256_spacenet_rtx4050.yaml
  ```

### 2.2 `spacenet_vitb_256_e10.ckpt`
- **Description:** Official PyTorch Lightning checkpoint released by the authors of *SAM-Road: Segment Anything Model for Road Network Graph Extraction* (CVPRW 2024).
- **Architecture:** Contains trained weights for `image_encoder` (fine-tuned ViT-B), `map_decoder` (transposed convolutions predicting road & intersection masks), and `topo_net` (3-layer Transformer encoder predicting edge connectivity).
- **Verified Local Performance:** Evaluated on the 382 held-out SpaceNet test tiles:
  - **TOPO F1:** **80.11%** (Paper: 80.52%)
  - **TOPO Precision:** **92.88%**
  - **TOPO Recall:** **70.42%**
  - **APLS:** **70.85%** (Paper: 71.64%)
- **Usage:** Run inference to reproduce the baseline:
  ```bash
  cd sam_road
  python3 inferencer.py --config=config/toponet_vitb_256_spacenet.yaml --checkpoint=../checkpoints/spacenet_vitb_256_e10.ckpt --output_dir=spacenet_official_baseline
  ```

### 2.3 `cityscale_vitb_512_e10.ckpt`
- **Description:** Official SAMRoad model trained on the CityScale dataset with patch size $512 \times 512$.
- **Usage:** Retained exclusively for testing cross-domain generalization (e.g. evaluating CityScale-trained representations on SpaceNet or vice-versa).

### 2.4 Archived Raster Checkpoints (`sam2_road_*.pt`, `curriculum_tuning/`)
- **Description:** Checkpoints from early experiments that trained custom segmentation heads on frozen SAM encoders using a 40-tile sample.
- **Status:** Archived. Kept for experiment history and ablation reference.

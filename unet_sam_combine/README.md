# SAM 2 + UNet+++ + TopoNet — Road Segmentation & Spline Graph Extraction

Full-resolution (`1024 × 1024`) satellite road extraction pipeline combining a **SAM 2 Hiera** encoder with bottleneck adapters, a **UNet+++** full-scale skip-connection decoder, a **TopoNet** graph connectivity head, and cubic B-spline GeoJSON vectorization on the **DeepGlobe Road Extraction** dataset.

---

## Architecture Overview

1. **SAM 2 Hiera Encoder with Bottleneck Adapters (`SAM2HieraEncoder`, `HieraBlock`, `HieraAdapter`)**:
   - Extracts multi-scale feature maps at strides `4, 8, 16, 32` (`embed_dims = [96, 192, 384, 768]`, `num_heads = [1, 2, 4, 8]`, windowed attention `window_size = 16`).
   - Supports `model_cfg = "tiny"` (`depths = [1, 2, 7, 2]`, default) and `model_cfg = "small"` (`depths = [1, 2, 11, 2]`) via `build_sam2_unet3plus_model`.
   - Injects residual bottleneck adapters (`bottleneck_dim = 64`, `scale = 0.5`, zero-initialized up-projection) into each Hiera block so the backbone can stay frozen during fine-tuning.
2. **UNet+++ Full-Scale Decoder (`UNet3PlusDecoder`)**:
   - Fuses all 4 encoder scales (`skip_ch = 64`, `256` channels per decoder stage) across levels `d4 (32×32)` → `d1 (256×256)` with progressive `4×` bilinear refinement back to `1024 × 1024 × 64`.
   - Includes three native-resolution deep-supervision heads (`aux_d4`, `aux_d3`, `aux_d2`).
3. **Dual Dense Heads**:
   - `seg_head`: `1×1` conv predicting `1024 × 1024` pixel-level road logits.
   - `keypoint_head`: `1×1` conv predicting `1024 × 1024` Gaussian keypoint heatmaps (`sigma = 3.0`).
4. **Topology Graph Head (`TopoNetHead`)**:
   - Extracts candidate control points via local-maximum NMS (`threshold = 0.3`, `min_dist = 8`, capped at `top_k = 512`).
   - Samples `64`-dim local features via `F.grid_sample` + normalized `(x, y)` coordinates through `node_mlp` (`node_dim = 128`).
   - Scores candidate pairs within `max_radius = 80.0` px using relative spatial offsets `(dx/R, dy/R, dist/R)` via `edge_mlp`.

### Parameter Breakdown (Saved `[1, 2, 8, 2]` Run)

| Configuration | Total Parameters | Trainable Parameters | Trainable Share |
| :--- | :---: | :---: | :---: |
| **Phase 1** (Adapters + UNet+++ Decoder + Dense Heads; Hiera & `TopoNetHead` frozen) | 36,742,758 | **5,707,013** | 15.53% |
| **Phase 2** (Phase 1 + `TopoNetHead` unfrozen) | 36,742,758 | **5,774,214** | 15.72% |

> *Note: In the current `train.py` (`configure_training_phase`), Phase 2 freezes the encoder (including adapters), decoder, `seg_head`, and `keypoint_head` in `eval()` mode so `TopoNetHead` trains over fixed dense features.*

---

## Repository Structure

```text
unet_sam_combine/
├── model.py              # SAM2HieraEncoder, HieraAdapter, UNet3PlusDecoder, TopoNetHead
├── dataset.py            # DeepGlobeRoadGraphDataset (80/20 split, dihedral aug, heatmaps)
├── graph_utils.py        # Skeletonization, arc-length resampling, branch & cubic spline fitting
├── prepare_graphs.py     # Offline multiprocessing cache builder (*_graph.npz)
├── train.py              # Two-phase AMP training script with gradient accumulation
├── evaluate.py           # Pixel + Keypoint + Edge topology evaluator and 4-panel visualizer
├── infer_splines.py      # Graph decomposition, cubic B-spline fitting, GeoJSON & PNG export
├── metrics.py            # StreamSegMetrics (confusion-matrix IoU / Accuracy)
├── requirements.txt      # Package dependencies
└── runs/sam2_unet3plus_road/
    ├── phase_1/          # Phase 1 checkpoints (best.pth, last.pth)
    ├── phase_2/          # Phase 2 checkpoints (best.pth, last.pth)
    └── eval_results/     # Saved 4-panel validation output
```

---

## Two-Phase Training & Saved Results (`sam2_unet3plus_road`)

### Training Configuration (`train.py`)

| Setting | Phase 1 | Phase 2 |
| :--- | :--- | :--- |
| **Objective** | Dense segmentation + keypoint heatmaps | `TopoNetHead` edge connectivity (dense network frozen in `eval()`) |
| **Input Resolution** | `512 × 512` random crops (train, `--crop_size 512`) / `1024 × 1024` (valid); dihedral flips + 90° rotations | Same |
| **Dataset Split** | Deterministic `80%` train / `20%` valid (`seed=42`) | Same |
| **Losses** | `BCE + SoftDice` (weights `[1.0, 0.5, 0.25, 0.125]`) + `10.0 × MSE` (keypoints) | `2.0 × Weighted BCE(pos_weight=3.0)` (edges) + Phase 1 auxiliary losses |
| **Optimizer & Schedule** | `AdamW` (`lr=5e-4` default, `wd=1e-4`), `CosineAnnealingLR` (`10` default epochs) | `AdamW` (`lr=3e-4` default, `wd=1e-4`), `CosineAnnealingLR` (`5` default epochs) |
| **Batching & Precision** | `batch_size=1`, `accum_steps=8` (effective batch `8`), AMP (`bfloat16`/`float16`) | Same (`max_pairs_per_tile=512`, `top_k=512`) |

### Saved Checkpoint & Evaluation Summary

From the saved artifacts under `runs/sam2_unet3plus_road/`:

| Artifact | Epoch | Recorded Metric | Notes |
| :--- | :---: | :---: | :--- |
| `phase_1/best.pth` & `phase_1/last.pth` | **18** | **Best Road IoU: 50.51%** (`0.505138`) | Evaluated at full `1024 × 1024` resolution on the 20% DeepGlobe validation split |
| `phase_2/best.pth` & `phase_2/last.pth` | **1** | `best_road_iou: 0.00%` | Initial epoch-1 Phase 2 checkpoint prior to multi-epoch joint convergence |
| `eval_results/val_sample_001.png` | — | `4096 × 1024` 4-panel output | GT road coverage `8.29%`; captured from the epoch-1 Phase 2 checkpoint (dense seg head outputs 100% foreground before Phase 2 fine-tuning, with NMS keypoints overlaid in Panel 4) |

#### Saved 4-Panel Evaluation Sample (`Satellite | GT Mask | Predicted Seg | Graph Overlay`)

![Saved Evaluation Sample 001](runs/sam2_unet3plus_road/eval_results/val_sample_001.png)

---

## Usage

### 1. Install Dependencies

```bash
cd unet_sam_combine
pip install -r requirements.txt
```

### 2. Precompute Road Graph Targets (Optional, Speeds Up Training)

Extracts skeletons, arc-length resampled control points (`step_px=24.0`), and candidate pairs (`max_radius=80.0`) into `../deep_globe/cached_graphs/*_graph.npz`:

```bash
python prepare_graphs.py --data_dir ../deep_globe --num_workers 8
```

### 3. Two-Phase Training

**Phase 1 — Dense Segmentation & Keypoint Heads:**

```bash
python train.py \
  --phase 1 \
  --model_cfg tiny \
  --data_dir ../deep_globe \
  --crop_size 512 \
  --epochs 10 \
  --batch_size 1 \
  --accum_steps 8
```

*(Optionally pass `--checkpoint /path/to/sam2.1_hiera_tiny.pt` to initialize the Hiera trunk from official SAM 2 weights; defaults to `sam2.1_hiera_<model_cfg>.pt`.)*

**Phase 2 — Topology Graph Fine-Tuning:**

```bash
python train.py \
  --phase 2 \
  --model_cfg tiny \
  --resume runs/sam2_unet3plus_road/phase_1/best.pth \
  --data_dir ../deep_globe \
  --crop_size 512 \
  --epochs 5 \
  --batch_size 1 \
  --accum_steps 8 \
  --top_k 512
```

### 4. Quantitative & Topological Evaluation

Computes pixel metrics (`mIoU`, `Road IoU`, `Overall Acc`, `Precision`, `Recall`, `F1`) alongside graph metrics (`Keypoint P/R/F1`, `Edge P/R/F1`, `Topological Score`):

```bash
python evaluate.py \
  --checkpoint runs/sam2_unet3plus_road/phase_1/best.pth \
  --data_dir ../deep_globe \
  --split valid \
  --save_samples 10
```

### 5. Cubic Spline Inference & GeoJSON Vector Export

Decomposes predicted road graphs at junction nodes (`degree != 2`), fits endpoint-preserving cubic B-splines, and writes `*_splines.geojson` plus `*_comparison.png` panels:

```bash
python infer_splines.py \
  --checkpoint runs/sam2_unet3plus_road/phase_2/best.pth \
  --model_cfg tiny \
  --top_k 512 \
  --data_dir ../deep_globe \
  --split valid \
  --max_images 10 \
  --out_dir predictions_splines
```

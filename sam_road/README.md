# SAM-Road Framework: Graph Extraction & Topology Benchmark

Official implementation and benchmark suite for **SAM-Road: Segment Anything Model for Large-Scale, Vectorized Road Network Extraction from Aerial Imagery** (CVPRW 2024), adapted for reproducible local execution on consumer hardware (RTX 4050 6GB VRAM).

---

## 1. Verified Official Baseline Performance

The official checkpoint `checkpoints/spacenet_vitb_256_e10.ckpt` was evaluated locally across all 382 held-out test tiles using the official evaluation suite:

| Metric | Local Baseline Result | Paper Target | Status |
| :--- | :---: | :---: | :---: |
| **TOPO F1** | **80.11%** | **80.52%** | **Replicated (~0.4% delta)** |
| **TOPO Precision** | **92.88%** | — | High-fidelity graph extraction |
| **TOPO Recall** | **70.42%** | — | Clean network connectivity |
| **APLS** | **70.85%** | **71.64%** | **Replicated (~0.8% delta)** |

- **Inference Runtime:** 2,094.4 seconds across 382 tiles (~5.48s per tile).
- **Full Outputs:** Saved under `save/spacenet_official_baseline/` (`topo.json`, `results/apls.json`, predicted `.p` vector graphs, and visual overlays).

---

## 2. Directory Structure & Key Files

| File / Folder | Role & Functionality |
| :--- | :--- |
| `config/` | Experiment configurations: <br>• `toponet_vitb_256_spacenet.yaml`: Original paper config (batch size 64). <br>• `toponet_vitb_256_spacenet_rtx4050.yaml`: Hardware-adapted config (batch size 8, grad accum 8, AMP). |
| `model.py` | PyTorch Lightning module implementing: <br>• SAM 1 ViT-B image encoder (fine-tuned) <br>• Convolutional transposed Map Decoder (road & keypoint masks) <br>• `BilinearSampler`: Feature interpolation at candidate coordinates <br>• `TopoNet`: 3-layer Transformer encoder predicting edge connectivity |
| `dataset.py` | `SatMapDataset` implementing dynamic spatial cropping ($256 \times 256$), data augmentation, and candidate graph point pair sampling. |
| `train.py` | Model training script with support for gradient accumulation, mixed precision (`16-mixed`), and offline WandB logging. |
| `inferencer.py` | Full-tile evaluation script: sliding-window inference, mask thresholding, point extraction, TopoNet query evaluation, and graph pickle serialization. |
| `graph_extraction.py`| Vector graph generation algorithms, spatial non-maximum suppression (NMS), and candidate point extraction. |
| `graph_utils.py` | Coordinate transforms between image pixel space and Sat2Graph / NetworkX adjacency formats. |
| `spacenet/` | SpaceNet benchmark data root: <br>• `data_split.json`: Official 2,040 / 127 / 382 split <br>• `RGB_1.0_meter/`: Standard $400 \times 400$ imagery and `*__gt_graph.p` ground-truth graphs <br>• `processed/`: 2,549 road masks and keypoint masks <br>• `generate_labels.py`: Label generation script |
| `spacenet_metrics/` | Official benchmark metric suite: <br>• `topo.bash`, `topo.py`: TOPO Precision, Recall, and F1 <br>• `apls.bash`, `apls.py`: Average Path Length Similarity <br>• `apls/apls_eval`: Native compiled Go binary with `rtreego` |
| `save/` | Directory where inference runs and evaluation results are logged. |

---

## 3. How to Reproduce Baseline Evaluation

To re-run inference and evaluation of the official checkpoint:
```bash
cd sam_road

# 1. Run inference across all 382 held-out test tiles
python3 inferencer.py \
  --config=config/toponet_vitb_256_spacenet.yaml \
  --checkpoint=../checkpoints/spacenet_vitb_256_e10.ckpt \
  --output_dir=spacenet_official_baseline

# 2. Run TOPO evaluation (Precision, Recall, F1)
cd spacenet_metrics
bash topo.bash save/spacenet_official_baseline

# 3. Run APLS evaluation
bash apls.bash save/spacenet_official_baseline
```

---

## 4. How to Train SAMRoad from Scratch (Phase 1 Reproduction)

Using the hardware-adapted configuration on the local RTX 4050 GPU:
```bash
cd sam_road

WANDB_MODE=offline python3 train.py \
  --config=config/toponet_vitb_256_spacenet_rtx4050.yaml \
  --precision=16-mixed
```
- **Initialization:** Starts from `checkpoints/sam_vit_b_01ec64.pth`
- **Schedule:** 30 epochs, Adam optimizer, base LR $10^{-3}$, encoder LR $10^{-4}$
- **Batch Size:** Micro-batch size 8 $\times$ 8 gradient accumulation steps = **effective batch size 64**.

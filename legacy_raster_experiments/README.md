# Legacy Raster Segmentation Experiments

This directory preserves the earlier, exploratory road segmentation pipeline developed prior to migrating to the official **SAM-Road** vector graph extraction benchmark.

---

## 1. Overview & Purpose

The scripts and models here implemented a **raster-only (binary mask) segmentation** approach:
- Frozen SAM 1 / SAM 2 image encoders producing dense feature maps.
- Custom convolutional upsampling decoders predicting pixel-level road masks ($1024 \times 1024$ or $1300 \times 1300$).
- Trained on a small 40-tile sample (`data/SpaceNet_Roads_Sample`, now safely decommissioned) using arbitrary 80/20 train/test splits.
- Evaluated solely using raster overlap metrics: Dice loss, Binary Cross-Entropy (BCE), and pixel IoU.

> [!NOTE]
> **Why these are not directly comparable to SAMRoad:**
> 1. **No Topology Head:** These models output only raster probability maps without predicting road graph connectivity or intersection topology.
> 2. **No Graph Extraction / APLS:** Raster IoU/F1 measures pixel overlap, whereas the official road extraction literature evaluates **Average Path Length Similarity (APLS)** and **TOPO graph F1** on reconstructed vector networks.
> 3. **Non-standard Split:** Evaluated on an arbitrary 40-tile sample rather than the official 2,549-tile SpaceNet 3 benchmark split (2,040 train / 127 val / 382 test).

---

## 2. Directory Index & File Map

| File / Folder | Purpose & Functionality |
| :--- | :--- |
| `train.py` | PyTorch training script for early SAM 2 road mask decoder on raster data. |
| `train_curriculum.py` | Curriculum learning trainer with frozen SAM 1 encoder and compound Dice/BCE losses. |
| `auto_tune.py` | Hyperparameter tuning harness exploring loss weighting, learning rates, and schedulers. |
| `predict.py` | Raster inference script producing binary road mask predictions and visual overlays. |
| `rasterize_spacenet.py` | Early rasterization script converting SpaceNet GeoJSON vector linestrings to pixel masks. |
| `dataset.py` | Early basic dataset loader for paired satellite images and raster masks. |
| `datasets/road_dataset.py` | Dataset implementation with Albumentations augmentations for satellite chips. |
| `models/sam1_road.py` | PyTorch module wrapping frozen SAM 1 ViT-B with `SAM1RoadDecoder` (4-stage ConvTranspose). |
| `models/sam2_road.py` | PyTorch module wrapping frozen SAM 2 Hiera with multi-scale `RoadFPNDecoder`. |
| `utils/losses.py` | Compound loss functions (`CompoundBCEWithDiceLoss`, `CompoundFocalWithDiceLoss`). |
| `utils/metrics.py` | Pixel-level evaluation metrics (IoU, precision, recall, dice score). |
| `outputs/` | Visualizations, comparison plots, and qualitative overlays generated during early experiments. |

---

## 3. Usage (Archival Reference)

To inspect or run legacy raster training from this folder:
```bash
cd legacy_raster_experiments

# Run early raster decoder training
python3 train.py --epochs 20 --batch_size 4 --lr 1e-4

# Run curriculum learning with frozen SAM 1
python3 train_curriculum.py --epochs 15 --loss bce_dice
```

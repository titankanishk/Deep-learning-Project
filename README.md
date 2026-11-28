# Orientation-Aware & Topology-Preserving Road Graph Extraction (`smriti` branch)

This branch implements **`road_topo_net`**, a PyTorch road network graph extraction framework built around **CNN / ConvNeXt multi-task backbones, differentiable Soft-clDice topology loss, 2D road orientation fields, and tangent-guided graph gap bridging**.

It is designed as an independent, complementary modeling approach alongside the rest of Group-19:
- **`kanishk`**: SAM 1 ViT-B + TopoNet / SAM-Road++ (node-guided resampling + extended-line corridor features) on SpaceNet 3.
- **`suyash`**: UNet3+ and SAM 2 Hiera + UNet+++ with spline control-point heatmaps.
- **`Jorawar`**: DeepGlobe mask-to-graph preprocessing for SAM-Road++.
- **`smriti` (this branch)**: **DLinkNet34-MultiTask** & **ConvNeXtFPNTopo** (with Strip Pooling + 2D Orientation Field $(\cos 2\theta, \sin 2\theta)$ + Soft-clDice + Curved Bezier `OrientationTopoHead` + Tangent-Guided Graph Gap Bridging).

---

## Architecture Highlights

1. **Two Distinct Backbones (`road_topo_net/models/`)**:
   - **`DLinkNet34MultiTask`**: ResNet-34 encoder + multi-scale dilated center bottleneck (dilations 1, 2, 4, 8) + skip decoder + multi-task heads.
   - **`ConvNeXtFPNTopo`**: Hierarchical ConvNeXt-Tiny encoder + Feature Pyramid Network + `StripPoolingBlock` (horizontal/vertical long-range road context) + `OrientationTopoHead` (samples candidate edge corridors along orientation-steered quadratic Bezier curves).
2. **Topology-Preserving Multi-Task Objective (`road_topo_net/losses.py`)**:
   - **Road Mask**: `0.5 * BCEWithLogits + 0.5 * Dice`
   - **Connectivity**: `SoftclDiceLoss` (differentiable soft-skeletonization centerline Dice)
   - **Junction/Endpoint Keypoints**: `BinaryFocalLoss`
   - **2D Road Orientation Field**: $\pi$-periodic $(\cos 2\theta, \sin 2\theta)$ angular alignment loss masked to foreground road pixels
   - **Graph Edge Classifier**: `BCEWithLogits` on candidate node pairs
3. **Orientation-Guided Graph Extraction (`road_topo_net/graph_extractor.py`)**:
   - Extracts 1-px skeletons reinforced by junction heatmaps, bridges broken occlusion gaps whose endpoint tangents and predicted orientation field align, prunes short spurs, and exports standard `{(row, col): [(row, col), ...]}` graph pickles compatible with SpaceNet/DeepGlobe pipelines.
4. **Unified Evaluation & Error Stratification (`road_topo_net/metrics.py`, `evaluate.py`)**:
   - Reports Pixel IoU/F1, hard-skeleton **clDice**, **TOPO-style centerline F1**, **Keypoint Node F1**, gap-bridging delta, and error stratification by **junction degree** and **polyline curvature**.

---

## Quick Start

### 1. Run Unit & Integration Tests
```bash
python3 -m pytest tests/ -v
```

### 2. Run MPS Smoke Training & Evaluation (Apple Silicon / CUDA / CPU)
```bash
python3 -m road_topo_net.train --config configs/smoke_mps.yaml
python3 -m road_topo_net.evaluate \
  --config configs/smoke_mps.yaml \
  --checkpoint checkpoints_smriti/smoke_convnext_mps/best.pt \
  --output_dir outputs/smoke_eval
```

### 3. Run Controlled Model & Loss Ablation
```bash
python3 scripts/run_ablation.py --base_config configs/smoke_mps.yaml --output_dir outputs/ablation
```

### 4. Train on SpaceNet 3 or DeepGlobe
Point `configs/dlinknet34_spacenet.yaml` or `configs/convnext_fpn_deepglobe.yaml` to your local dataset directory and run:
```bash
python3 -m road_topo_net.train --config configs/dlinknet34_spacenet.yaml
```

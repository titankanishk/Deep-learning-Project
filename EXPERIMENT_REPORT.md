# Experiment & Verification Report (`smriti` branch)

## 1. Environment & Execution Summary
- **Hardware**: Apple MacBook Air (M3, 16 GB unified memory), PyTorch `2.14.0` with **MPS** acceleration (`torch.backends.mps.is_available() == True`).
- **Automated Tests**: `python3 -m pytest tests/ -v` — **7/7 passed in 3.98s** (covering `DLinkNet34MultiTask` & `ConvNeXtFPNTopo` forward/backward passes, unit-norm orientation vectors, `SoftclDiceLoss` connectivity sensitivity, `OrientationLoss`, MPS execution, orientation-guided occlusion gap bridging, and curvature/junction stratification).

## 2. MPS Smoke & Ablation Runs (Synthetic Curved-Road + Occlusion Benchmark)
All runs executed natively on `mps` for 4 epochs (24 train / 8 val tiles, `128x128` resolution, random init `pretrained_backbone: false`):

| Run ID | Experiment | Model | Best Val IoU | Best Val clDice | Eval IoU (t=0.45) | Eval clDice | TOPO F1 (Raw) | TOPO F1 (Orient Bridge) | Wall Time (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c58c81db` | `smoke_convnext_mps` | `convnext_fpn_topo` | 0.6038 | 0.9775 | 0.5458 | 0.9711 | 0.9966 | 0.9966 | 15.97 |
| `0f38644d` | `ablation_1_dlinknet_bce_dice` | `dlinknet34_topo` | 0.8340 | 0.9785 | 0.8742 | 0.9814 | 0.9974 | 0.9974 | 11.85 |
| `eba86078` | `ablation_2_dlinknet_cldice_orient` | `dlinknet34_topo` | 0.8259 | 0.9777 | 0.8608 | 0.9815 | 0.9985 | 0.9978 | 7.26 |
| `068153bc` | `ablation_3_convnext_fpn_topo` | `convnext_fpn_topo` | 0.6032 | 0.9778 | 0.5470 | 0.9713 | 0.9981 | 0.9981 | 7.85 |

### Observations
- On short 4-epoch from-scratch runs, the lighter ResNet-34 encoder in `dlinknet34_topo` converges faster in pixel IoU (`0.86–0.87`) than `convnext_fpn_topo` (`0.55` eval IoU, `0.97` clDice), while both achieve >0.996 TOPO F1 on the smoke tiles.
- Real-dataset evaluation requires downloading SpaceNet 3 (`configs/dlinknet34_spacenet.yaml`) or DeepGlobe (`configs/convnext_fpn_deepglobe.yaml`) with `pretrained_backbone: true` and running 30 epochs.

# SAM 1 Road Segmentation — Hyperparameter Tuning Leaderboard
*Last Updated: 2026-11-03 00:11:18*

| Rank | Experiment | Loss Type | Pos Wt | S1 LR | S2 LR | DeepGlobe IoU | SpaceNet IoU | SpaceNet Dice | Optimal Thresh |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | `Exp4_Fast_LR_pos2.5` | `bce_dice` | `2.5` | `2.0e-04` | `4.0e-05` | **0.4794** | **0.1355** | 0.2386 | `0.30` |
| **#2** | `Exp2_BCE_Dice_pos4.0_lr1e-4` | `bce_dice` | `4.0` | `1.0e-04` | `2.0e-05` | **0.4660** | **0.1349** | 0.2378 | `0.60` |
| **#3** | `Exp3_Focal_Dice_lr1e-4` | `focal_dice` | `N/A` | `1.0e-04` | `2.0e-05` | **0.4656** | **0.1283** | 0.2274 | `0.45` |
| **#4** | `Exp1_BCE_Dice_pos2.5_lr1e-4` | `bce_dice` | `2.5` | `1.0e-04` | `2.0e-05` | **0.4585** | **0.1250** | 0.2223 | `0.60` |

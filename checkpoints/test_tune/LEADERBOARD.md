# SAM 1 Road Segmentation — Hyperparameter Tuning Leaderboard
*Last Updated: 2026-11-02 18:54:31*

| Rank | Experiment | Loss Type | Pos Wt | S1 LR | S2 LR | DeepGlobe IoU | SpaceNet IoU | SpaceNet Dice | Optimal Thresh |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | `Exp2_BCE_Dice_pos4.0_lr1e-4` | `bce_dice` | `4.0` | `1.0e-04` | `2.0e-05` | **0.0398** | **0.0889** | 0.1634 | `0.50` |
| **#2** | `Exp3_Focal_Dice_lr1e-4` | `focal_dice` | `N/A` | `1.0e-04` | `2.0e-05` | **0.0398** | **0.0833** | 0.1538 | `0.45` |
| **#3** | `Exp4_Fast_LR_pos2.5` | `bce_dice` | `2.5` | `2.0e-04` | `4.0e-05` | **0.0398** | **0.0756** | 0.1406 | `0.55` |
| **#4** | `Exp5_Conservative_pos3.0` | `bce_dice` | `3.0` | `8.0e-05` | `1.5e-05` | **0.0398** | **0.0519** | 0.0986 | `0.50` |
| **#5** | `Exp1_BCE_Dice_pos2.5_lr1e-4` | `bce_dice` | `2.5` | `1.0e-04` | `2.0e-05` | **0.0398** | **0.0336** | 0.0650 | `0.40` |

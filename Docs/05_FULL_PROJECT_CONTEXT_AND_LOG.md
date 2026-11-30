# Full Project Context, Design Rationale & Engineering Log

This document serves as the **complete chronological memory** of our research, bugs caught, infrastructure fixes, design debates, external suggestions audited, and experimental decisions—so any teammate, grader, or future session can read this file and have 100% context.

---

## 1. Repository Separation Rationale (`sam_road/` vs. `extensions/`)

- **`sam_road/` (Embedded Base Framework):** Holds the SAM-Road / SAM-Road++ training loop, SpaceNet/CityScale dataset partitions, metric wrappers (`topo.bash` / `apls.bash`), Meta SAM ViT-B backbone (`sam/`), and baseline/experiment configs.
- **`extensions/` (All Custom Code Added by Us):** Holds all original modules built cleanly via zero-init hooks without altering baseline weights:
  - [`extensions/multiscale_toponet.py`](../extensions/multiscale_toponet.py) — `PairScaleFusion`, `FineFeatureSpatialAdapter`, `MultiWidthBilinearCorridor`, `EndpointLocalContext`, `ViTMidFeatureAdapter`, `HighResStemSkip`, `soft_dice_loss`, `soft_cldice_loss`, `apply_mask_gap_occlusion`.
  - [`extensions/node_diagnostics.py`](../extensions/node_diagnostics.py) — Candidate node recall / precision / Chamfer logging during validation epochs.
  - [`extensions/on_policy_nodes.py`](../extensions/on_policy_nodes.py) — Inference NMS + Dijkstra relabeling for Phase 1 `A3`.
  - [`extensions/error_stratification.py`](../extensions/error_stratification.py) — Curvature bins & degree-based node breakdown.
  - [`extensions/tests/`](../extensions/tests/) — Automated CPU + CUDA FP16 parity/gradient tests (`8/8` passing).

---

## 2. Chronological Research & Debugging Trail

### Stage 0 — Baseline Lock & Benchmark Infrastructure (`Nov 15 – Nov 17`)
1. Downloaded official SpaceNet 3 data (`2,549` tiles: `2,040` train / `127` val / `382` test) and verified official `spacenet_vitb_256_e10.ckpt` parity (`Test F1 = 0.8011, APLS = 0.7085`).
2. Trained our clean 5-epoch **Controlled SAM-Road++ Baseline** (`0f2622ec656b`, seed `42`, `batch=8`, `accum=8`):
   - **Validation (`127`):** `TOPO F1 = 0.8803` (`P = 0.9573, R = 0.8148`), `APLS = 0.8936`, `Road IoU = 0.6699`, `KP IoU = 0.2781`.
   - **Test (`382`):** `TOPO F1 = 0.8048`, `APLS = 0.7140`; **DeepGlobe (`1,226`):** `IoU = 0.1630`, `clDice = 0.3181`.
3. **Host OOM Root-Cause Fix (`sam_road/dataset.py`):** Early runs on 15 GB host RAM + 8 GB swap died from OS OOM kills (`~4.5 GB` RSS). Profiling found `2,040` live C++ `rtree.index.Index()` instances + eager full-dataset RGB loading. Replacing `rtree` with vectorized NumPy bounding-box pruning + lazy array reads cut peak training RAM `>50%` (`4.5 GB → 2.1 GB`).

### Stage 1 — Phase 1 Node Resampling & Curved Evidence (`Nov 17 – Nov 20`)
- Screened 2-hour ablations across seeds `42, 43, 44`: softmax resampling (`a1_softmax`, `0.9805`), dual resampling (`a2_sources`, `0.9818`), FP negatives (`a2_false_positives`, `0.9820`), on-policy NMS + Dijkstra (`a3_nms_gt`, collapsed to **`0.5949`**), and 4-channel tangent fields + cubic Hermite curved corridors (`a0b1`, `full_best_1`).
- **Three Bugs Audited & Resolved:**
  1. Expanding `map_decoder.7` (`2 → 4` channels) broke `_load_pretrained_checkpoint()` shape matching, resetting keypoint weights (`keypoint_iou: 0.203 → 0.0004–0.0212`). Fixed via slice-wise weight transfer in `model_roadplus.py`.
  2. Lightning's patch-level `val topo_f1 (~0.982)` only evaluated easy GT pairs and missed actual graph degradation (`full_best_1` scored `Test F1 = 0.8030 < 0.8048`).
  3. Added `--split validation` to [`inferencer.py`](../sam_road/inferencer.py) and [`scripts/evaluate_spacenet.py`](../scripts/evaluate_spacenet.py) so all Phase 2 selection happened strictly on 127 extracted validation graphs.

### Stage 2 — Phase 2 Multi-Scale TopoNet & ViT Skips (`Nov 25 – Nov 27`)
- Designed zero-init residual modules (`Exp 1 – Exp 4`) + Plaksha HPC SLURM scratch staging pipeline (`scripts/hpc_exp{3..5}.sh`, `--data_worker_num=4` cut 5-epoch runtime `~5.5h` local / `3.3h` NFS $\rightarrow$ **`2.0h`** within the 30h `course` QOS limit).
- **Results:**
  - `Exp 1` (`b5f7e7fc`): `TOPO F1 0.8839`, Vegas `+0.0090`, but `scale_gate` collapsed `0.50 → 0.17` (`train_topo_loss ~0.0005`).
  - `Exp 2` (`05c11a79`): Shanghai `0.8644`, **Paris crashed `0.7584 → 0.7171`** (`±5.5px` bled across narrow alleys).
  - `Exp 3` (`0ddc3c14`): Endpoint polar radar jumped **Paris Val F1 `+0.0479` (`0.8063`)** and `Endpoint Recall 0.5969`.
  - **`Exp 4` (`93aafa0ec98e`):** Joint `PairScaleFusion (Exp 1) + FineSpatial + ViTMid Block 5` (`seed=42`) achieved Val TOPO F1 `0.8848` (`+0.0045` vs baseline, `+0.0009` vs Exp 1), Recall `0.8225`, APLS `0.8885` (`< 0.8936` base), aggregate Test parity (`80.36 / 71.46` vs `80.48 / 71.40`, below published `81.57 / 73.44`), Test Paris `+0.0375` F1, and DeepGlobe Zero-Shot **IoU `0.1801` (`+10.5%` rel.)**.

### Stage 3 — Structural Failure Audit & `Exp 5` Breakthrough/Trap (`Nov 26 – Nov 27`)
- Quantified why Exp 1–4 APLS stayed below Baseline (`0.8936`):
  1. `1,038–1,109` (`~12.6%`) of GT edges lacked any predicted node within `12 px`.
  2. Single shadow bridge drops (`AOI_4_Shanghai_485`, `road_min = 0.094`) collapsed tile APLS by `-0.24` to `-0.33`.
- Built **Exp 5** (`876a8a5e9f8d`): `HighResStemSkip (71K)` + `ViT [5,8]` into **both** Decoder & TopoNet + `Soft-clDice (0.06)` + `Road Dice (0.04)` + `KP Dice (0.03)` + random mask gaps + `3×` Topo loss.
- **Checkpoint Discovery:** Training ran all 5 epochs on HPC (`val_loss`: `0.165, 0.161, 0.172, 0.164, 0.168`), yet `--save_top_k=1` monitoring noisy `val_loss` kept `epoch=1-step=2646.ckpt` (`val_loss=0.161`, `last.ckpt` un-updated). Even at 40% training (`2,646` vs `6,615` steps), Exp 5 broke the mask & curvature ceiling (`Road R 0.8761`, `Straight/Mod/Sharp F1 0.8915/0.8995/0.9022` vs Baseline `0.8879/0.8948/0.8977`, `456` comps), while revealing **`KP_DICE_WEIGHT=0.03` dropped KP Prec `0.455 → 0.408`** and suppressed road continuation dots in NMS (`13,347 → 13,303`).

### Stage 4 — Critical Design Audit & `Exp 6` Synthesis (`Nov 28 – Nov 29`)
- Audited external literature suggestions (separate KP loss, offset head, adaptive NMS, RGB shadow cutouts, hard pair mining, teacher distillation, multi-stage training) directly against our SpaceNet data:
  - **Rejected Gaussian Focal + Sub-Pixel Offset:** Verified `keypoint_mask_*.png` GT is strictly binary `{0, 255}`, and offset error isn't causing `12.6%` completely missing edges.
  - **Rejected Re-running Node Resampling / Global `NMS=8`:** Already falsified in Phase 1 (`A1–A3`), and halving `ROAD_NMS_RADIUS=16` crowds `MAX_NEIGHBOR_QUERIES=16` neighbors, shrinking edge reach `<64 px`.
  - **Rejected Exp 4 Distillation:** Exp 4 had `113` broken bridges (`477` comps > Exp 5 `456`), so distilling it locks in bridge cuts.
  - **Accepted & Built into `Exp 6` (`3f4db2e4e5ce`):** Dropped `KP_DICE_WEIGHT = 0.0`, added train-only **RGB Shadow Occlusion (`prob=0.5`, GT intact)**, **Road-Focused Mask Gaps**, **Mean-Normalized Focal Topo Loss ($\gamma=1.5$)**, and `--save_last_only` (saving `Epoch 4 = 6,615` steps cleanly in `1.0 GB`).
- **Exp 6 Findings:**
  - At default cutoffs (`0.705 / 0.341`): highest precision overall (`0.9644`) with conservative recall (`0.8008`, `F1 = 0.8751`, `APLS = 0.8739`).
  - Post-hoc threshold calibration (`0.55 / 0.28`, non-comparable without a calibrated baseline) recovered Recall (`0.8213`) and APLS (`0.8853`, Vegas APLS `0.9339`, `440` comps), yet remained below Baseline F1/APLS (`0.8803 / 0.8936`) with lower Precision (`0.9472 < 0.9573` baseline; fewer components alone does not prove higher connectivity).
  - Meanwhile, heavy `50–80%` RGB darkening reduced clean-tile `Road IoU` (`0.6582`) and DeepGlobe zero-shot IoU (`0.1623`), leaving **Exp 4 (`93aafa0ec98e`)** as our selected single-seed Validation TOPO F1 candidate (Test stayed at parity overall: `80.36 / 71.46` vs. `80.48 / 71.40`, with Paris Test `+0.0375` F1 & DeepGlobe IoU `+10.5%` rel.).

---

## 3. Complete Documentation & Artifact Map

| Document | Audience / Purpose | Link |
| :--- | :--- | :--- |
| **Video Demo Guide** | Exact 30s/30s/2m/4m storyboard, script & visual cues | [`01_VIDEO_DEMO_SCRIPT_AND_GUIDE.md`](01_VIDEO_DEMO_SCRIPT_AND_GUIDE.md) |
| **Math & Deep Dive** | Equations, architectures, overlay figures & failure causes | [`02_EXPERIMENTS_MATH_AND_DEEP_DIVE.md`](02_EXPERIMENTS_MATH_AND_DEEP_DIVE.md) |
| **SAM-Road++ for Beginners** | Intuitive analogies for every module | [`03_SAMROAD_PLUS_FOR_BEGINNERS.md`](03_SAMROAD_PLUS_FOR_BEGINNERS.md) |
| **Viva & Defense Guide** | Honest scientific narrative & tough Q&A prep | [`04_VIVA_AND_DEFENSE_GUIDE.md`](04_VIVA_AND_DEFENSE_GUIDE.md) |
| **Full Project Context** | This complete engineering & thinking ledger | [`05_FULL_PROJECT_CONTEXT_AND_LOG.md`](05_FULL_PROJECT_CONTEXT_AND_LOG.md) |
| **Quant Report & Guide** | Master tables & plain-English overview | [`WEEKLY_EXPERIMENTS_REPORT.md`](WEEKLY_EXPERIMENTS_REPORT.md), [`EXPERIMENTS_SIMPLE_GUIDE.md`](EXPERIMENTS_SIMPLE_GUIDE.md) |
| **Presentation Deck** | 14-slide 16:9 PowerPoint presentation | [`WEEKLY_EXPERIMENTS_PRESENTATION.pptx`](WEEKLY_EXPERIMENTS_PRESENTATION.pptx) |

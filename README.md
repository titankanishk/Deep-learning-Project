# Pixel to Path

**Topology-Aware & Multi-Scale Satellite Road Graph Extraction (`SpaceNet 3` & `DeepGlobe` Zero-Shot)**  
Built cleanly on top of [`SAM-Road / SAMRoadplus`](sam_road/) with modular PyTorch architectural extensions, topology losses, and diagnostic suites isolated in [`extensions/`](extensions/).

> **Why "Pixel to Path"?**  
> Standard pixel segmentation (`Road IoU`) misses `4-pixel` shadowed bridges without hurting pixel overlap—yet a single severed crossing splits an entire city neighborhood and drops GPS shortest-path routing (`APLS`) by `0.24 – 0.33`. **Pixel to Path** investigates what actually breaks road graph extraction across four distinct city morphologies (`Vegas`, `Paris`, `Shanghai`, `Khartoum`) and resolves those failures cleanly with an **Asymmetric Decoupled Road Decoder (`Model 2`)** and a validation-gated **Stage-4 Topological Bridge Closure (`Model 1`)**.

---

## Key Achievements at a Glance

* **Best Held-Out SpaceNet Test Graph Routing (`382` tiles):** **`Model 2` (`AsymmetricRoadDecoderHead`, `b28b2d36e4aa`)** achieves **`0.7204` Test APLS** (`+0.0064` over Controlled Baseline `0.7140`, `+0.0119` over Official `e10` `0.7085`) and **`0.8056` Test TOPO F1** (`P=0.9313, R=0.7097`) in just `5` fine-tuning epochs (`6,615` steps).
* **Major Urban Geometry Gains on Unseen Test Cities:** **`+0.0306` APLS in `AOI_3_Paris`** (`0.6111 → 0.6417`), **`+0.0187` APLS in `AOI_4_Shanghai`** (`0.6039 → 0.6226`), and **`0.8493` Test Sharp-Bend F1** (`+0.0119` vs Baseline `0.8374`).
* **Strong Zero-Shot Cross-Domain Transfer (`DeepGlobe 1,226` images @ `1.0 m/px`):** `Exp 4` (`ViT Block 5`) lifts rural DeepGlobe IoU by **`+10.5%` relative** (`0.1630 → 0.1801`, `clDice: 0.3181 → 0.3471`); `Model 2` delivers **`0.1771` IoU** (`+8.7%` relative) and **`0.3357` clDice** (`0.3612` skeleton F1).
* **Honest Scientific & Engineering Rigor:** Documented both falsified hypotheses (`Phase 1` node resampling & curved Hermite splines on SpaceNet; `Model 1` Stage-4 bridge stitching selecting `tau = 1.01 / +0 edges` due to `95.2%` parallel-street false positives) and caught three silent pipeline bugs before Phase 2.

---

## Showcase Across All Four SpaceNet Cities & DeepGlobe Zero-Shot

![Model 2 SpaceNet All-City and DeepGlobe Extractions](Docs/figures/experiments/exp_12_model2_b28b2d.png)

---

## 1. Architecture & Where Every Novelty Lives

### 1.1 Baseline Pipeline (`SAM-Road++` / `SAMRoadplus`)

![Baseline SAM-Road++ Pipeline](Docs/figures/arch_baseline.png)

* **Encoder:** Frozen/fine-tuned `SAM ViT-B` (`256×256` RGB → `16×16×256` tokens @ `16 m/px`).
* **Map Decoder (`map_decoder`):** `4×` upsampling back to `256×256` Keypoint (`S_kp`) & Road (`S_road`) heatmaps.
* **Priority NMS (`extract_graph_points`):** Places VIP Keypoints (`priority=1.0`, `ITSC_NMS_RADIUS=8 px`) before continuation dots (`ROAD_NMS_RADIUS=16 px`).
* **Edge Classifier (`TopoNetPlus`):** `3-layer` Transformer reading `max_nbr=16` neighbors within `64 px`, fusing bilinear endpoint features, normalized `(dx, dy)`, and `150` straight-line `vectorized_extendline` road-mask samples (`extend_length=8 px`).

---

### 1.2 Where All Phase 2 & Phase 3 Novelties Plug Into the Baseline

![Overview of Phase 2 and Model 2 Novelties Inside Baseline](Docs/figures/phase2_overview/phase2_novelties_in_baseline.png)

Every innovation attaches cleanly to three specific points without breaking baseline initialization (`zero-init` residuals):

1. **Encoder & High-Res Skips (`Exp 4`, `Exp 5`, `Model 2`):** Tapping mid-layer **`ViT Block 5`** (preserving crisp alleys blurred out by `Block 11`) and **`HighResStemSkip`** (`256×256` raw RGB conv features at `/1, /2, /4`).
2. **Asymmetric Decoupled Decoder (`Model 2`, `DETACH_ROAD_BASE = True`):** Stop-gradient barrier `sg[f_base]` lets `Soft-clDice` (`0.06`) + `Dice` (`0.04`) sharpen thin road bridges inside a residual road head **without blurring VIP Keypoints** under Priority NMS (solving `Exp 5`'s KP precision collapse!).
3. **TopoNet Edge Context & Stage-4 Closure (`Exp 1–3`, `Model 1`):** `PairScaleFusion` (`s=4` fine endpoints), `EndpointLocalContext` directional polar radar (`Paris +4.79%` Val F1), and Stage-4 `BridgeClosureNet` (`30-dim` ResMLP gated by validation APLS).

---

### 1.3 Phase 1 (`1A–3A` & `1B–3B`) & Final Model 1 / Model 2 Flow

| Phase 1-A: On-Policy Node Resampling (`1A → 2A → 3A`) | Why 1B & Phase 1-B: Curved Hermite Splines (`1B → 2B → 3B`) |
| :---: | :---: |
| ![Phase 1-A Visual](Docs/figures/phase1_2slides/slide1_phase1a_node_resampling.png) | ![Phase 1-B Visual](Docs/figures/phase1_2slides/slide2_why1b_and_phase1b_curved.png) |

![Model 1 and Model 2 Architecture Comparison](Docs/figures/model1_2_slide/model1_and_model2_visual.png)

| `Model 2`: `AsymmetricRoadDecoderHead` (`b28b2d36e4aa`) | `Model 1`: `BridgeClosureNet` Stage-4 Gate |
| :---: | :---: |
| ![Model 2 Architecture](Docs/figures/arch_model2_decoupled_head.png) | ![Model 1 Architecture](Docs/figures/arch_model1_bridge_closure.png) |

---

## 2. Diagnostic Proof: Why Ideas Succeeded or Failed

| City-Regime Conflict (`AOI_3_Paris_24`) | 4-Pixel Shadow Bridge Cut (`AOI_4_Shanghai_485`) |
| :---: | :---: |
| *`Exp 2` `±5.5px` strip bleeds into parallel alleys (`0.798 → 0.496`); `Exp 3` polar radar recovers `0.814`.* | *Missing 1 shadowed canal bridge splits a neighborhood (`APLS 0.939 → 0.697`).* |
| ![Paris_24 Diagnostic](Docs/figures/viz_paris24_corridor_vs_radar.png) | ![Shanghai_485 Diagnostic](Docs/figures/viz_shanghai485_bridge_cut.png) |

| Focal Calibration (`AOI_2_Vegas_1308`) | Zero-Shot Rural Transfer (`SpaceNet → DeepGlobe 1 m/px`) |
| :---: | :---: |
| *Tuning `(0.55 / 0.28)` unlocks Focal connectivity (`0.699 → 0.964`) on Vegas grids.* | *`Exp 4` (`+10.5%`) & `Model 2` (`+8.7%`) preserve rural connectivity; heavy shadowing (`Exp 6`) drops contrast.* |
| ![Vegas_1308 Diagnostic](Docs/figures/viz_vegas1308_exp6_calibration.png) | ![DeepGlobe Comparison](Docs/figures/viz_deepglobe_zeroshot_comparison.png) |

---

## 3. Complete Benchmark Results & Quantitative Charts

### 3.1 Held-Out SpaceNet Test (`382` Tiles) & DeepGlobe Zero-Shot (`1,226` Images)

All controlled runs fine-tuned strictly on **SpaceNet 3** (`2,040` train tiles, `5` epochs = `6,615` steps, `seed=42`, `precision=16`) starting from official `SAM-Road` `spacenet_vitb_256_e10.ckpt` (we have neither the `Global-Scale` pretraining dataset/weights nor an official `SAM-Road++` checkpoint).

| Model / Run | Run ID / Source | SpaceNet Test F1 | SpaceNet Test P | SpaceNet Test R | SpaceNet Test APLS | DeepGlobe IoU (`1 m/px`) | DeepGlobe clDice |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *SAM-Road (Published CVPRW 2024)* | *Paper* | *`0.8052`* | *`0.9303`* | *`0.7097`* | *`0.7164`* | — | — |
| *SAM-Road++ (Published 30ep SpaceNet)* | *Paper (no public weights)* | *`0.8157`* | *`0.9368`* | *`0.7223`* | *`0.7344`* | — | — |
| *SAM-Road++ (+ Global-Scale Pretrain)* | *Paper (external dataset)* | *`0.8207`* | *`0.9397`* | *`0.7284`* | *`0.7435`* | — | — |
| Official `SAM-Road` ViT-B 256 (`e10`) | `spacenet_official_baseline` | `0.8011` | `0.9288` | `0.7042` | `0.7085` | — | — |
| **Controlled Baseline (`SAMRoadplus`)** | **`0f2622ec656b`** (5 ep, `RESAMPLE=none`) | `0.8048` | `0.9267` | **`0.7112`** | `0.7140` | `0.1630` | `0.3181` |
| Phase 1 Curved (`full_best_1`) | `7ab6d33a10fb` (5 ep, pre-fix) | `0.8030` | **`0.9331`** | `0.7048` | `0.7093` | **`0.1869`** | **`0.3519`** |
| **Exp 4 (`PairScale` + `ViTMid blk 5`)** | **`93aafa0ec98e`** (5 ep, single seed) | `0.8036` | `0.9265` | `0.7096` | `0.7146` | `0.1801` | `0.3471` |
| Exp 6 (`Shadow + RoadGap + Focal`) | `3f4db2e4e5ce` (5 ep) | — | — | — | — | `0.1623` | `0.3124` |
| **Model 2 (`AsymmetricRoadDecoderHead`)** | **`b28b2d36e4aa`** (5 ep, `DETACH_ROAD_BASE`) | **`0.8056`** | `0.9313` | `0.7097` | **`0.7204`** | `0.1771` | `0.3357` |
| Model 1 on M2 (`BridgeClosureNet`) | `model1_b28b2d36e4aa` (`tau=1.01`, `+0` edges) | `0.8055` | `0.9313` | `0.7097` | `0.7209` | — | — |

### 3.2 Per-City Held-Out Test APLS (`382` Tiles)

| Held-Out Test City | Official `e10` | Controlled Baseline (`0f2622ec`) | Exp 4 (`93aafa0e`) | **Model 2 (`b28b2d36e4aa`)** | Model 2 Δ vs. Base |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`AOI_2_Vegas` (`142` tiles)** | `0.8484` | **`0.8611`** | `0.8602` | `0.8527` | `-0.0084` |
| **`AOI_3_Paris` (`42` tiles)** | `0.6232` | `0.6111` | `0.6372` (`F1: 0.7280`) | **`0.6417`** | **`+0.0306`** |
| **`AOI_4_Shanghai` (`154` tiles)** | `0.6051` | `0.6039` | `0.6005` | **`0.6226`** | **`+0.0187`** |
| **`AOI_5_Khartoum` (`44` tiles)** | `0.6660` | **`0.6839`** | `0.6837` | `0.6823` | `-0.0016` |
| **Overall Test APLS (`382` tiles)** | `0.7085` | `0.7140` | `0.7146` | **`0.7204`** | **`+0.0064`** |

*(Curvature Test F1 `Straight / Moderate / Sharp`: Controlled Baseline `0.8189 / 0.8288 / 0.8374` → **`Model 2` `0.8255 / 0.8381 / 0.8493`**.)*

---

### 3.3 SpaceNet Validation Leaderboard (`127` Tiles) & Diagnostic Charts

| Experiment | Run ID / Steps | Val TOPO F1 | Val P | Val R | Val APLS | Key Diagnostic Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline (`SAMRoadplus`)** | `0f2622ec` / `6,615` | `0.8803` | `0.9573` | `0.8148` | **`0.8936`** | Strongest uncalibrated Val APLS; `12.6%` edges miss dots |
| **Exp 1 (`PairScaleFusion s=4`)** | `b5f7e7fc` / `6,615` | `0.8839` | `0.9587` | `0.8200` | `0.8871` | Vegas F1 `0.9165`, fusion gate shrinks (`0.50 → 0.17`) |
| **Exp 2 (`+ MultiWidthCorridor`)** | `05c11a79` / `6,615` | `0.8825` | `0.9576` | `0.8184` | `0.8795` | Shanghai `0.8644`, Paris drops `-0.0413` from alley bleed |
| **Exp 3 (`+ EndpointLocalContext`)** | `0ddc3c14` / `6,615` | `0.8786` | `0.9594` | `0.8103` | `0.8843` | Paris soars `+0.0479` (`0.8063`), hindered by Exp 2 strip |
| **Exp 4 (`FineSpatial + ViTMid[5]`)** | `93aafa0e` / `6,615` | **`0.8848`** | `0.9572` | **`0.8225`** | `0.8885` | Best Val F1 & Test Paris `+3.75%`; decoder still frozen |
| **Exp 5 (`HighResStem + ViT[5,8] + clDice`)** | `876a8a5e` / **`2,646` (ep 1)** | `0.8768` | `0.9579` | `0.8084` | `0.8814` | Best Road R (`0.876`), Sharp F1 (`0.9022`); KP Dice hurts KP P (`0.408`) |
| **Exp 6 (`Shadow + Gap + Focal`)** | `3f4db2e4` / `6,615` | `0.8751` | **`0.9644`** | `0.8008` | `0.8739` | Record Precision (`0.9644`), heavy `50–80%` darkening hurts Recall |
| *Exp 6 Calibrated (`0.55 / 0.28`)* | `3f4db2e4_cal` *(non-comp.)* | `0.8798` | `0.9472` | `0.8213` | `0.8853` | Recovers Vegas `0.9339` APLS (`68` bridges), no baseline sweep |
| **Model 2 (`AsymmetricRoadDecoderHead`)** | `b28b2d36` / `6,615` | `0.8789` | `0.9617` | `0.8092` | `0.8863` | Best Val Curv (`0.8937/0.9023/0.9051`); best Test (`0.8056/0.7204`) |
| **Model 1 (`BridgeClosureNet` @ `tau=1.01`)** | `model1_b28b2d36` | `0.8789` | `0.9616` | `0.8093` | `0.8872` | `@tau=0.85`: F1 `0.8791` yet APLS `0.8836` (`95.2%` non-bridges) |

> **Diagnostic Trend Charts (`Baseline → Exp 5`):** Notice these four plots visualize the validation diagnostics for Baseline through Exp 5 (`ep=1`); see the tables above for subsequent Exp 6, Model 2, and Model 1 numbers.

| Overall Validation Metrics (`Base → Exp 5`) | Per-City Val Breakdown (`Base → Exp 5`) |
| :---: | :---: |
| ![Phase 2 Overall](Docs/figures/chart_phase2_overall.png) | ![Phase 2 Per-AOI](Docs/figures/chart_per_aoi.png) |

| Curvature F1 & KP Precision Trap (`Base → Exp 5`) | Missing Nodes & Broken Bridges (`Base → Exp 5`) |
| :---: | :---: |
| ![Masks and Curvature](Docs/figures/chart_masks_curv.png) | ![Structural Bottlenecks](Docs/figures/chart_bottlenecks.png) |

---

## 4. Repository Structure

```text
Pixel to Path (Deep_Learning/Project)/
├── README.md                              # Project showcase & reproduction entry point
├── sam_road/                              # Core SAM-Road & SAMRoadplus training/inference framework
│   ├── model.py, model_roadplus.py        # ViT-B backbone, MapDecoder, TopoNetPlus & Model 2 integration
│   ├── dataset.py                         # Memory-safe patch loader, shadow occlusion, graph target sampling
│   ├── train.py, inferencer.py, test.py   # PyTorch Lightning training + sliding-window SpaceNet graph inference
│   ├── graph_extraction.py, graph_utils.py# Priority NMS & vectorized graph utilities
│   ├── experiments/configs/               # YAML configs (screen_*, full_best_*, screen_ms_*, model2_decoupled_head)
│   └── spacenet_metrics/                  # Official SpaceNet TOPO & Go APLS evaluators
├── extensions/                            # All custom research modules cleanly isolated from upstream core
│   ├── multiscale_toponet.py              # PairScaleFusion, FineSpatial, MultiWidthCorridor, EndpointRadar,
│   │                                      # ViTMid, HighResStemSkip, AsymmetricRoadDecoderHead, Soft-clDice/Dice
│   ├── bridge_closure.py                  # Model 1 Stage-4 BridgeClosureNet (30-dim ResMLP & val sweep gate)
│   ├── on_policy_nodes.py                 # Phase 1 on-policy NMS & Dijkstra snapping (`screen_a3_nms_gt`)
│   ├── node_diagnostics.py                # Train-vs-val candidate node discrepancy diagnostics
│   ├── error_stratification.py            # Curvature-bin (straight/moderate/sharp) & GT-degree error audits
│   └── tests/                             # Deterministic unit & CUDA smoke tests (`test_multiscale.py`, `test_contributions.py`)
├── scripts/                               # Dataset downloaders, HPC Slurm pipelines, evaluation & figure generators
├── Docs/                                  # Complete lab notebooks, study guides, viva prep, slides & figures
│   ├── 07_COMPLETE_PIXEL_TO_PATH_STUDY_AND_VIVA_GUIDE.md
│   └── figures/                           # Architecture diagrams, diagnostic charts & multi-city comparison boards
└── checkpoints/ & data/                   # Model checkpoints (`sam_ckpts -> checkpoints`) & SpaceNet/DeepGlobe data
```

---

## 5. Setup, Verification & Evaluation

### 5.1 Datasets & Checkpoints

```bash
# SpaceNet 3 Roads (~1 m/px, 4 AOIs)
bash scripts/download_spacenet3_roads.sh
bash scripts/extract_spacenet3_roads.sh

# DeepGlobe Road Extraction (zero-shot transfer @ 0.5x = 1 m/px)
python3 scripts/download_deepglobe.py
```

Place pretrained `SAM ViT-B` (`sam_vit_b_01ec64.pth`) and official SpaceNet anchor (`spacenet_vitb_256_e10.ckpt`) inside `checkpoints/` (`sam_ckpts/`).

### 5.2 Run Unit & Parity Tests

```bash
python3 -m unittest -v extensions/tests/test_*.py
```

### 5.3 Evaluate Checkpoints (SpaceNet Test / Val & DeepGlobe Zero-Shot)

```bash
# SpaceNet Validation (127 tiles) or Held-Out Test (382 tiles)
python3 scripts/evaluate_spacenet.py \
  --config sam_road/experiments/configs/model2_decoupled_head.yaml \
  --checkpoint sam_road/save/experiments/model2_decoupled_head/b28b2d36e4aa/latest-epoch=4-step=6615.ckpt \
  --run_id b28b2d36e4aa \
  --split test

# DeepGlobe Zero-Shot Transfer (1,226 images)
python3 scripts/evaluate_deepglobe.py \
  --config sam_road/experiments/configs/model2_decoupled_head.yaml \
  --checkpoint sam_road/save/experiments/model2_decoupled_head/b28b2d36e4aa/latest-epoch=4-step=6615.ckpt \
  --run_id b28b2d36e4aa \
  --output_dir sam_road/save/deepglobe_b28b2d36e4aa
```

---

## 6. Complete Documentation Library

| Guide | Purpose |
| :--- | :--- |
| **[`Docs/07_COMPLETE_PIXEL_TO_PATH_STUDY_AND_VIVA_GUIDE.md`](Docs/07_COMPLETE_PIXEL_TO_PATH_STUDY_AND_VIVA_GUIDE.md)** | **Full deep-study handbook** explaining every experiment cleanly with math, charts & 16 viva Q&As |
| [`Docs/01_VIDEO_DEMO_SCRIPT_AND_GUIDE.md`](Docs/01_VIDEO_DEMO_SCRIPT_AND_GUIDE.md) | Video storyboard, slide cues & master scoreboards |
| [`Docs/02_EXPERIMENTS_MATH_AND_DEEP_DIVE.md`](Docs/02_EXPERIMENTS_MATH_AND_DEEP_DIVE.md) | Mathematical formulations & failure mechanisms |
| [`Docs/03_SAMROAD_PLUS_FOR_BEGINNERS.md`](Docs/03_SAMROAD_PLUS_FOR_BEGINNERS.md) | First-principles plain-English analogies |
| [`Docs/04_VIVA_AND_DEFENSE_GUIDE.md`](Docs/04_VIVA_AND_DEFENSE_GUIDE.md) | Quick-reference defense narrative |
| [`Docs/05_FULL_PROJECT_CONTEXT_AND_LOG.md`](Docs/05_FULL_PROJECT_CONTEXT_AND_LOG.md) | Chronological engineering & HPC experiment log |
| [`Docs/06_VOICEOVER_SCRIPT_3M50S.md`](Docs/06_VOICEOVER_SCRIPT_3M50S.md) | Exact `3:50` video narration script |
| [`Docs/WEEKLY_EXPERIMENTS_REPORT.md`](Docs/WEEKLY_EXPERIMENTS_REPORT.md) | Logged run IDs, per-AOI splits & stratification tables |

# Multi-Scale & Topology-Aware Extensions of SAM-Road++ (`SpaceNet 3` & `DeepGlobe`)

Controlled diagnostic study and architectural extensions for topological road graph extraction ($I_{\text{RGB}} \in \mathbb{R}^{H \times W \times 3} \rightarrow G=(V,E)$) built on top of our embedded **SAM-Road / `SAMRoadplus`** codebase ([`sam_road/`](sam_road/)), with all custom multi-scale modules, losses, diagnostics, and tests isolated in [`extensions/`](extensions/).

> **Key Finding (Honest Scope):** On aggregate **SpaceNet 3 Held-Out Test (`382` tiles)**, our best validation model (`Exp 4`) achieves statistical parity with our controlled 5-epoch `SAMRoadplus` baseline (**`80.36` TOPO F1 / `71.46` APLS** vs. **`80.48` / `71.40`**) and **does not match published SAM-Road++ SOTA (`81.57` / `73.44`)**. Measurable gains appear in targeted regimes—**DeepGlobe zero-shot transfer (`IoU: 0.1630 → 0.1801`, `+10.5%` rel.)**, **held-out Test Paris (`+0.0375` F1)**, and **Validation Paris (`Exp 3`: `+0.0479` F1)**—while our error audit explains the structural bottlenecks behind aggregate SpaceNet parity.



## Repository Structure

```text
Project/
├── sam_road/                         # Embedded SAM-Road / SAM-Road++ core framework
│   ├── model.py, model_roadplus.py   # Core ViT-B + MapDecoder + TopoNetPlus models
│   ├── dataset.py                    # Patch slicing, RAM-optimized indexing & RGB shadow aug
│   ├── train.py, inferencer.py       # Training harness (--save_last_only) & graph inference
│   ├── graph_extraction.py           # Priority NMS & A* / vector graph assembly
│   ├── spacenet_metrics/             # Official SpaceNet TOPO & Go APLS evaluators
│   ├── experiments/configs/          # Benchmark & ablation YAMLs (Phase 1, 2, Exp 6)
│   └── results.csv                   # Complete logged experiment provenance
│
├── extensions/                       # All original custom modules, diagnostics & tests
│   ├── README.md                     # Detailed guide to our custom additions
│   ├── multiscale_toponet.py         # PairScaleFusion, MultiWidthCorridor, EndpointLocalContext,
│   │                                 # ViTMidFeatureAdapter, HighResStemSkip, Soft-clDice, Mask-Gap
│   ├── node_diagnostics.py           # Validation candidate-node discrepancy diagnostics
│   ├── on_policy_nodes.py            # Phase 1 on-policy NMS + Dijkstra target snapping
│   ├── error_stratification.py       # Curvature bins & GT node-degree error breakdown
│   └── tests/                        # CPU + CUDA FP16 parity & gradient unit tests (8/8 pass)
│
├── scripts/                          # Dataset setup, evaluation runners & Plaksha HPC SLURM jobs
│   ├── evaluate_spacenet.py          # Isolated --split validation / --split test evaluator
│   ├── evaluate_deepglobe.py         # Zero-shot DeepGlobe transfer evaluator (1,226 images)
│   ├── stratify_spacenet_errors.py   # Automated curvature/degree error audit
│   └── hpc_exp{3,4,5,6}.sh           # Isolated /scratch SLURM training scripts
│
├── Docs/                             # Complete documentation, figures, slides & video script
│   ├── 01_VIDEO_DEMO_SCRIPT_AND_GUIDE.md
│   ├── 02_EXPERIMENTS_MATH_AND_DEEP_DIVE.md
│   ├── 03_SAMROAD_PLUS_FOR_BEGINNERS.md
│   ├── 04_VIVA_AND_DEFENSE_GUIDE.md
│   ├── 05_FULL_PROJECT_CONTEXT_AND_LOG.md
│   ├── WEEKLY_EXPERIMENTS_REPORT.md
│   ├── EXPERIMENTS_SIMPLE_GUIDE.md
│   ├── WEEKLY_EXPERIMENTS_PRESENTATION.pptx
│   ├── figures/                      # Architecture diagrams, result plots & real SpaceNet overlays
│   │   └── diagrams/                 # 8 transparent editable SVGs + editable PPTX vector pack
│   └── archive/                      # Early baseline drafts & milestone reports
│
├── checkpoints/                      # Pretrained anchors (gitignored) & tuning logs
├── data/                             # Canonical SpaceNet 3 manifest & dataset documentation
└── legacy_raster_experiments/        # Early exploratory raster segmentation code (archived)
```

---

## Verified Benchmark Results Summary

### 1. SpaceNet 3 Validation (`127` Tiles, Graph-Level Evaluation, `seed=42`)

All runs below warm-start from `spacenet_vitb_256_e10.ckpt` and evaluate with default thresholds (`TOPO=0.705`, `ROAD=0.341`, `ITSC=0.195`) unless marked post-hoc calibrated. Note: Phase 2 runs are **single-seed (`seed=42`)**; Exp 4 adds `ViTMidAdapter (blk 5)` on top of `Exp 1` (`PairScaleFusion`) rather than isolating `ViTMid` alone.

| Model | Run ID | Epochs / Steps | TOPO F1 | TOPO P | TOPO R | APLS | Road R | Curvature Mask F1 (Str / Mod / Shp) | Key Observation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Controlled Baseline (`SAMRoadplus`)** | `0f2622ec656b` | 5 ep / 6,615 | `0.8803` | `0.9573` | `0.8148` | **`0.8936`** | `0.8648` | `0.8879 / 0.8948 / 0.8977` | Strongest Validation APLS |
| **Exp 1 (`PairScaleFusion`, `s=4`)** | `b5f7e7fc7acd` | 5 ep / 6,615 | `0.8839` | `0.9587` | `0.8200` | `0.8871` | `0.8666` | `0.8882 / 0.8943 / 0.8975` | Vegas F1 `0.9165`; `scale_gate` decayed `0.50→0.17` |
| **Exp 2 (`+MultiWidthCorridor`)** | `05c11a79e59a` | 5 ep / 6,615 | `0.8825` | `0.9576` | `0.8184` | `0.8795` | `0.8670` | `0.8884 / 0.8943 / 0.8977` | Shanghai `0.8644`, but `±5.5px` hurt Paris (`-0.0413`) |
| **Exp 3 (`+EndpointLocalContext`)** | `0ddc3c144c86` | 5 ep / 6,615 | `0.8786` | `0.9594` | `0.8103` | `0.8843` | `0.8675` | `0.8884 / 0.8949 / 0.8981` | **Paris Val F1 surged `+0.0479` (`0.7584 → 0.8063`)** |
| **Exp 4 (`Exp 1 + FineSpatial + ViTMid blk 5`)** | `93aafa0ec98e` | 5 ep / 6,615 | **`0.8848`** | `0.9572` | **`0.8225`** | `0.8885` | `0.8645` | `0.8868 / 0.8928 / 0.8964` | `+0.0009` F1 / `+0.0014` APLS over `Exp 1` (single seed) |
| **Exp 5 (`HighResStem + clDice + KP Dice`)** | `876a8a5e9f8d` | **1 ep / 2,646\*** | `0.8768` | `0.9579` | `0.8084` | `0.8814` | **`0.8761`** | **`0.8915 / 0.8995 / 0.9022`** | Evaluated at `epoch=1` (`val_loss` ckpt lock); KP Dice hurt Prec (`0.408`) |
| **Exp 6 (`KP_DICE=0 + RGB Shadow + Focal`)** | `3f4db2e4e5ce` | 5 ep / 6,615 | `0.8751` | **`0.9644`** | `0.8008` | `0.8739` | `0.8657` | `0.8855 / 0.8928 / 0.8983` | Highest precision (`96.44%`), low recall under `0.705` |
| **Exp 6 Calibrated** *(post-hoc, non-comparable)* | `3f4db2e4e5ce_cal` | Post-proc `0.55/0.28` | `0.8798` | `0.9472` | `0.8213` | `0.8853` | `0.8951` | — | Still below Baseline F1/APLS; Precision `-1.01%` (`94.72%`, `440` comps\*\*) |

*\*Exp 5 ran all 5 epochs on HPC (`24 min/ep`), but `save_top_k=1` on `val_loss` kept `epoch=1-step=2646.ckpt` (`0.161`).*  
*\*\*Lower connected components (`440` vs. `465` baseline) at lower Precision (`0.9472`) can reflect false-positive edge merges as well as recovered bridges, and no calibrated Baseline run at `0.55/0.28` was evaluated.*

### 2. Held-Out SpaceNet Test (`382` Tiles) & DeepGlobe Zero-Shot (`1,226` Images)

| Model / Reference | TOPO F1 | Precision | Recall | APLS | DeepGlobe IoU | DeepGlobe clDice |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *SAM-Road (Published CVPRW 2024)* | *`80.52%`* | *`93.03%`* | *`70.97%`* | *`71.64%`* | — | — |
| *SAM-Road++ (Published, Resampling + ExtLine)* | *`81.57%`* | *`93.68%`* | *`72.23%`* | *`73.44%`* | — | — |
| *SAM-Road++ (Published, + Global-Scale Pretrain)* | *`82.07%`* | *`93.97%`* | *`72.84%`* | *`74.35%`* | — | — |
| **Local Official `SAM-Road` (`spacenet_vitb_256_e10.ckpt`)** | `80.11%` | `92.88%` | `70.42%` | `70.85%` | — | — |
| **Controlled Baseline (`0f2622ec656b`, 5 ep `SAMRoadplus`)** | **`80.48%`** | `92.67%` | **`71.12%`** | `71.40%` | `0.1630` | `0.3181` |
| **Exp 4 Candidate (`93aafa0ec98e`, 5 ep)** | `80.36%` | `92.65%` | `70.96%` | **`71.46%`** | **`0.1801`** | **`0.3471`** |
| **Exp 6 (`3f4db2e4e5ce`, 5 ep)** | — | — | — | — | `0.1623` | `0.3124` |

- **Why Our Controlled Baseline (`80.48 / 71.40`) Tracks Published `SAM-Road` Rather Than `81.57 / 73.44` (`Ours`) or `82.07 / 74.35` (`Ours*`):** This repository contains **neither the Global-Scale dataset nor a Global-Scale pretrained checkpoint** (`Ours*`: `82.07 / 74.35`), **nor an official published SAM-Road++ checkpoint** (`Ours`: `81.57 / 73.44`). All training runs here train strictly on **SpaceNet 3** alone starting from official **SAM-Road** `spacenet_vitb_256_e10.ckpt` (`80.11 / 70.85`). Our controlled `SAMRoadplus` baseline (`0f2622ec656b`) uses `vectorized_extendline` (`extend_length=8`) fine-tuned for `5` epochs (`lr=2e-4`, `batch=8×8`) with **`RESAMPLE_MODE=none`** (node-guided resampling disabled), which tracks published `SAM-Road` (`80.52 / 71.64`) cleanly rather than full 30-epoch + resampling SAM-Road++ (`81.57 / 73.44`) or Global-Scale-pretrained `Ours*` (`82.07 / 74.35`).
- **Aggregate Parity vs. Regime Gains:** On SpaceNet Test (`382` tiles), Exp 4 changed overall TOPO F1 by `-0.0012` and APLS by `+0.0006` (statistical parity with our baseline). However, it lifted **Test Paris (`42` tiles: `69.05% → 72.80%` F1, `61.11% → 63.72%` APLS)** and **DeepGlobe Zero-Shot (`1,226` images: `+0.0171` IoU / `+10.5%` rel., `+0.0290` clDice / `+9.1%` rel.)**.
- **Why Validation (`0.8803`) Exceeds Test (`0.8048`) by ~7.5%:** Two verified causes: (1) Even on the untouched `e10.ckpt` and controlled baseline, mask quality drops sharply from Val to Test across every city (`Road IoU: 0.6705 → 0.5472`, e.g., Shanghai `0.6687 → 0.5033`, Paris `0.5908 → 0.4744`), lowering extracted Recall (`0.8148 → 0.7112`) under fixed validation-tuned cutoffs (`0.195/0.341/0.705`); (2) Test holds a larger share of harder dense Shanghai (`40.3%` vs. `33.9%` Val) and Paris (`11.0%` vs. `9.4%` Val) tiles and fewer Vegas grids (`37.2%` vs. `42.5%`).

---

## Dataset Download & Local Setup (Excluded from Git via `.gitignore`)

No datasets or model weights are pushed to GitHub (`sam_road/spacenet/`, `sam_road/cityscale/`, `data/*`, `deepglobe*/`, `SpaceNet3_Roads/`, `checkpoints/*.ckpt`, and `checkpoints/*.pth` are ignored in [`.gitignore`](.gitignore)). Follow these steps after cloning:

### 1. SpaceNet 3 Roads (`2,040` Train / `127` Val / `382` Test at `1.0 m/px`)
```bash
# Download all 12 official SpaceNet 3 archives from AWS S3 (~70 GB raw)
bash scripts/download_spacenet3_roads.sh

# Verify archive byte sizes & extract into data/datasets/SpaceNet3_Roads/
bash scripts/extract_spacenet3_roads.sh

# Build canonical manifest (data/spacenet_full_manifest.json)
python3 scripts/create_manifest.py
```
Once `RGB_1.0_meter/` (`*__rgb.png`, `*__gt_graph.p`) and `data_split.json` are placed under `sam_road/spacenet/` (matching the official SAM-Road benchmark structure), rasterize the binary road & keypoint ground-truth masks (`sam_road/spacenet/processed/`):
```bash
cd sam_road/spacenet
python3 generate_labels.py
```
*(Alternatively, if you already have the preprocessed `sam_road/spacenet/` benchmark bundle (`~557 MB`), place it directly at `sam_road/spacenet/` and link `ln -s sam_road/spacenet spacenet`.)*

### 2. DeepGlobe Roads (Zero-Shot Cross-Domain Transfer, `1,226` Eval Images)
```bash
# Multi-threaded download & extraction into data/deepglobe_roads/
python3 scripts/download_deepglobe.py --dest data --extract
```

### 3. Pretrained Weights (`checkpoints/` — Gitignored)
Place the SAM ViT-B backbone (`sam_vit_b_01ec64.pth`) and official SAM-Road SpaceNet anchor (`spacenet_vitb_256_e10.ckpt`) inside `checkpoints/` (see [`checkpoints/README.md`](checkpoints/README.md)) and ensure the symlink exists:
```bash
ln -s ../checkpoints sam_road/sam_ckpts
```

---

## Quick Verification & Usage

```bash
# 1. Run all unit & CUDA FP16 tests (from repo root)
python3 -m unittest -v extensions/tests/test_contributions.py extensions/tests/test_multiscale.py

# 2. Evaluate on 127 SpaceNet validation tiles
python3 scripts/evaluate_spacenet.py \
    --config sam_road/experiments/93aafa0ec98e.yaml \
    --checkpoint sam_road/save/experiments/screen_ms_vit_mid/93aafa0ec98e/epoch=4-step=6615.ckpt \
    --split validation

# 3. Evaluate zero-shot on DeepGlobe (1,226 images, 0.5x downsampled to 1.0 m/px)
python3 scripts/evaluate_deepglobe.py \
    --config sam_road/experiments/93aafa0ec98e.yaml \
    --checkpoint sam_road/save/experiments/screen_ms_vit_mid/93aafa0ec98e/epoch=4-step=6615.ckpt \
    --run_id 93aafa0ec98e \
    --output_dir sam_road/save/deepglobe_93aafa0ec98e
```

For full walkthroughs, derivations, demo scripts, and defense strategies, start in [`Docs/`](Docs/):
- [`01_VIDEO_DEMO_SCRIPT_AND_GUIDE.md`](Docs/01_VIDEO_DEMO_SCRIPT_AND_GUIDE.md)
- [`02_EXPERIMENTS_MATH_AND_DEEP_DIVE.md`](Docs/02_EXPERIMENTS_MATH_AND_DEEP_DIVE.md)
- [`03_SAMROAD_PLUS_FOR_BEGINNERS.md`](Docs/03_SAMROAD_PLUS_FOR_BEGINNERS.md)
- [`04_VIVA_AND_DEFENSE_GUIDE.md`](Docs/04_VIVA_AND_DEFENSE_GUIDE.md)
- [`05_FULL_PROJECT_CONTEXT_AND_LOG.md`](Docs/05_FULL_PROJECT_CONTEXT_AND_LOG.md)

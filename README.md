# Road Network Graph Extraction Beyond SAM-Road++ (`SpaceNet 3` & `DeepGlobe`)

End-to-end topological road graph extraction ($I_{\text{RGB}} \in \mathbb{R}^{H \times W \times 3} \rightarrow G=(V,E)$) built on top of the embedded **SAM-Road / SAM-Road++** engine ([`sam_road/`](sam_road/)), with all custom multi-scale architectures, topology losses, diagnostics, and tests modularized in [`extensions/`](extensions/).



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
│   └── archive/                      # Early baseline drafts & milestone reports
│
├── checkpoints/                      # Pretrained anchors (gitignored) & tuning logs
├── data/                             # Canonical SpaceNet 3 manifest & dataset documentation
└── legacy_raster_experiments/        # Early exploratory raster segmentation code (archived)
```

---

## Verified Benchmark Results Summary

### 1. SpaceNet 3 Validation (`127` Tiles, Graph-Level Evaluation)

| Model | Run ID | TOPO F1 | TOPO P | TOPO R | APLS | Key Discovery |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline (SAM-Road++)** | `0f2622ec656b` | `0.8803` | `0.9573` | `0.8148` | **`0.8936`** | Strongest default-cutoff APLS (`465` comps) |
| **Exp 1 (`PairScaleFusion`)** | `b5f7e7fc7acd` | `0.8839` | `0.9587` | `0.8200` | `0.8871` | Vegas F1 `0.9165`; `scale_gate` decayed `0.50→0.17` |
| **Exp 2 (`+MultiWidthCorridor`)** | `05c11a79e59a` | `0.8825` | `0.9576` | `0.8184` | `0.8795` | Shanghai `0.8644`, but `±5.5px` hurt Paris (`-0.041`) |
| **Exp 3 (`+EndpointLocalContext`)** | `0ddc3c144c86` | `0.8786` | `0.9594` | `0.8103` | `0.8843` | **Paris F1 surged `+0.0479` (`0.7584 → 0.8063`)** |
| **Exp 4 (`PairScale` + `ViTMid blk 5`)** | `93aafa0ec98e` | **`0.8848`** | `0.9572` | **`0.8225`** | `0.8885` | **Best Val TOPO F1 (`+0.0045`) & Recall (`+0.0077`)** |
| **Exp 5 (`HighResStem + clDice`, ep=1)** | `876a8a5e9f8d` | `0.8768` | `0.9579` | `0.8084` | `0.8814` | Best curvature F1 (`0.892/0.900/0.902`), Paris APLS `0.9196` |
| **Exp 6 (`Shadow + RoadGap + Focal`)** | `3f4db2e4e5ce` | `0.8751` | **`0.9644`** | `0.8008` | `0.8739` | Highest precision (`96.44%`) under default threshold |
| **Exp 6 Calibrated (`T=0.55, R=0.28`)** | `3f4db2e4e5ce_cal` | `0.8798` | `0.9472` | `0.8213` | `0.8853` | **`440` comps (fewest splits)**, **Vegas APLS `0.9339`** |

### 2. Held-Out SpaceNet Test (`382` Tiles) & DeepGlobe Zero-Shot (`1,226` Images)

| Model | Test TOPO F1 (P / R) | Test APLS | Test Paris F1 / APLS | DeepGlobe IoU | DeepGlobe clDice |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Controlled Baseline (`0f2622ec656b`)** | **`0.8048`** (`0.927 / 0.711`) | `0.7140` | `0.6905 / 0.6111` | `0.1630` | `0.3181` |
| **Exp 4 Winner (`93aafa0ec98e`)** | `0.8036` (`0.927 / 0.710`) | **`0.7146`** | **`0.7280 / 0.6372`** | **`0.1801`** | **`0.3471`** |
| **Exp 6 (`3f4db2e4e5ce`)** | — | — | — | `0.1623` | `0.3124` |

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

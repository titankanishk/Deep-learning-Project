# Multi-Scale TopoNet Research Plan & Architectural Deep Dive

**Goal:** Improve SpaceNet 3 road graph extraction (specifically TOPO Recall, TOPO F1, and APLS) over the SAM-Road and SAM-Road++ baselines on a single 6 GB RTX 4050 GPU while keeping the data split, checkpoint warm-start, graph extraction, and metric pipeline strictly controlled.

---

## 1. Empirical Audit: Reconciling Metrics & Finding the Real Bottleneck

### 1.1 Reconciling Stored Artifacts & Logs
Before targeting a new architecture, we reconciled the stored artifacts in `sam_road/save/` and `sam_road/results.csv`:

| Source | Run / Provenance | TOPO P | TOPO R | TOPO F1 | APLS | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `save/spacenet_official_baseline/` | Official `spacenet_vitb_256_e10.ckpt` | 0.9288 | 0.7042 | 0.8011 | 0.7085 | 371 non-zero TOPO / 356 non-NaN APLS |
| `save/spacenet_roadplus_eval/` | Earlier local RoadPlus eval | 0.9320 | 0.7078 | 0.8046 | 0.7072 | `BENCHMARKING_PAPER.md` L79 wrote `0.71078`, actual `topo.json` is `0.70784` |
| `save/spacenet_test_0f2622ec656b/` | Logged 5-epoch RoadPlus baseline (`results.csv`) | 0.9267 | **0.7112** | **0.8048** | **0.7140** | Strongest local anchor (371 TOPO / 356 APLS) |
| `save/spacenet_test_7ab6d33a10fb/` | Logged 5-epoch Curved Evidence (`results.csv`) | **0.9331** | 0.7048 | 0.8030 | 0.7093 | 370 TOPO / 357 APLS |

Two repository bugs explained the earlier anomalies:
1. **Curved Evidence warm-start reset (`model_roadplus.py`):** Expanding `map_decoder.7` from 2 channels to 4 channels broke tensor-shape matching in `_load_pretrained_checkpoint`, silently wiping pretrained keypoint and road weights (`keypoint_iou` dropped from `0.2026` to `0.000–0.021`). Fixed via slice-loading for `map_decoder.7.*`.
2. **Screening promotion artifact (`promote_screen_configs.py`):** Did not filter `--fast_dev_run` rows (`135c74da8312`, `topo_f1=0.98542`), artificially promoting `screen_a0b1` (true 3-seed mean `0.98078`) over `screen_a0b0` (`0.98172`). Fixed.
3. **Saturated Lightning validation metric (`val_topo_f1`):** `validation_step` measures pair-classification F1 on GT-sampled nodes (`~0.9817` across runs), which does not reflect full-tile graph extraction (`TOPO F1` / `APLS`). Added `--split validation` to `inferencer.py`, `scripts/evaluate_spacenet.py`, and `scripts/stratify_spacenet_errors.py` to score the 127 validation tiles directly with untouched TOPO/APLS.

### 1.2 Where the Baseline Actually Fails (Per-AOI & Degree Breakdown)
Analyzing `save/spacenet_test_0f2622ec656b/` across the 4 SpaceNet AOIs reveals a sharp precision–recall asymmetry:

| AOI | Tiles | Mask P / R / IoU | TOPO P | TOPO R | TOPO F1 | APLS | Key Signal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `AOI_2_Vegas` | 142 | 0.693 / **0.818** / 0.600 | 0.9525 | **0.8270** | 0.8853 | **0.8611** | Wide grid roads; `len_ratio = 0.988` |
| `AOI_3_Paris` | 42 | 0.657 / **0.631** / 0.475 | 0.9576 | **0.6345** | 0.7632 | **0.6111** | Narrow streets; `len_ratio = 0.820`; `deg3+` = 162 vs 243 GT |
| `AOI_4_Shanghai` | 154 | 0.645 / **0.696** / 0.503 | 0.9039 | **0.6358** | 0.7465 | **0.6039** | `len_ratio = 0.943` yet low TOPO R / APLS; 163 isolated `deg0` nodes |
| `AOI_5_Khartoum` | 44 | 0.668 / **0.727** / 0.534 | 0.8942 | **0.6603** | 0.7596 | **0.6839** | `len_ratio = 0.959` yet low TOPO R |

And on `junction_type_by_gt_degree` (`0f2622ec656b`):
- `junction` (`deg >= 3`): Recall = **84.09%**
- `continuation` (`deg == 2`): Recall = **55.25%** (`fn = 5,289 / 13,216`)
- `endpoint` (`deg == 1`): Recall = **52.03%** (`fn = 2,924 / 6,531`)

**Takeaway:** Precision is already ~90–96%. The headroom (~20 points of recall and APLS lost between Vegas and Paris/Shanghai/Khartoum) lies in **dense urban narrow streets, close parallel/crossing roads, occluded segments, and continuation/endpoint connectivity**.

---

## 2. Structural Diagnosis of `SAMRoadplus`

Inspecting `sam_road/model_roadplus.py` and `sam_road/sam/segment_anything/modeling/image_encoder.py` pinpoints four concrete mechanisms causing these errors:

1. **Single-Scale Stride-16 Endpoint Features (`16 m/px`):** `BilinearSamplerPlus` samples `image_embeddings` of shape `[B, 256, 16, 16]` for `256×256` patches. One pixel in that map spans **16 m × 16 m**—wider than an entire Paris or Shanghai alley. Bilinear interpolation smears features across parallel streets and tight crossings.
2. **Non-Overlapping `map_decoder` (`ConvTranspose2d` `k=2, s=2`):** The decoder already builds intermediate representations at strides 8 (`128-d`), 4 (`64-d`), and 2 (`32-d`) that are trained to localize 1 m/px road and keypoint masks, yet TopoNet discards them completely. Moreover, `k=2, s=2` has zero cross-token spatial mixing inside the decoder.
3. **Discrete, Anisotropic, Single-Channel Corridor (`vectorized_extendline`):**
   - Rounds coordinates to `.long()` integers (aliasing and zero sub-pixel smoothness).
   - Uses an axis-biased `[(x, y), (x, y+1), (x+1, y)]` stencil rather than perpendicular road normals.
   - Samples only `mask_road` (failing whenever tree shadows or overpasses suppress `mask_road` even slightly) and ignores `keypoint_mask` (missing intermediate intersections).
   - Concatenates unbounded ReLU node features, `[0, 1]` mask values, and raw `[-64, 64]` pixel offsets directly into a flat linear `pair_proj`.
4. **Source-Only Graph Context:** `TopoNetPlus` runs self-attention over `<=16` outgoing candidates from source `u`, without any 2D local neighborhood representation around `u` and `v` (such as whether road energy at `v` aligns with `u→v` or crosses perpendicularly).

---

## 3. Idea Analysis, Comparison & Design Choices

### Comparison Matrix (Old, Proposed, and New Ideas)

| Idea | Target Bottleneck | Mechanism | Novelty / Ablation Clarity | VRAM Overhead (Batch 8) | Priority |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Node Resampling (Old A)** | Train/test node offset | Softmax jitter + FP injection / NMS snap | Low; did not beat baseline (`0.9808` vs `0.9817`, A3 `0.5949`) | Low / Slow CPU | Deprioritize |
| **Curved Evidence (Old B)** | Winding corridors | Tangent field + cubic Hermite sampling | Medium; confounded by `map_decoder.7` bug; SpaceNet F1 `-0.0018` | Low | Hold / Decouple |
| **Idea 1: Multi-Scale Pair Evidence** | Stride-16 blurring of narrow/parallel roads | Tap decoder stride-4 (`64-d`) + pair-conditioned gated residual fusion (`PairScaleFusion`) | **High**: tests learned scale-conditioned connectivity inside TopoNet only | **+99.2 MB** (`2877.4 MB`) | **#1 (First prototype)** |
| **Idea 2: Multi-Width Bilinear Corridor** | Discrete/anisotropic corridor & shadow drops | Rotation-invariant bilinear strips at perpendicular widths `{0, ±2.5, ±5.5}` px on road+keypoint + 1D conv continuity | **High**: separates scale/width tolerance from curvature | **+217.5 MB** (`3094.9 MB`) | **#2** |
| **Idea 3: Pairwise Endpoint Local Context** | Endpoint/continuation matching & target asymmetry | Edge-oriented polar stencil (`r ∈ {4, 10}` px) around `u` & `v` capturing incoming angle & cross-streets | **High**: explicit directional endpoint geometry | **+72.1 MB** (`3167.0 MB`) | **#3** |
| **Idea 4: Selective Intermediate ViT Block** | Semantic abstraction erasing fine edges in late ViT blocks | Tap ViT block 5 (`768-d`) → zero-init adapter (`ViTMidFeatureAdapter`) into TopoNet | Medium-High; more invasive (encoder side) | **+144.8 MB** (`2923.0 MB`) | **#4 (Conditional)** |
| **New Idea N1: Zero-Init Residual + Normalized Pair Geometry** | Destructive warm-start shock & `offset_x` magnitude imbalance | Zero-init residual projections (`RESIDUAL_ZERO_INIT`) + `[dx/R, dy/R, d/R, cos θ, sin θ]` | Essential engineering/scientific enabler | ~0 MB | **Included in #1** |
| **New Idea N2: Validation Graph Gate (`--split validation`)** | Saturated `val_topo_f1` (~0.9817) | Run exact TOPO + APLS on 127 validation tiles during selection | Clean experimental rigor (locks 382 test tiles) | 0 MB | **Included** |
| **New Idea N3: Fine-Scale 3×3 Spatial Adapter (`FINE_SPATIAL_MIX`)** | Zero spatial mixing across `16×16` cells in `k=2, s=2` `map_decoder` | Optional zero-init `3×3` conv on tapped stride-4 TopoNet features | Clean bridge between #1 and #4 without modifying ViT | Negligible | **Optional toggle** |

---

## 4. Implemented Components & Exact Experiment Sequence

### Files Added / Modified
- [`sam_road/multiscale_toponet.py`](file:///home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/sam_road/multiscale_toponet.py): `decode_map_multiscale`, `PairScaleFusion`, `MultiWidthBilinearCorridor`, `EndpointLocalContext`, `ViTMidFeatureAdapter`, `FineFeatureSpatialAdapter`.
- [`sam_road/model_roadplus.py`](file:///home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/sam_road/model_roadplus.py): Config-gated integration in `TopoNetPlus` and `SAMRoadplus`, plus warm-start preservation for `map_decoder.7` and `val_scale_gate_mean` logging.
- [`sam_road/train.py`](file:///home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/sam_road/train.py): CLI flags `--multiscale_pair`, `--multiscale_fine_stride`, `--fine_spatial_mix`, `--multiscale_corridor`, `--endpoint_context`, `--vit_mid_block`.
- [`sam_road/inferencer.py`](file:///home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/sam_road/inferencer.py), [`scripts/evaluate_spacenet.py`](file:///home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/scripts/evaluate_spacenet.py), [`scripts/stratify_spacenet_errors.py`](file:///home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/scripts/stratify_spacenet_errors.py): Added `--split {test,validation}`.
- [`scripts/promote_screen_configs.py`](file:///home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/scripts/promote_screen_configs.py): Excludes `--fast_dev_run` rows.
- Configs:
  - [`screen_ms_pair.yaml`](file:///home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/sam_road/experiments/configs/screen_ms_pair.yaml) (Idea 1)
  - [`screen_ms_pair_corridor.yaml`](file:///home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/sam_road/experiments/configs/screen_ms_pair_corridor.yaml) (Idea 1 + Idea 2)
  - [`screen_ms_pair_corridor_ctx.yaml`](file:///home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/sam_road/experiments/configs/screen_ms_pair_corridor_ctx.yaml) (Idea 1 + Idea 2 + Idea 3)
  - [`screen_ms_vit_mid.yaml`](file:///home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/sam_road/experiments/configs/screen_ms_vit_mid.yaml) (Idea 1 + Idea 4)
- Runner: [`scripts/run_multiscale_ablations.sh`](file:///home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/scripts/run_multiscale_ablations.sh)
- Unit & CUDA smoke tests: [`sam_road/tests/test_multiscale.py`](file:///home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/sam_road/tests/test_multiscale.py)

### Controlled Evaluation Sequence
1. **Baseline Validation Anchor:** Evaluate `0f2622ec656b` on `--split validation` (127 tiles) so every ablation compares against the exact same validation TOPO F1 and APLS baseline.
2. **Prototype 1 (`screen_ms_pair.yaml`):** Train 2h `--short` (or 5 epochs `full`), evaluate on `--split validation`. Inspect validation TOPO F1, TOPO Recall, APLS, `endpoint`/`continuation` recall, and `val_scale_gate_mean`.
3. **Prototype 2 (`screen_ms_pair_corridor.yaml`):** Stack multi-width bilinear corridor (still `CURVED_EVIDENCE: false`) and compare on `--split validation`.
4. **Prototype 3 (`screen_ms_pair_corridor_ctx.yaml`):** Stack edge-oriented endpoint local context and evaluate on `--split validation`.
5. **Conditional Step 4 (`screen_ms_vit_mid.yaml`):** Only run if TopoNet-only scale fusion shows gains and appears feature-limited at stride 16.
6. **Multi-Seed & Held-Out Test:** Run 3 seeds (`42, 43, 44`, 5 epochs full) on the winning validation configuration, then run `--split test` (382 tiles) **once** at the end for final reporting.

### Commands to Run
```bash
# Run unit + CUDA smoke tests
cd sam_road && python3 -m unittest tests/test_contributions.py tests/test_multiscale.py -v

# Run baseline validation anchor + sequential short screening (2h each) + val TOPO/APLS
bash scripts/run_multiscale_ablations.sh short 42

# Or full 5-epoch run for a selected config (e.g., screen_ms_pair.yaml):
cd sam_road && WANDB_MODE=offline python3 train.py --config experiments/configs/screen_ms_pair.yaml --seed 42 --precision=16
```

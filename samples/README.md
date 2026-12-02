# Sample Evaluations Gallery: SpaceNet (All 4 Cities) & DeepGlobe

This folder contains curated sample tiles, ground-truth masks/graphs, and evaluated predictions across **all 12 completed model configurations** (`Official E10`, `SAM-Road++ 5ep Ref`, `Controlled Baseline`, `Phase 1 Curved`, `Exp 1` – `Exp 6`, `Exp 6 Calibrated`, and `Model 2 Decoupled Head`).

## Folder Structure
- `spacenet/` — 13 tiles across all 4 SpaceNet cities (`AOI_2_Vegas`, `AOI_3_Paris`, `AOI_4_Shanghai`, **`AOI_5_Khartoum`**), covering both `validation` and held-out `test` splits.
- `spacenet/AOI_5_Khartoum/khartoum_summary_panel.png` — Side-by-side Khartoum diagnostic sheet (also in `Docs/figures/viz_khartoum_arid_diagnostics.png`).
- `deepglobe/` — 8 diverse DeepGlobe evaluation tiles (`1024x1024` downsampled `0.5x` to `512x512` at `1 m/px`) with full predicted masks, TP/FP/FN error maps (`pred_error_overlay_*.png`), and **extracted TopoNet road graphs** (`pred_graph_*.png`).
- `deepglobe/deepglobe_summary_panel.png` — DeepGlobe zero-shot cross-experiment showcase (also in `Docs/figures/viz_deepglobe_zeroshot_comparison.png`).
- `summary_metrics_table.csv` — Exact per-tile metrics (`APLS` where pre-evaluated + `IoU`, `clDice`, `nodes`, `edges`) for every experiment.

## Selected Tiles
### SpaceNet (All 4 Cities)
- **AOI_2_Vegas**: `AOI_2_Vegas_1308` (validation), `AOI_2_Vegas_360` (test), `AOI_2_Vegas_133` (test)
- **AOI_3_Paris**: `AOI_3_Paris_24` (validation), `AOI_3_Paris_322` (validation), `AOI_3_Paris_406` (test)
- **AOI_4_Shanghai**: `AOI_4_Shanghai_485` (validation), `AOI_4_Shanghai_645` (validation), `AOI_4_Shanghai_879` (test)
- **AOI_5_Khartoum**: `AOI_5_Khartoum_386` (validation), `AOI_5_Khartoum_313` (validation), `AOI_5_Khartoum_49` (validation), `AOI_5_Khartoum_400` (test)

### DeepGlobe Zero-Shot
- **Eval tiles (`512x512`)**: `229907_sat`, `332524_sat`, `974250_sat`, `237186_sat`, `329892_sat`, `140314_sat`, `373548_sat`, `749627_sat`

To regenerate all sample images from checkpoints/saved predictions:
```bash
python3 scripts/generate_sample_evaluations.py
```

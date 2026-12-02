# Custom Architecture Extensions, Losses, Diagnostics & Tests

All original modules built on top of the embedded `sam_road/` (SAM-Road / SAM-Road++) framework live here so upstream engine code and our contributions remain cleanly separated:

| File / Folder | Purpose | Experiments Used In |
| :--- | :--- | :--- |
| [`multiscale_toponet.py`](multiscale_toponet.py) | `PairScaleFusion`, `FineFeatureSpatialAdapter`, `MultiWidthBilinearCorridor`, `EndpointLocalContext`, `ViTMidFeatureAdapter`, `HighResStemSkip`, `decode_map_multiscale*`, `soft_dice_loss`, `soft_cldice_loss`, `apply_mask_gap_occlusion` | Phase 2 (`Exp 1 – Exp 5`) & `Exp 6` |
| [`node_diagnostics.py`](node_diagnostics.py) | Measures predicted vs. GT candidate node set discrepancy (`node_match_f1`, `node_chamfer`) during training validation | Phase 1 & Phase 2 (`NODE_DIAG_EVERY_N_EPOCHS`) |
| [`on_policy_nodes.py`](on_policy_nodes.py) | On-policy inference NMS node extraction & Dijkstra edge relabeling (`build_on_policy_targets`) | Phase 1 (`screen_a3_nms_gt`) |
| [`error_stratification.py`](error_stratification.py) | Breaks down SpaceNet centerline errors by curvature (`straight`, `moderate`, `sharp`) and node accuracy by GT degree (`endpoint`, `continuation`, `junction`) | Full SpaceNet Validation & Test Audits |
| [`tests/`](tests/) | CPU + CUDA FP16 unit/parity/gradient tests covering Phase 1 & Phase 2 / Exp 6 modules | Verified via `python3 -m unittest -v extensions/tests/test_*.py` |

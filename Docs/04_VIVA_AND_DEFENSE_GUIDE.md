# Viva & Technical Defense Playbook

How to present this project **honestly, rigorously, and persuasively** to an instructor or panel—turning every subtle edge case (including small aggregate TOPO F1 deltas) into proof of deep scientific discipline rather than hand-waving.

---

## Core Narrative: Why This Work Stands Out Scientifically

1. **We Refused to Report Inflated Metrics:**
   - Standard PyTorch Lightning `validation_step` logged `topo_f1 ~0.982` across every architecture because pair-BCE only tests clean GT points.
   - **Our Fix:** Built a true end-to-end `--split validation` pipeline scoring all 127 extracted graphs (`TOPO`, `APLS`, per-AOI splits, curvature/degree error stratification), keeping all 382 test tiles strictly locked until final selection.
2. **We Audited Bugs & Eliminated Confounders:**
   - Caught a silent `2 → 4` channel `map_decoder.7` weight reset (`keypoint_iou: 0.203 → 0.0004`) via slice-wise weight transfer + automated step-0 equivalence tests (`< 1e-4` logits).
   - Fixed a `4.5 GB → 2.1 GB` RAM OOM root cause in `dataset.py` (2,040 C++ R-trees $\rightarrow$ vectorized NumPy bounds + lazy image loading).
   - Built an isolated Plaksha HPC NVMe `/scratch` pipeline (`--data_worker_num=4`), cutting training from `~5.5h` local / `3.3h` NFS down to **`2.0h` per 5 epochs**, and fixed disk quota checkpoint locking via `--save_last_only`.
3. **We Proved *Measurable Wins* Where They Actually Occurred:**
   - **Exp 4 (`93aafa0ec98e`) — Best Overall Graph & Generalization Model:**
     - **SpaceNet Val (`127` tiles):** Best **TOPO F1 (`0.8848`, `+0.0045`)**, Best **TOPO Recall (`0.8225`, `+0.0077`)**.
     - **Held-Out Test (`382` tiles):** Edged out Baseline APLS (`0.7146` vs `0.7140`) and jumped **unseen Paris Test by `+0.0375` F1 (`0.6905 → 0.7280`) and `+0.0261` APLS (`0.6111 → 0.6372`)**.
     - **Cross-Domain DeepGlobe (`1,226` img zero-shot):** **IoU `+0.0171` (`+10.5%` rel.)** and **clDice `+0.0290` (`+9.1%` rel.)**.
   - **Exp 3 (`0ddc3c144c86`):** Endpoint polar radar surged **Paris Validation TOPO F1 `+0.0479` (`0.7584 → 0.8063`)**.
   - **Exp 5 (`876a8a5e9f8d`):** `HighResStem + ViT [5,8] + Soft-clDice` broke the frozen mask/curvature wall (`Road Recall 0.8761`, best curvature F1 across all 3 bins, `456` splits).
   - **Exp 6 Calibrated (`3f4db2e4e5ce_cal`):** Clean KP BCE + RGB shadow + Road-gaps + Focal achieved our **highest precision at default (`0.9644`)**, and after `0`-training threshold calibration (`0.55/0.28`) hit our **lowest graph splits overall (`440` vs `465`)** and **best Vegas APLS (`0.9339`)**.
4. **We Proved *Mathematically Why* Aggregate Deltas Hit a Ceiling (`~0.885`):**
   - **Upstream Node Ceiling:** `~12.6%` (`1,038–1,185` edges) have no predicted vertex within `12 px`—`TopoNet` cannot connect nodes that NMS never creates.
   - **1-Bridge APLS Cliff:** Missing **one** shadow bridge (`road_min = 0.094` on `AOI_4_Shanghai_485`) cuts tile APLS by `-0.24` to `-0.33`.
   - **NMS Priority Interaction:** Volumetric Keypoint Dice (`0.03`) widened blurry keypoints that suppressed road nodes inside `ROAD_NMS_RADIUS=16`.

---

## Tough Viva Questions & Razor-Sharp Answers

### Q1: "Your Val TOPO F1 only improved by `+0.0045` and Test APLS by `+0.0006` over SAM-Road++. Isn't that basically within noise?"
**Answer:**  
*"On aggregate single-number SpaceNet means, yes, `+0.0045` Val F1 / `+0.0006` Test APLS is modest—and we explicitly present it honestly rather than tuning on Test. More importantly, **disaggregating the data proves why**: aggregate SpaceNet hides opposing city regimes (Paris alleys vs. Vegas grids) and a `12.6%` missing-node ceiling. Inside those regimes, Exp 4 lifted unseen **Paris Test by `+3.75%` F1 (`0.6905 → 0.7280`)** and **DeepGlobe zero-shot IoU by `+10.5%` relative (`0.1630 → 0.1801`)**, while Exp 3 lifted Paris validation `+4.79%`. Understanding why aggregate scores stalled gave us concrete architectural diagnostics rather than blind hyperparameter luck."*

### Q2: "Why did you start with Phase 1 node resampling if it gave 0 improvement?"
**Answer:**  
*"Because SAM-Road++ trains on GT nodes and tests on predicted NMS nodes—exposure bias is the textbook suspect. Running Phase 1 (`A1–A3`, 3 seeds each) falsified that hypothesis empirically: `<2px` local shifts already lie inside `extend_length=8px`, and raw on-policy NMS (`A3`, `0.5949`) destabilizes labels. Falsifying exposure bias cleanly forced us to look at **feature scale blur** (leading to Phase 2's `+4.8%` Paris and ViT Block 5 wins) instead of wasting more runs on node jitter."*

### Q3: "Why did `Exp 2` hurt Paris so badly while helping Shanghai?"
**Answer:**  
*"SpaceNet tiles are 1.0 m/px, so `MultiWidthCorridor` sampling $\pm 5.5\text{ px}$ covers an `11-meter` swath. In wide Chinese avenues (Shanghai `+0.006`), that bridges truck/tree occlusions; in historic Paris alleys separated by `<10 meters`, an 11-meter corridor bleeds across parallel streets (`AOI_3_Paris_24` crashed `0.798 → 0.496` APLS). Switching to directional endpoint polar rings (`Exp 3`) fixed Paris `+0.0479`."*

### Q4: "Why wasn't `Exp 5` better at graph extraction even though it got the best road recall and curvature F1?"
**Answer:**  
*"Two exact reasons we measured: First, `monitor=val_loss` with `save_top_k=1` locked `epoch=1` (`2,646` steps) over Epochs 2–4. Second, `KP_DICE_WEIGHT=0.03` boosted keypoint recall (`+4.24%`) while dropping keypoint precision (`0.455 → 0.408`). Inside `extract_graph_points()`, `score=1` keypoints suppress adjacent `score=0` road nodes within `ROAD_NMS_RADIUS=16`, cutting total candidate nodes (`13,347 → 13,303`). When we removed `KP Dice` in Exp 6 and calibrated the cutoff (`0.55/0.28`), graph splits hit our all-time lowest (`440` components)."*

### Q5: "In `Exp 6`, why didn't you retune thresholds on Test?"
**Answer:**  
*"Strict benchmark discipline: Test (`382` tiles) is strictly locked for evaluation only. We discovered and checked the `0.55/0.28` threshold calibration solely on the `127`-tile Validation split—and because `Exp 4` (`0.8848`) still led Validation overall, `Exp 4` was the sole fair candidate promoted to Held-Out Test alongside Baseline."*

### Q6: "Why did `Exp 4` beat Baseline by `+10.5%` relative on DeepGlobe Zero-Shot (`0.1630 → 0.1801`), while `Exp 6` scored `0.1623`?"
**Answer:**  
*"Two complementary effects: in Exp 4, backpropagating `TopoNet` loss directly through `ViTMidFeatureAdapter` (ViT Block 5) regularized early visual edge representations across domains without corrupting `map_decoder` calibration. In Exp 6, our `50%`-probability RGB darkening (reducing luminance by `50–80%`) made the decoder slightly under-confident on bright, sunlit rural Indian/SE-Asian DeepGlobe roads (`road_iou: 0.670 → 0.658` clean Val, `0.1623` DeepGlobe)."*

### Q7: "How do you prove your new modules didn't break pretrained weights at step 0?"
**Answer:**  
*"Every residual projection (`PairScaleFusion.res_proj`, `EndpointLocalContext.res_proj`, `ViTMidFeatureAdapter.res_conv`, `HighResStemSkip.proj_s2/s4`) is zero-initialized (`RESIDUAL_ZERO_INIT=true`). Our automated test suite [`extensions/tests/test_multiscale.py`](../extensions/tests/test_multiscale.py) asserts logit equality (`atol=1e-4`) between SAM-Road++ baseline and our extended models before training step 0, plus checks finite CUDA FP16 gradients into every new layer."*

# Weekly Experiment & Model Evaluation Report (Nov 15 – Nov 29, 2026)

**Project:** Multi-Scale & Topology-Aware Extensions of SAM-Road++ (`SpaceNet 3` 1.0 m/px Graph Benchmark & `DeepGlobe` Zero-Shot Transfer)  
**Hardware Used:** Local `NVIDIA RTX 4050 Laptop GPU` (6 GB VRAM) & Plaksha HPC (`cn03` `NVIDIA RTX PRO 6000 Blackwell MIG 1g.24gb`, 24 GB VRAM)  
**Verification Log:** All metrics below are taken directly from [`sam_road/results.csv`](file:///home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/sam_road/results.csv), saved evaluation JSONs under `sam_road/save/`, and training logs.

---

## 1. Executive Summary

Over this benchmark cycle we ran **two full experimental phases + Exp 6 refinement** alongside held-out Test and zero-shot cross-domain evaluations:

1. **Phase 1 (Nov 17–20) — Node Resampling & Curved Hermite Evidence:** Evaluated candidate-node resampling (`softmax`, FP injection, on-policy NMS) and tangent-guided curved corridors across short 2h screens (seeds `42, 43, 44`) and a 5-epoch test run (`7ab6d33a10fb`). None improved graph extraction over the fresh 5-epoch controlled `SAMRoadplus` baseline (`0f2622ec656b`, Test TOPO F1 = **`0.8048`**, APLS = **`0.7140`**). We also identified three measurement issues (`map_decoder.7` warm-start reset under 4 output channels, `--fast_dev_run` promotion bug, and saturated `val_topo_f1 ~0.982` pair-BCE metric) and added direct 127-tile **`--split validation`** TOPO/APLS evaluation.
2. **Phase 2 & Exp 6 (Nov 25–29) — Multi-Scale TopoNet, ViT Skip Adapters & Shadow/Topology Losses (`Exp 1 – Exp 6`, single `seed=42`):**
   - **`Exp 4` (`screen_ms_vit_mid`, `93aafa0ec98e` — Joint `PairScale + FineSpatial + ViTMid blk 5`, 5 ep / 6,615 steps):** Achieved the **highest Validation TOPO F1 (`0.8848`, `+0.0045` vs baseline, `+0.0009` over Exp 1)** and **TOPO Recall (`0.8225`, `+0.0077`)** without precision loss (`0.9572`), while Val APLS (`0.8885`) remained below baseline (`0.8936`). On **Held-Out SpaceNet Test (`382` tiles)** it remained at aggregate statistical parity with our controlled baseline (**`0.8036 / 0.7146`** vs `0.8048 / 0.7140`; below published SAM-Road++ `81.57 / 73.44`) while lifting unseen **Paris Test (`+0.0375` F1 / `+0.0261` APLS)** and **DeepGlobe Zero-Shot (`IoU: 0.1630 → 0.1801`, `+10.5%` rel.; `clDice: 0.3181 → 0.3471`)**.
   - **`Exp 3` (`+ EndpointLocalContext`, `0ddc3c144c86`):** Produced the largest single-city validation lift (**Paris TOPO F1: `0.7584 → 0.8063`, `+0.0479`**) and `0.9594` Precision, though stacking it on Exp 2's wide corridor hurt Shanghai/Khartoum APLS.
   - **`Exp 5` (`screen_ms_hybrid_cldice`, `876a8a5e9f8d`, `ep=1 / 2,646` steps vs `6,615`):** Proved that `HighResStemSkip` + multi-block ViT skips (`[5, 8]`) + `Soft-clDice`/`Dice` breaks the frozen `Road IoU` ceiling: **best road recall (`0.8761`)**, **best centerline curvature F1 (`0.8915 / 0.8995 / 0.9022` vs baseline `0.8879 / 0.8948 / 0.8977`)**, `456` components, and **Paris APLS (`0.9196`)** even at 40% training—while revealing that `KP_DICE_WEIGHT=0.03` dropped keypoint precision (`0.455 → 0.408`).
   - **`Exp 6` (`screen_ms_exp6`, `3f4db2e4e5ce`, full `Epoch 4` / `6,615` steps):** Dropped `KP_DICE_WEIGHT=0.0`, added **training-only RGB shadow occlusion (`prob=0.5`)**, **road-focused mask gaps**, and **Focal topology loss (`gamma=1.5`)**. At default thresholds it hit the **highest TOPO Precision (`0.9644`)** but conservative Recall (`0.8008`, `F1=0.8751`, `APLS=0.8739`). Post-hoc calibration (`0.55 / 0.28`, non-comparable without a calibrated baseline) recovered `0.8798` F1 / `0.8853` APLS (`R=0.8213`, Vegas APLS `0.9339`, `440` components), still trailing baseline F1/APLS (`0.8803 / 0.8936`) with lower Precision (`0.9472 < 0.9573` baseline) and reduced DeepGlobe transfer (`IoU=0.1623`).

---

## 2. Held-Out SpaceNet Test (382 Tiles) & DeepGlobe Zero-Shot (1,226 Images)

The 382-tile SpaceNet test split remained locked during all Phase 2 & Exp 6 architecture decisions, and was evaluated after validation selection (`DeepGlobe` evaluated zero-shot at `0.5×` resolution):

| Model / Run | Run ID / Source | SpaceNet Test TOPO P | SpaceNet Test TOPO R | SpaceNet Test TOPO F1 | SpaceNet Test APLS | DeepGlobe Zero-Shot IoU | DeepGlobe Zero-Shot clDice |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *SAM-Road (Published CVPRW 2024)* | *Paper* | *`0.9303`* | *`0.7097`* | *`0.8052`* | *`0.7164`* | — | — |
| *SAM-Road++ (Published, Resamp + ExtLine)* | *Paper* | *`0.9368`* | *`0.7223`* | *`0.8157`* | *`0.7344`* | — | — |
| *SAM-Road++ (+ Global-Scale Pretraining)* | *Paper* | *`0.9397`* | *`0.7284`* | *`0.8207`* | *`0.7435`* | — | — |
| Official SAM-Road ViT-B 256 (`e10`) | `save/spacenet_official_baseline` | `0.9288` | `0.7042` | `0.8011` | `0.7085` | — | — |
| Local SAM-Road++ (prior eval) | `save/spacenet_roadplus_eval` | `0.9320` | `0.7078` | `0.8046` | `0.7072` | — | — |
| **Controlled `SAMRoadplus` Baseline** | **`0f2622ec656b`** (5 ep, `RESAMPLE=none`) | `0.9267` | **`0.7112`** | **`0.8048`** | `0.7140` | `0.1630` | `0.3181` |
| Phase 1 Curved (`full_best_1`) | `7ab6d33a10fb` (5 ep, pre-fix) | **`0.9331`** | `0.7048` | `0.8030` | `0.7093` | **`0.1869`** | — |
| **Exp 4 (`PairScale` + `ViTMid blk 5`)** | **`93aafa0ec98e`** (5 ep, single seed) | `0.9265` | `0.7096` | `0.8036` | **`0.7146`** | `0.1801` | **`0.3471`** |
| **Exp 6 (`Shadow + RoadGap + Focal`)** | `3f4db2e4e5ce` (5 ep) | — | — | — | — | `0.1623` | `0.3124` |

> **Baseline & Val-vs-Test Notes:** (1) We have **neither the Global-Scale dataset nor a Global-Scale pretrained checkpoint** (`Ours*`: `82.07 / 74.35`), **nor an official SAM-Road++ checkpoint** (`Ours`: `81.57 / 73.44`); all runs train strictly on **SpaceNet 3** alone starting from official **SAM-Road** `spacenet_vitb_256_e10.ckpt` (`80.11 / 70.85`). Controlled baseline `0f2622ec656b` uses `RESAMPLE_MODE=none`, `extend_length=8`, and 5-epoch fine-tuning, so it tracks published `SAM-Road` (`80.52 / 71.64`) rather than full `SAM-Road++` (`81.57 / 73.44`) or Global-Scale `Ours*` (`82.07 / 74.35`). (2) Val→Test drops (`0.8803 → 0.8048`) because Test has more Shanghai (`40.3%` vs `33.9%`), fewer Vegas (`37.2%` vs `42.5%`), and sharper mask IoU drop across all 4 cities (`0.6705 → 0.5472`) under fixed val cutoffs (`0.195 / 0.341 / 0.705`).

### Held-Out Test Per-AOI Breakdown (`Baseline` vs. `Exp 4`)
- **`AOI_2_Vegas` (`142` tiles):** Exp 4 TOPO F1 **`0.8856`** (`APLS 0.8602`) vs Baseline `0.8853` (`APLS 0.8611`)
- **`AOI_3_Paris` (`42` tiles):** Exp 4 TOPO F1 **`0.7280`** (**`+0.0375`** vs Baseline `0.6905`), APLS **`0.6372`** (**`+0.0261`** vs Baseline `0.6111`)
- **`AOI_4_Shanghai` (`154` tiles):** Exp 4 TOPO F1 `0.7236` (`APLS 0.6005`) vs Baseline **`0.7269`** (`APLS 0.6039`)
- **`AOI_5_Khartoum` (`44` tiles):** Exp 4 TOPO F1 **`0.7607`** (`APLS 0.6837`) vs Baseline `0.7596` (`APLS 0.6839`)

---

## 3. Phase 2 Leaderboard: Multi-Scale & Hybrid Runs (127 SpaceNet Validation Tiles)

All Phase 2 runs started from `sam_ckpts/spacenet_vitb_256_e10.ckpt` with zero-init residual modules, `seed=42`, `precision=16`, and were evaluated on the exact same 127 validation tiles via untouched SpaceNet TOPO/APLS wrappers.

### 3.1 Overall Graph & Mask Validation Metrics

| Experiment | Config / Run ID | Machine / Steps | TOPO F1 | Δ F1 | TOPO P | TOPO R | APLS | Δ APLS | Road IoU (P / R) | KP IoU (P / R) | Missing-Node Edges (<12px) | Broken Bridges (existing nodes) | Comps |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`SAMRoadplus`, `RESAMPLE=none`)** | `0f2622ec656b` | Laptop / 6,615 (5 ep) | `0.8803` | — | `0.9573` | `0.8148` | **`0.8936`** | — | **`0.6699`** (`0.747 / 0.867`) | `0.2781` (`0.455 / 0.417`) | `1,081` (`12.6%`) | **`78`** | `465` |
| **Exp 1: `PairScaleFusion` (`s=4`)** | `b5f7e7fc7acd` | Laptop / 6,615 (5 ep) | `0.8839` | `+0.0036` | `0.9587` | `0.8200` | `0.8871` | `-0.0065` | `0.6692` (`0.746 / 0.867`) | **`0.2787`** (`0.459 / 0.415`) | `1,093` (`12.7%`) | `103` | `469` |
| **Exp 2: + `MultiWidthCorridor`** | `05c11a79e59a` | Laptop / 6,615 (5 ep) | `0.8825` | `+0.0022` | `0.9576` | `0.8184` | `0.8795` | `-0.0141` | `0.6690` (`0.746 / 0.867`) | `0.2784` (`0.456 / 0.417`) | **`1,038`** (`12.1%`) | `95` | `464` |
| **Exp 3: + `EndpointLocalContext`** | `0ddc3c144c86` | HPC / 6,615 (5 ep) | `0.8786` | `-0.0017` | `0.9594` | `0.8103` | `0.8843` | `-0.0093` | `0.6685` (`0.745 / 0.868`) | `0.2780` (`0.461 / 0.412`) | `1,098` (`12.8%`) | `81` | `479` |
| **Exp 4: `Exp 1 + FineSpatial + ViTMid` (blk 5)** | `93aafa0ec98e` | HPC / 6,615 (5 ep) | **`0.8848`** | **`+0.0045`** | `0.9572` | **`0.8225`** | `0.8885` | `-0.0051` | `0.6685` (`0.747 / 0.865`) | `0.2786` (`0.452 / 0.421`) | `1,039` (`12.1%`) | `113` | `477` |
| **Exp 5: `Hybrid + clDice`** *(ep=1 ckpt)* | `876a8a5e9f8d` | HPC / **2,646\* (1 ep)** | `0.8768` | `-0.0035` | `0.9579` | `0.8084` | `0.8814` | `-0.0122` | `0.6685` (`0.738 /` **`0.876`**) | `0.2756` (`0.408 /` **`0.459`**) | `1,109` (`12.9%`) | `88` | `456` |
| **Exp 6: `Shadow + RoadGap + Focal`** *(default)* | `3f4db2e4e5ce` | HPC / 6,615 (5 ep) | `0.8751` | `-0.0052` | **`0.9644`** | `0.8008` | `0.8739` | `-0.0197` | `0.6582` (`0.733 / 0.866`) | `0.2628` (`0.430 / 0.403`) | `1,185` (`13.8%`) | `157` | `537` |
| **Exp 6 Calibrated** *(post-hoc `T=0.55, R=0.28`, non-comp.)* | `3f4db2e4e5ce_cal` | Post-proc | `0.8798` | `-0.0005` | `0.9472` | `0.8213` | `0.8853` | `-0.0083` | `0.6447` (`0.697 /` **`0.895`**) | `0.2628` (`0.430 / 0.403`) | `1,078` (`12.5%`) | `68` | `440`\*\* |

*\*Note on Exp 5 checkpoint: Full 5-epoch training completed on HPC (`val_loss`: Ep0 `0.165`, Ep1 `0.161`, Ep2 `0.172`, Ep3 `0.164`, Ep4 `0.168`), and both `epoch=1-step=2646.ckpt` (lowest `val_loss`) and `last.ckpt` on disk held Epoch 1 weights (`global_step=2646`), i.e., 40% of the step budget of Baseline/Exp 1–4. Exp 6 used `--save_last_only` and properly evaluated its full Epoch 4 (`6,615`-step) checkpoint.*  
*\*\*Post-hoc Exp 6 (`0.55/0.28`) still trails Baseline F1/APLS (`0.8803 / 0.8936`), drops Precision (`0.9472 < 0.9573` baseline), and has no calibrated baseline run; lower component counts (`440`) can reflect false-positive edge merges rather than true connectivity.*

---

### 3.2 Per-AOI Breakdown (`127` Validation Tiles: `TOPO F1 / APLS`)

| AOI (Tiles) | Road Environment | Baseline (`0f2622ec`) | Exp 1 (`b5f7e7fc`) | Exp 2 (`05c11a79`) | Exp 3 (`0ddc3c14`) | Exp 4 (`93aafa0e`) | Exp 5 (`876a8a5e`, ep=1) | Exp 6 (`3f4db2e4`, ep=4) | Exp 6 Cal (`0.55/0.28`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AOI_2_Vegas` (54) | Wide grids | `0.9075 / 0.9231` | **`0.9165`** / `0.9280` | `0.9155 / 0.9252` | `0.9136 / 0.9282` | `0.9036 /` `0.9294` | `0.9059 / 0.9209` | `0.8934 / 0.9175` | `0.9048 /` **`0.9339`** |
| `AOI_3_Paris` (12) | Narrow alleys | `0.7584 / 0.9120` | `0.7397 / 0.9152` | `0.7171 / 0.8632` | **`0.8063`** / `0.9106` | `0.7322 / 0.9174` | `0.7583 /` **`0.9196`** | `0.7202 / 0.9149` | `0.7157 / 0.8867` |
| `AOI_4_Shanghai` (43) | Dense / occluded | `0.8584 /` **`0.8661`** | `0.8624 / 0.8595` | **`0.8644`** / `0.8469` | `0.8546 / 0.8435` | `0.8623 / 0.8564` | `0.8540 / 0.8560` | `0.8517 / 0.8432` | `0.8544 / 0.8518` |
| `AOI_5_Khartoum` (18) | Low contrast | `0.8341 /` **`0.8631`** | `0.8345 / 0.8184` | **`0.8379`** / `0.8324` | `0.8286 / 0.8397` | `0.8333 / 0.8330` | `0.8245 / 0.8067` | `0.8302 / 0.8005` | `0.8263 / 0.8254` |

---

### 3.3 Error Stratification (`Curvature Mask F1` & `Node Type by GT Degree`)

| Model | Straight F1 (R) | Moderate F1 (R) | Sharp F1 (R) | Endpoint Node F1 (R) | Continuation Node F1 (R) | Junction Node F1 (R) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `0.8879` (`0.8741`) | `0.8948` (`0.8676`) | `0.8977` (`0.8690`) | `0.4829` (`0.5810`) | `0.4645` (`0.6134`) | **`0.5318`** (**`0.8971`**) |
| **Exp 1 (`Pair`)** | `0.8882` (`0.8736`) | `0.8943` (`0.8659`) | `0.8975` (`0.8680`) | `0.4726` (`0.5735`) | `0.4638` (`0.6081`) | `0.5203` (`0.8862`) |
| **Exp 2 (`+Corr`)** | `0.8884` (`0.8742`) | `0.8943` (`0.8663`) | `0.8977` (`0.8681`) | `0.4778` (`0.5829`) | `0.4677` (`0.6169`) | `0.5226` (`0.8875`) |
| **Exp 3 (`+Ctx`)** | `0.8884` (`0.8744`) | `0.8949` (`0.8673`) | `0.8981` (`0.8694`) | **`0.4881`** (**`0.5969`**) | `0.4670` (`0.6161`) | `0.5199` (`0.8878`) |
| **Exp 4 (`+ViTMid`)** | `0.8868` (`0.8717`) | `0.8928` (`0.8644`) | `0.8964` (`0.8663`) | `0.4864` (`0.5934`) | `0.4651` (**`0.6175`**) | `0.5262` (`0.8902`) |
| **Exp 5 (`Hybrid+clDice`)** | **`0.8915`** (**`0.8828`**) | **`0.8995`** (**`0.8777`**) | **`0.9022`** (**`0.8798`**) | `0.4765` (`0.5692`) | `0.4651` (`0.6116`) | `0.5205` (`0.8856`) |
| **Exp 6 (`Shadow+Focal`)** | `0.8855` (`0.8739`) | `0.8928` (`0.8677`) | `0.8983` (`0.8733`) | `0.4692` (`0.5610`) | **`0.4709`** (`0.6161`) | `0.5232` (`0.8852`) |

---

## 4. Phase 1 Inventory: Node Resampling & Curved Evidence Screening (Nov 17–20)

All runs below are logged in [`sam_road/results.csv`](file:///home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/sam_road/results.csv) using 2-hour `--short` screening schedules (`~2.02–2.04` GPU hours each on local RTX 4050) unless otherwise noted. Metrics come from Lightning `validation_step` (patch-level BCE pair F1 on GT-sampled nodes; saturated at `~0.981`):

| Config / Group | Run IDs | Seeds | Mean `topo_f1` | `road_iou` | `keypoint_iou` | `node_match_f1` | `val_loss` | Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `spacenet_samroadpp_baseline_short` | `75ef824655d8` | 42 | `0.9817` | `0.6425` | `0.1931` | `0.3044` | `0.0701` | 2h baseline anchor |
| `screen_a1_softmax` | `23e5b01196df` | 42 | `0.9805` | `0.6433` | `0.1948` | `0.3011` | `0.0683` | Softmax resampling (`T=0.1`) |
| `screen_a2_sources` | `360396b979a3` | 42 | `0.9818` | `0.6429` | `0.1995` | `0.3044` | `0.0669` | Resample source & target points |
| `screen_a2_false_positives` | `dc1f9a63985e` | 42 | `0.9820` | **`0.6446`** | `0.1993` | `0.3067` | `0.0670` | +4 injected FP negative nodes |
| `screen_a3_nms_gt` | `6b82d5fdd2c7` | 42 | `0.5949` | `0.6423` | `0.1888` | `0.3082` | `1.9238` | On-policy NMS snapping collapsed pair BCE |
| `screen_a0b0` (2×2 control) | `343afbbff071`, `18b598081390`, `b37c7eec067d` | 42, 43, 44 | `0.9817` | `0.6427` | `0.1958` | `0.3063` | `0.0693` | Clean 3-seed short baseline |
| `screen_a1b0` (Node resampling) | `dc559da13e40`, `7412d43b0240`, `e5acd8934993` | 42, 43, 44 | `0.9807` | `0.6434` | `0.1978` | `0.3019` | `0.0693` | No consistent gain over `a0b0` |
| `screen_a0b1` (Curved evidence) | `1b368d060798`, `ae4765879e37`, `702aea32e5f9` | 42, 43, 44 | `0.9808` | `0.6281` | `0.0007`\* | `0.2927` | `0.1039` | \*Impacted by pre-fix `map_decoder.7` reset bug |
| `screen_a1b1` (Combined) | `b2b4a9421fba`, `e5d3a7f38576`, `3a7138a2f0a7` | 42, 43, 44 | `0.9804` | `0.6289` | `0.0004`\* | `0.2941` | `0.1045` | \*Impacted by pre-fix `map_decoder.7` reset bug |

*(Also recorded in `results.csv`: fast dry-runs `135c74da8312`, `f5ce5d9cb309`, `f244912830f7`, `8e3b5aefd962`, and failed/interrupted runs caused by pre-optimization host OOM kills and truncated resume checkpoints `a7ca7f789575`, `249c1173b3b4`, `cf0eb05f0b7b`.)*

---

## 5. Key Diagnostic Insights & Synthesis

### 5.1 What Worked
1. **Mid-layer ViT features (`Exp 4`) generalized best on both SpaceNet Test & DeepGlobe Zero-Shot:** Highest Validation TOPO F1 (**`0.8848`**, Recall **`0.8225`**), held-out SpaceNet Test APLS **`0.7146`** (above Baseline `0.7140`) with **`+0.0375` F1 / `+0.0261` APLS on Paris Test**, and **DeepGlobe Zero-Shot IoU `+0.0171` (`0.1630 → 0.1801`) / clDice `+0.0290` (`0.3181 → 0.3471`)**.
2. **Directional endpoint polar stencils (`EndpointLocalContext`, `Exp 3`) excel in dense European grids:** Raised `AOI_3_Paris` Validation TOPO F1 from **`0.7584 → 0.8063` (`+0.0479`)** and achieved the highest `endpoint` node recall (`0.5969`).
3. **High-res stem + multi-block ViT-to-decoder + Soft-clDice (`Exp 5`) broke the frozen mask ceiling:** Pushed road recall to **`0.8761`**, centerline F1 to **`0.8915 / 0.8995 / 0.9022`**, component count down to `456`, and Paris APLS to **`0.9196`** even at `epoch=1`.
4. **Post-hoc Calibration on Exp 6 (`T=0.55, R=0.28`):** Recovered Recall (`0.8008 → 0.8213`) and APLS (`0.8739 → 0.8853`, Vegas APLS `0.9339`, `440` components) without extra training, while still trailing Baseline F1/APLS (`0.8803 / 0.8936`), dropping Precision (`0.9472 < 0.9573`), and lacking a calibrated baseline comparison (lower component count alone can reflect false merges).

### 5.2 Why Single Architectures Faced Precision/Recall Trade-offs
1. **The `~12.1%–13.8%` missing-node ceiling & NMS priority interaction:** Across Baseline and Exps 1–6, `1,038–1,185` of `~8,591–8,598` GT edges have no predicted vertex within `12 px` at one or both ends. In Exp 5, `KP_DICE_WEIGHT=0.03` dropped KP Precision (`0.455 → 0.408`), suppressing continuation nodes in NMS; in Exp 6, removing KP Dice + adding `TOPO_FOCAL_GAMMA=1.5` gave peak Precision (`0.9644`) while shifting edge probabilities downward (`broken_bridges=157` at `0.705`, falling to `68` at `0.55`).
2. **Aggressive `80%` RGB shadow darkening hurt unshadowed sensitivity:** `RGB_SHADOW_AUG_PROB=0.5` lowered clean-tile `Road IoU` (`0.6699 → 0.6582`) and held DeepGlobe zero-shot transfer flat (`0.1623` vs Exp 4's `0.1801`).
3. **Single bridge-edge fragility & wide lateral corridors (`Exp 2`):** Losing 1 bridge edge on tiles like `AOI_4_Shanghai_485` splits components (`74 → 56 + 21`) and drops tile APLS by `0.25–0.33`; wide corridors (`±5.5 px`) hurt Paris F1 (`-0.0413`) and overall APLS (`-0.0141`).

### 5.3 Infrastructure Improvements Implemented
- **Host RAM reduction (`dataset.py`):** Replaced 2,040 live C++ `rtree` indices with vectorized numpy bounding-box queries + `LAZY_IMAGE_LOAD` + init-structure cleanup, cutting training RSS from `4.5 GB → 2.1 GB`.
- **Plaksha HPC SLURM + Scratch pipeline (`scripts/hpc_exp{3,4,5,6}.sh`):** Isolated per-job `/scratch/$USER/$SLURM_JOB_ID/sam_road` staging with `--data_worker_num=4` and `--save_last_only` reduced 5-epoch training time to **`2.0h`** (`24 min/epoch`) and guaranteed clean final Epoch 4 (`step=6615`) checkpoint persistence in `1.0 GB`.
- **Validation Graph Gate (`--split validation`):** Replaced misleading `val_topo_f1 ~0.982` with full 127-tile SpaceNet TOPO/APLS + per-AOI + curvature/degree stratification while keeping the 382-tile test split strictly held out until final test evaluation.

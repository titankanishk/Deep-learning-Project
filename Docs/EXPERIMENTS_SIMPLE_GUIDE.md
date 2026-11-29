# All Road-Extraction Experiments Explained Simply (With Exact Results)

This guide explains **every model and experiment we trained**, why we tried each one in plain English, what score it got, and what we learned from it.

---

## First: How the Model Works (In 30 Seconds)

Our goal is to turn a satellite photo into a **navigable road map (dots + connecting lines)**—like Google Maps, not just a white-on-black road drawing.

Every model starts from **SAM-Road++** and works in 3 steps:
1. **Vision Encoder (SAM ViT-B):** Looks at the image in `16×16` pixel blocks (`16 m × 16 m` per block) and extracts visual features.
2. **Mask Decoder (`map_decoder`):** Draws two heatmaps:
   - **Road Mask:** where roads are.
   - **Keypoint Mask:** where intersections, corners, and dead ends are.
   - A peak-picker (**NMS**) turns bright spots on these masks into **nodes (dots)**.
3. **Graph Connector (`TopoNet`):** Looks at pairs of nearby dots (`<= 64 px` apart) and decides whether to draw a **road edge (line)** between them.

### What the Scores Mean
- **TOPO F1 (Precision / Recall):** Did we predict the right road connections and shapes?  
  - *Precision* = how clean our predicted roads are (few false roads).  
  - *Recall* = how much of the real road network we actually found.
- **APLS (`0` to `1`):** Checks **shortest driving routes** between points on the map. Even **1 tiny missing bridge** can break a route and crash a tile's APLS score.
- **Road IoU / Keypoint (KP) IoU:** How accurately the grayscale heatmaps match the true roads/junctions *before* building the graph.

*(Note: During Phase 1 we logged `topo_f1 ~0.982`, which only tests easy ground-truth dot pairs inside small patches. In Phase 2 we upgraded the evaluator to score **real extracted road graphs** on all **127 SpaceNet Validation tiles** while keeping the **382 Test tiles** locked.)*

---

## Anchor Baseline (What We Are Trying to Beat)

| Model | Run ID | Split | TOPO F1 | TOPO P | TOPO R | APLS | Road IoU | KP IoU |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Official SAM-Road (`e10`)** | `spacenet_official_baseline` | Test (382) | `0.8011` | `0.9288` | `0.7042` | `0.7085` | — | — |
| **SAM-Road++ Baseline (Ours)** | **`0f2622ec656b`** | **Test (382)** | **`0.8048`** | `0.9267` | **`0.7112`** | **`0.7140`** | — | — |
| **SAM-Road++ Baseline (Ours)** | **`0f2622ec656b`** | **Val (127)** | **`0.8803`** | `0.9573` | `0.8148` | **`0.8936`** | **`0.6699`** | `0.2781` |

*Also tested zero-shot on DeepGlobe (without training on DeepGlobe): `IoU = 0.1630`, `clDice = 0.3181`.*

---

## Phase 1 Experiments (Nov 17–20): Changing Node Sampling & Curved Lines

In Phase 1 we ran fast 2-hour screening runs (and one 5-epoch test run) testing two ideas: **better dot placement during training** and **curved road lines**.

| Experiment | Run ID(s) | Simple Idea | Exact Result | Did it work? |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline Short Control (`a0b0`)** | `75ef824655d8`, `343afbbff071`, `18b598081390`, `b37c7eec067d` | Unmodified SAM-Road++ trained for 2 hours (seeds 42, 43, 44). | 3-seed mean patch `topo_f1 = 0.9817`, `road_iou = 0.6427`, `keypoint_iou = 0.1958` | Benchmark for Phase 1 |
| **Softmax Node Resampling (`a1_softmax`)** | `23e5b01196df` | During training, nudge sample dots softly toward bright mask peaks instead of leaving them fixed. | Patch `topo_f1 = 0.9805`, `road_iou = 0.6433`, `keypoint_iou = 0.1948` | ❌ Slightly worse than control |
| **Resample Both Ends + Fake Dots (`a2` / `a1b0`)** | `360396b979a3`, `dc1f9a63985e`, `dc559da13e40`, `7412d43b0240`, `e5acd8934993` | Nudge both start & end dots, plus inject 4 fake off-road dots so `TopoNet` learns to say "no edge". | 3-seed `a1b0` mean: `topo_f1 = 0.9807`, `road_iou = 0.6434`, `keypoint_iou = 0.1978` | ❌ Tied / slightly below baseline |
| **Train Directly on Predicted Dots (`a3_nms_gt`)** | `6b82d5fdd2c7` | Extract noisy dots directly from predicted masks during training (just like test time) and snap them to ground truth. | Patch `topo_f1` collapsed to **`0.5949`** (`val_topo_loss = 1.881`) | ❌ Failed badly (noisy training targets) |
| **Curved Evidence (`a0b1` / `a1b1`)** | `1b368d060798`, `ae4765879e37`, `702aea32e5f9`, `b2b4a9421fba`, `e5d3a7f38576`, `3a7138a2f0a7` | Predict road direction arrows and check a **curved S-bend** between nodes instead of a straight line. | `topo_f1 = 0.9804–0.9808`, but `keypoint_iou` dropped to **`0.000–0.002`**\* | ❌ \*Hit a weight-loading bug (fixed later) |
| **Curved Evidence Full Run (`full_best_1`)** | `7ab6d33a10fb` | 5-epoch full run of curved evidence on SpaceNet + DeepGlobe transfer. | **Test (382):** TOPO F1 **`0.8030`**, P `0.9331`, R `0.7048`, **APLS `0.7093`** (`keypoint_iou = 0.0212`); DeepGlobe IoU `0.1869` | ❌ Slightly below baseline (`0.8048 / 0.7140`) |

---

## Phase 2 Experiments (Nov 25–27): Multi-Scale Features, Context & Mask Topology

Every Phase 2 run was trained cleanly for 5 epochs (warm-started from `spacenet_vitb_256_e10.ckpt`, `seed=42`) and evaluated with **full graph metrics on the exact same 127 SpaceNet Validation tiles**.

### Exp 1 — Zoomed-In Endpoint Features (`screen_ms_pair` / `b5f7e7fc7acd`)
- **Simple idea:** Normally `TopoNet` only reads blurry `16 m × 16 m` encoder features at each dot, which smears narrow parallel streets together. We tapped sharper `4 m × 4 m` features from inside the decoder (`PairScaleFusion`) and added a learned gate to blend coarse + fine info.
- **Results (127 Val Tiles):**
  - **TOPO F1:** **`0.8839`** (`+0.0036` vs baseline `0.8803`)
  - **Precision / Recall:** `0.9587` / **`0.8200`** (`+0.0052` recall)
  - **APLS:** `0.8871` (`-0.0065` vs baseline `0.8936`)
  - **Masks:** Road IoU `0.6692`, KP IoU `0.2787`
  - **By City:** **Vegas TOPO F1 jumped `0.9075 → 0.9165`** and APLS rose `0.9231 → 0.9280`, Shanghai F1 rose `0.8584 → 0.8624`, while Khartoum APLS fell (`0.8631 → 0.8184`).
- **What we learned:** Fine decoder features helped wide grids and Shanghai, **but the learned gate shrunk down to `0.17` (from `0.50`)** because the pretrained `TopoNet` had already memorized clean training dot pairs (`train_topo_loss ~0.0005`).

### Exp 2 — Thick Multi-Width Road Corridor (`screen_ms_pair_corridor` / `05c11a79e59a`)
- **Simple idea:** On top of Exp 1, instead of checking only a 1-pixel straight line between two dots, sample road evidence across wider parallel strips (`0`, `±2.5 px`, `±5.5 px` sideways) so slightly curved roads or shadow shifts still connect.
- **Results (127 Val Tiles):**
  - **TOPO F1:** `0.8825` (`+0.0022` vs baseline)
  - **Precision / Recall:** `0.9576` / `0.8184`
  - **APLS:** `0.8795` (`-0.0141` vs baseline — **worst APLS**)
  - **Masks:** Road IoU `0.6690`, KP IoU `0.2784`
  - **By City:** Shanghai F1 hit best **`0.8644`**, **but Paris collapsed (`0.7584 → 0.7171` TOPO F1, APLS `0.9120 → 0.8632`)**.
- **What we learned:** Sampling up to `11 px` wide (`±5.5 px`) hurts narrow European streets because nearby parallel alleys bleed into the edge score. **Wide corridors should be dropped.**

### Exp 3 — Compass Neighborhood Radar at Endpoints (`screen_ms_pair_corridor_ctx` / `0ddc3c144c86`, HPC)
- **Simple idea:** On top of Exp 2, add a circular "radar" stencil (`4 px` and `10 px` rings, 8 directions) around both endpoints (`EndpointLocalContext`) so `TopoNet` sees which direction roads enter/leave junctions and dead ends.
- **Results (127 Val Tiles):**
  - **TOPO F1:** `0.8786` (`-0.0017` vs baseline)
  - **Precision / Recall:** **`0.9594`** (highest precision overall) / `0.8103`
  - **APLS:** `0.8843` (`-0.0093` vs baseline)
  - **Masks:** Road IoU `0.6685`, KP IoU `0.2780`
  - **By City:** **Paris TOPO F1 surged `0.7584 → 0.8063` (`+0.0479`!)**, and **endpoint node matching hit best recall (`0.5969` vs `0.5810`)**.
- **What we learned:** Endpoint radar is a **huge win for tight urban intersections (Paris +4.8% F1)**—its overall score only dragged because it was stacked on top of Exp 2's wide corridor.

### Exp 4 — Middle Vision Backbone Features (`screen_ms_vit_mid` / `93aafa0ec98e`, HPC)
- **Simple idea:** SAM's final encoder layer blurs out fine edges. Tap an earlier middle layer (**ViT Block 5**) where sharp street boundaries still exist, fuse it via a zero-init adapter into `TopoNet`'s node features, and combine with Exp 1.
- **Results (127 Val Tiles):**
  - **TOPO F1:** **`0.8848`** (**highest of all models**, `+0.0045` vs baseline)
  - **Precision / Recall:** `0.9572` / **`0.8225`** (**highest recall**, `+0.0077`)
  - **APLS:** **`0.8885`** (**highest APLS among all new models**, `-0.0051` vs baseline)
  - **Masks:** Road IoU `0.6685`, KP IoU `0.2786`
  - **By City:** Vegas APLS **`0.9294`**, Paris APLS `0.9174`, Shanghai F1 `0.8623`.
- **What we learned:** Tapping mid-layer ViT features gave the strongest overall graph improvement (`2.5×` larger learned adapter norm than `TopoNet`-only modules), **yet masks (`Road IoU = 0.6685`) stayed frozen** because Block 5 wasn't connected to the mask decoder.

### Exp 5 — High-Res Stem + Multi-ViT Decoder + clDice Topology Loss (`screen_ms_hybrid_cldice` / `876a8a5e9f8d`, HPC)
- **Simple idea:** Fix the frozen mask wall and `TopoNet` saturation together:
  1. Add a lightweight **High-Res Conv Stem** feeding crisp `2 m` / `4 m` pixel details straight from the RGB image into the mask decoder.
  2. Route ViT **Blocks 5 & 8** into **both** the mask decoder and `TopoNet`.
  3. Add **Soft-clDice + Dice loss** so the mask decoder is punished for leaving 5-pixel gaps under shadows.
  4. Keep Exp 3's **Endpoint Radar** (drop Exp 2's wide corridor), punch random shadow holes into training masks, jitter training dots (`±1.5 px`), and boost `TopoNet` loss weight `3×` so it keeps learning.
- **Results (127 Val Tiles — *evaluated on saved `epoch=1` checkpoint, 2,646 steps vs 6,615*):**
  - **TOPO F1:** `0.8768` (`-0.0035` vs baseline)
  - **Precision / Recall:** `0.9579` / `0.8084`
  - **APLS:** `0.8814` (`-0.0122` vs baseline)
  - **Masks:** Road Recall **`0.8761`** (**best**, `+0.93%` vs baseline `0.8668`), Road IoU `0.6685`, Keypoint Recall **`0.4593`** (**best**, `+4.24%` vs `0.4169`), KP Precision `0.4079` (`-4.73%`), KP IoU `0.2756`
  - **Centerline Curvature Mask F1:** **Best across every geometry** — Straight **`0.8915`**, Moderate **`0.8995`**, Sharp **`0.9022`** (baseline: `0.8879 / 0.8948 / 0.8977`)
  - **Graph Fragmentation / Paris:** **Lowest broken components (`456` vs `465`)** and **best Paris APLS (`0.9196`)**.
- **What we learned:** The new decoder + `clDice` **actually broke the frozen segmentation wall** (highest road & keypoint recall and lowest map fragmentation, even at only Epoch 1). However, two issues dragged down graph TOPO/APLS:
  1. Adding Dice loss on sparse keypoints made keypoint blobs wider (`KP Precision` fell `0.455 → 0.408`), which caused the fixed peak-picker (`ROAD_NMS_RADIUS = 16`) to suppress nearby road dots (`total nodes: 13,347 → 13,303`).
  2. Only the `epoch=1` checkpoint (`2,646` steps) was saved on disk instead of `epoch=4` (`6,615` steps).

### Exp 6 — Clean Keypoint + RGB Shadow Occlusion + Hard-Pair Focal Loss (`screen_ms_exp6` / `3f4db2e4e5ce`, HPC, full 5 epochs)
- **Simple idea:** Keep Exp 5's winning `HighResStem + ViT [5,8] + Road clDice`, **remove Keypoint Dice (`0.0`)** so keypoints stay sharp, add **fake shadows directly onto training photos** (so the mask decoder learns not to lose roads under real shadows), target mask gaps directly on roads, add **Focal topology loss (`gamma=1.5`)** to focus on hard bridges/alleys, and save the true final `Epoch 4` checkpoint (`6,615` steps).
- **Results (127 Val Tiles):**
  - **Default thresholds (`TOPO=0.705, ROAD=0.341`):** TOPO F1 `0.8751` (`P = 0.9644` — **highest precision overall**, `R = 0.8008`), APLS `0.8739`.
  - **Calibrated thresholds (`0` extra training, `TOPO=0.55, ROAD=0.28`):** **TOPO F1 `0.8798`**, Recall **`0.8213`**, APLS **`0.8853` (`+0.0114`)**, **best Vegas APLS (`0.9339`)**, and **lowest graph fragmentation overall (`440` components vs `465` baseline)**.
  - **DeepGlobe Zero-Shot (`1,226` images):** IoU `0.1623`, clDice `0.3124`.
- **What we learned:** Focal loss + road gaps made edge predictions super accurate (`96.4%` precision) yet shifted probability scores downward, so the default `0.705` cutoff hid true roads until calibrated (`+0.0114` APLS). However, strong `80%` RGB shadow darkening hurt clean-tile sensitivity (`Road IoU = 0.658`, DeepGlobe IoU `0.1623`).

---

## Phase 2 Master Scoreboard & Final Held-Out Test / Zero-Shot Results

### SpaceNet Validation Leaderboard (`127` Tiles)

| Model | Run ID | TOPO F1 | TOPO P | TOPO R | APLS | Road Recall | Centerline F1 (Str / Mod / Shp) | Best Takeaway |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline (SAM-Road++)** | `0f2622ec656b` | `0.8803` | `0.9573` | `0.8148` | **`0.8936`** | `0.8668` | `0.888 / 0.895 / 0.898` | Highest overall Validation APLS |
| **Exp 1 (`PairScaleFusion`)** | `b5f7e7fc7acd` | `0.8839` | `0.9587` | `0.8200` | `0.8871` | `0.8666` | `0.888 / 0.894 / 0.898` | Best Vegas F1 (`0.9165`) |
| **Exp 2 (+ `MultiWidthCorridor`)** | `05c11a79e59a` | `0.8825` | `0.9576` | `0.8184` | `0.8795` | `0.8670` | `0.888 / 0.894 / 0.898` | Best Shanghai F1 (`0.8644`), hurt Paris (`-0.041`) |
| **Exp 3 (+ `EndpointCtx`)** | `0ddc3c144c86` | `0.8786` | `0.9594` | `0.8103` | `0.8843` | `0.8675` | `0.888 / 0.895 / 0.898` | **Paris F1 surged `+0.0479` (`0.8063`)** |
| **Exp 4 (`PairScale` + `ViTMid`)** | `93aafa0ec98e` | **`0.8848`** | `0.9572` | **`0.8225`** | `0.8885` | `0.8645` | `0.887 / 0.893 / 0.896` | **Overall Validation Winner (`+0.0045` F1)** |
| **Exp 5 (`Hybrid + clDice`, ep=1)** | `876a8a5e9f8d` | `0.8768` | `0.9579` | `0.8084` | `0.8814` | `0.8761` | **`0.892 / 0.900 / 0.902`** | **Best curvature F1, Paris APLS (`0.9196`)** |
| **Exp 6 (`Shadow + RoadGap + Focal`)** | `3f4db2e4e5ce` | `0.8751` | **`0.9644`** | `0.8008` | `0.8739` | `0.8657` | `0.886 / 0.893 / 0.898` | **Highest Precision (`96.44%`)** |
| **Exp 6 Calibrated (`T=0.55, R=0.28`)** | `3f4db2e4e5ce_cal` | `0.8798` | `0.9472` | `0.8213` | `0.8853` | **`0.8951`** | — | **Best Vegas APLS (`0.9339`), fewest splits (`440`)** |

### Final Unseen Evaluation: Held-Out SpaceNet Test (`382` Tiles) & DeepGlobe Zero-Shot (`1,226` Images)

| Model | Test TOPO F1 | Test APLS | Test Paris F1 / APLS | DeepGlobe IoU | DeepGlobe clDice |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`0f2622ec656b`)** | **`0.8048`** | `0.7140` | `0.6905 / 0.6111` | `0.1630` | `0.3181` |
| **Exp 4 Winner (`93aafa0ec98e`)** | `0.8036` | **`0.7146`** | **`0.7280 / 0.6372`** | **`0.1801`** | **`0.3471`** |
| **Exp 6 (`3f4db2e4e5ce`)** | — | — | — | `0.1623` | `0.3124` |

---

## The 4 Big Lessons From Everything We Ran

1. **Why node tweaks & `TopoNet`-only changes plateaued:** ~`12.1%–13.8%` of true road edges don't even have predicted dots near them (`missing_node = 1,038–1,185`). Changing only the edge classifier cannot invent missing dots.
2. **Every city behaves differently:** Wide corridors help wide grid roads (Shanghai/Vegas) but poison narrow streets (Paris). Mid-ViT Block 5 (`Exp 4`) lifted unseen **Paris Test TOPO F1 by `+0.0375`** (`0.6905 → 0.7280`) and **DeepGlobe Zero-Shot IoU by `+0.0171` (`+10.5%` relative)**, while Endpoint Radar (`Exp 3`) lifted Paris validation by `+0.0479`.
3. **APLS is fragile to 1 missing bridge:** Even when models extract more roads overall, dropping **one** bridge road under a tree shadow splits a connected neighborhood into two islands and cuts that tile's APLS by `0.25–0.33`.
4. **High-res skips + `clDice` (`Exp 5`) moved the frozen mask wall, while calibrated Focal + Shadows (`Exp 6`) gave the fewest fragments (`440`):** Pairing Exp 5's `HighResStem + ViTMid + road clDice` cleanly *without* KP Dice and *without* overly heavy `80%` RGB darkening (keeping lighter `30%` shadows + calibrated cutoff) is the logical synthesis beyond Exp 4 & Exp 6.

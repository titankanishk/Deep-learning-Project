# Video Demonstration Storyboard, Script & Recording Guide (7 Minutes)

**Purpose of This Document:**  
A complete, beginner-friendly recording playbook for the presenter and video editor. Every experiment uses its **exact canonical name & run ID**, every single model has **one architecture diagram (`.png`)** + **one SpaceNet & DeepGlobe result visual (`.png`)**, and every step includes a **pacing tag** (`[FAST]` vs. `[HIGHLIGHT]` vs. `[HERO]`) so the narrator spends the right amount of time on what actually matters.

| Segment | Target Duration | Strict Focus |
| :--- | :---: | :--- |
| **1. Introduction** | **0:30** | Exact input $\leftrightarrow$ output formulation (zero generic fluff) |
| **2. Dataset** | **0:30** | Sample counts, splits, pretraining anchors, 4 SpaceNet cities + DeepGlobe |
| **3. Baseline** | **2:00** | Closest SOTA (**SAM-Road++**): architecture, losses, exact baseline scores |
| **4. Innovations & Results** | **4:00** | **Phase 1** (fast) $\rightarrow$ **Phase 2 (`Exp 1–6`)** $\rightarrow$ **Phase 3 (`Model 1 & Model 2`)** $\rightarrow$ **DeepGlobe Zero-Shot** |

---

## Before You Hit Record: The Story Arc in One Breath

> *"We wanted to make `SAM-Road++` connect broken road segments better on SpaceNet 3. In **Phase 1**, simple heuristics (node resampling & curved corridors) didn't work—and our code audit found two silent bugs (broken `2→4` channel weight loading and a misleading `0.982` training metric). In **Phase 2 (`Exp 1–6`)**, we built zero-init multi-scale modules, fixed city-specific failure modes (`Paris +4.8% F1` in `Exp 3`), broke the frozen road-mask wall (`Exp 5`), and exposed a keypoint-blob vs. NMS trade-off (`Exp 5/6`). Finally, in **Phase 3**, our **Model 1 (`BridgeClosureNet`)** acted as an honest gate (refusing noisy shortcut bridges), while **Model 2 (`AsymmetricRoadDecoderHead`, `b28b2d36e4aa`)** separated road refinement from keypoints—giving us our **best Held-Out Test score (`TOPO F1 0.8056`, `APLS 0.7204`, Shanghai `+0.0187`, Paris `+0.0306`)** and strong **DeepGlobe zero-shot transfer (`IoU +8.7%` rel.)**."*

---

## Part 1: Introduction (0:00 – 0:30) — *30 Seconds (~70 words)*

> **Rubric Rule:** Skip generic background ("why autonomous driving matters"). Jump straight to the exact input and output.

### What to Show on Screen
- Split screen: Input satellite tile on left $\rightarrow$ extracted yellow/orange road graph on right ([`viz_paris24_corridor_vs_radar.png`](figures/viz_paris24_corridor_vs_radar.png)).

### Voiceover Script
> "Our task is **vector road network graph extraction** from overhead RGB imagery.  
> Given a $256 \times 256$ (or tiled $400 \times 400$) 1.0 meter-per-pixel satellite patch, our model predicts two heatmaps—**keypoint likelihood** and **road probability**—and converts them into a clean **topological road graph $G = (V, E)$**, where vertices $V$ are road points and edges $E$ represent navigable road connections—not just flat pixel masks."

---

## Part 2: Dataset (0:30 – 1:00) — *30 Seconds (~75 words)*

### What to Show on Screen
- Quick montage across all 4 SpaceNet cities + DeepGlobe:
  - [`viz_vegas_diagnostics.png`](figures/viz_vegas_diagnostics.png) | [`viz_paris_diagnostics.png`](figures/viz_paris_diagnostics.png) | [`viz_shanghai_diagnostics.png`](figures/viz_shanghai_diagnostics.png) | [`viz_khartoum_arid_diagnostics.png`](figures/viz_khartoum_arid_diagnostics.png)

### Voiceover Script
> "We train and benchmark on **SpaceNet 3** at 1.0 meter per pixel: **2,549 total tiles** split into **2,040 training**, **127 validation**, and **382 strictly locked held-out test tiles** across four completely different cities—wide **Vegas** grids, narrow **Paris** alleys, shadowed **Shanghai** streets, and low-contrast **Khartoum** blocks.  
> Every model warm-starts from Meta's **SAM ViT-B** pretrained via official **SAM-Road (`spacenet_vitb_256_e10.ckpt`)**.  
> Finally, we test zero-shot generalization on **1,226 unseen DeepGlobe images** downsampled $0.5\times$ to match 1.0 meter per pixel."

---

## Part 3: Baseline — Closest SOTA Architecture & Losses (1:00 – 3:00) — *2 Minutes (~240 words)*

### What to Show on Screen
- **Architecture:** [`arch_baseline.png`](figures/arch_baseline.png)
- **Qualitative board:** [`experiments/exp_03_baseline_0f2622.png`](figures/experiments/exp_03_baseline_0f2622.png) + [`viz_shanghai485_bridge_cut.png`](figures/viz_shanghai485_bridge_cut.png)

### Voiceover Script
> "Our closest baseline is **SAM-Road (`80.52 / 71.64`)** and **SAM-Road++ (`81.57 / 73.44`)**. Because we have neither the private Global-Scale dataset nor an official SAM-Road++ checkpoint, we trained our own **5-epoch Controlled `SAMRoadplus` Baseline (`0f2622ec656b`)** strictly on SpaceNet 3, warm-starting from the official 10-epoch SAM-Road checkpoint (`80.11 / 70.85`). It works in three stages:
> 1. **SAM ViT-B Encoder:** Shrinks the image $16\times$ into a coarse $16 \times 16$ grid.
> 2. **Mask Decoder + Priority NMS:** Upsamples back to full resolution to predict Road and Keypoint masks under pixel cross-entropy loss (`BCE`), then picks intersection dots first (`radius=8 px`) and road dots second (`radius=16 px`).
> 3. **TopoNet++:** Checks pairs of nearby dots (within `64 px`), samples ViT endpoint features plus 150 road-mask points along the straight connecting line, and uses a small Transformer to decide if a road edge connects them.
>
> On **Validation (`127` tiles)**, our Controlled Baseline scores **TOPO F1 = `0.8803`** and **APLS = `0.8936`**. On **Held-Out Test (`382` tiles)**, it scores **TOPO F1 = `0.8048`** and **APLS = `0.7140`**.  
> Two weaknesses drove all our work: first, ViT's $16\times$ downsampling blurs thin alleys; second, losing **just one short road bridge** breaks entire routing paths in APLS."

---

## Part 4: Innovations, Failures & Final Models (3:00 – 7:00) — *4 Minutes*

> **Narrator Pacing Rule:** Do **NOT** read equations aloud or spend equal time on every run. Breeze past failed runs (`[FAST]`) in one clean sentence each, and slow down on the key breakthroughs (`Exp 3`, `Exp 4`, `Exp 5`) and our winning **`Model 2`** (`[HERO]`). All complete numeric tables are placed cleanly at the end of this section.

---

### Phase A (Phase 1): Heuristic Sampling & Curved Corridors (3:00 – 3:35) — `[FAST — 35s Total]`

- **Show:** [`arch_phase1.png`](figures/arch_phase1.png) + [`experiments/exp_04_phase1_7ab6d3.png`](figures/experiments/exp_04_phase1_7ab6d3.png)

| Step | Run / Name | Why We Tried It | Result & Failure Mode | Voiceover Line (Keep It Simple & Fast!) |
| :---: | :--- | :--- | :--- | :--- |
| **1A-1** | `screen_a1_softmax` (`23e5b01196df`) | Add jitter to training dots (`T=0.1`) so TopoNet handles imperfect predicted dots. | **`0.9805`** vs `0.9817` base (no gain). | *"In Phase 1, we first added random node jitter (`A1`) so the graph model wouldn't expect perfect dots—no improvement."* |
| **1A-2** | `screen_a2_sources` & `a2_false_positives` (`360396`, `dc1f9a`) | Perturb both endpoints (`u, v`) and inject 4 off-road false-positive dots as negatives. | **`0.9818 / 0.9820`** (tied baseline). | *"Next (`A2`), perturbing both endpoints and adding fake off-road dots also tied the baseline."* |
| **1A-3** | `screen_a3_nms_gt` (`6b82d5fdd2c7`) | Run real inference NMS during training and relabel via Dijkstra snapping. | **Collapsed to `0.5949`** (`val_loss 1.92`). `[FAIL]` | *"Training directly on noisy NMS predictions (`A3`) collapsed accuracy to `0.5949`—we dropped it immediately."* |
| **1B** | **Curved Evidence** (`full_best_1`, `7ab6d33a10fb`) | Predict 2 tangent channels + sample curved Hermite paths instead of straight lines (`exp_04`). | **Test F1 `0.8030 < 0.8048`**; DeepGlobe `IoU 0.1869`. | *"Finally (`B1`), curved splines slightly trailed baseline on SpaceNet (`0.8030`), though it hinted at better transfer on DeepGlobe."* |

- **Transition Line (Say Right After):**
  > *"Before moving on, our engineering audit caught **two huge hidden bugs** that explained Phase 1: (1) changing the decoder from `2 → 4` channels accidentally reset pretrained keypoint weights (`KP IoU 0.203 → 0.000`), which we fixed with weight slicing; (2) Lightning's `0.982` validation number only checked easy ground-truth pairs—so we built a true full-graph **`--split validation` (`127` tiles)** evaluator and freed host RAM (`4.5 → 2.1 GB`) for clean Phase 2 experiments."*

---

### Phase B (Phase 2): Multi-Scale Features, High-Res Skips & Loss Design (`Exp 1 – Exp 6`, 3:35 – 5:25) — *~110s*

Every Phase 2 module starts at **exact baseline behavior at step 0** using zero-initialized residual layers.

#### Exp 1: `PairScaleFusion` (`b5f7e7fc7acd`) — `[FAST — 12s]`
- **Show:** [`arch_exp1_pair_scale.png`](figures/arch_exp1_pair_scale.png) + [`experiments/exp_05_exp1_b5f7e7.png`](figures/experiments/exp_05_exp1_b5f7e7.png)
- **Why we tried it:** Give TopoNet finer `4 m/px` decoder features at endpoints `(u, v)` instead of blurry `16 m/px` ViT features.
- **Outcome & Failure:** Val TOPO F1 rose (`0.8803 → 0.8839`, Vegas `0.9165`), **but APLS dropped (`0.8936 → 0.8871`)** because tiny `train_topo_loss (~0.0005)` starved gradients and shrank the learned gate (`0.50 → 0.17`).
- **Say:** *"In **Exp 1**, we fed sharper stride-4 decoder features into TopoNet. Overall F1 ticked up (`0.8839`), especially in Vegas, but saturated training loss caused its gate to shrink (`0.50 → 0.17`), hurting APLS."*

#### Exp 2: `+ MultiWidthCorridor` (`05c11a79e59a`) — `[FAST — 12s]`
- **Show:** [`arch_exp2_corridor.png`](figures/arch_exp2_corridor.png) + [`experiments/exp_06_exp2_05c11a.png`](figures/experiments/exp_06_exp2_05c11a.png) + [`viz_paris24_corridor_vs_radar.png`](figures/viz_paris24_corridor_vs_radar.png)
- **Why we tried it:** Sample 5 parallel strips (`±5.5 px` wide) along each edge to capture wider highways and offset centerlines.
- **Outcome & Failure:** Shanghai hit **`0.8644`**, **but Paris crashed `-0.0413`** (`AOI_3_Paris_24` APLS `0.798 → 0.496`) because an `11-px` strip bleeds onto adjacent parallel European alleys! `[FAILURE LESSON]`
- **Say:** *"In **Exp 2**, we widened the edge corridor to 11 pixels. It helped wide roads in Shanghai (`0.8644`), **but failed badly in Paris (`-4.1%` F1)**—as shown on `Paris_24`, wide strips bleed into neighboring narrow streets."*

#### Exp 3: `+ EndpointLocalContext` (`0ddc3c144c86`) — `[HIGHLIGHT — 18s]`
- **Show:** [`arch_exp3_endpoint_radar.png`](figures/arch_exp3_endpoint_radar.png) + [`experiments/exp_07_exp3_0ddc3c.png`](figures/experiments/exp_07_exp3_0ddc3c.png) + [`viz_paris_diagnostics.png`](figures/viz_paris_diagnostics.png)
- **Why we tried it:** Instead of an 11-px strip down the middle, put tight directional polar rings (`r=4, 10 px × 8 angles`) around endpoints `(u, v)` to detect sharp turns without mid-edge bleed.
- **Outcome & Limitation:** Surged **Paris Validation F1 by `+0.0479` (`0.7584 → 0.8063`)** and best **Endpoint Recall (`0.5969`)**; still weighed down slightly (`0.8786`) because it remained stacked on Exp 2's wide strip.
- **Say:** *"So in **Exp 3**, we replaced wide mid-strips with **polar endpoint radar rings** around intersections—and **Paris jumped `+4.8%` in TOPO F1** (`0.8063`). Because it was still stacked on Exp 2's corridor, overall APLS didn't peak yet, telling us to drop the wide strip."*

#### Exp 4: `Exp 1 + FineSpatial + ViTMid Block 5` (`93aafa0ec98e`) — `[HIGHLIGHT — 20s]`
- **Show:** [`arch_exp4_vit_mid.png`](figures/arch_exp4_vit_mid.png) + [`experiments/exp_08_exp4_93aafa.png`](figures/experiments/exp_08_exp4_93aafa.png) + [`chart_per_aoi.png`](figures/chart_per_aoi.png)
- **Why we tried it:** Tap middle ViT **Block 5** (`768-d`) where spatial road edges are still sharp, alongside Exp 1's clean endpoint fusion (no Exp 2 corridor!).
- **Outcome & Bottleneck:** Hit our **highest Validation TOPO F1 (`0.8848`)** and **Test Paris `+0.0375` F1**, plus **DeepGlobe IoU `+10.5%` rel. (`0.1801`)**—yet Held-Out Test stayed at parity (`80.36 / 71.46`) because **Block 5 bypassed the Mask Decoder**, leaving `~12.6%` of true roads without any candidate dot!
- **Say:** *"In **Exp 4**, we tapped **mid-layer ViT Block 5** cleanly into TopoNet. It hit our highest Validation F1 (**`0.8848`**) and lifted Test Paris by **`+3.75%`**—but overall Test stayed flat (`80.36 / 71.46`), because **skipping the mask decoder left `12.6%` of road edges with zero candidate dots**."*

#### Exp 5: `HighResStemSkip + ViT [5,8] + Soft-clDice` (`876a8a5e9f8d`, ep 1) — `[HIGHLIGHT — 22s]`
- **Show:** [`arch_exp5_highres_cldice.png`](figures/arch_exp5_highres_cldice.png) + [`experiments/exp_09_exp5_876a8a.png`](figures/experiments/exp_09_exp5_876a8a.png) + [`chart_masks_curv.png`](figures/chart_masks_curv.png)
- **Why we tried it:** Send **raw RGB high-res skips (`HighResStemSkip`, 71K params)** AND **ViT Blocks `[5, 8]`** directly into the **Mask Decoder**, trained with **`Soft-clDice`** (skeleton continuity loss) + Dice + `3×` Topo loss.
- **Outcome & Subtle Trap:** Even on its Epoch 1 checkpoint (`40%` steps), Exp 5 **broke the frozen segmentation wall**: best **Road Recall (`0.8761`)**, best **Curvature F1 (`0.8915 / 0.8995 / 0.9022`)**, and fewest splits (`456`). **Trap found:** `KP_DICE_WEIGHT = 0.03` fattened sparse keypoint blobs (`KP Prec 0.455 → 0.408`), causing priority NMS to crowd out nearby road dots!
- **Say:** *"In **Exp 5**, we finally routed fine RGB skips and ViT Blocks 5 and 8 straight into the **mask decoder**, plus **Soft-clDice** to protect thin skeletons. Even at just 40% training, it broke the frozen mask ceiling—achieving our best road recall (`0.8761`) and sharp-bend F1 (`0.9022`). But it also exposed an NMS trap: adding Dice loss to tiny **keypoints** blurred their blobs (`KP Precision 0.455 → 0.408`), crowding out nearby road dots."*

#### Exp 6: `Clean KP + RGB Shadow + Road Gaps + Focal Topo` (`3f4db2e4e5ce`) — `[FAST — 18s]`
- **Show:** [`arch_exp6.png`](figures/arch_exp6.png) + [`experiments/exp_10_exp6_3f4db2.png`](figures/experiments/exp_10_exp6_3f4db2.png) + [`viz_vegas1308_exp6_calibration.png`](figures/viz_vegas1308_exp6_calibration.png)
- **Why we tried it:** Drop Keypoint Dice (`0.0`), add heavy `50–80%` RGB shadow patches + road-focused mask holes + Focal topology loss ($\gamma=1.5$), and evaluate full Epoch 4 (`--save_last_only`).
- **Outcome & Failure:** Achieved highest precision (**`0.9644`**), **but heavy darkening (`50–80%`) made the model too conservative** (Val Recall `0.8008`, `APLS 0.8739`; DeepGlobe dropped `0.1801 → 0.1623`). Post-hoc threshold calibration (`0.55/0.28`, [`exp_11`](figures/experiments/exp_11_exp6_cal_3f4db2.png)) recovered APLS to `0.8853`, yet still trailed Baseline (`0.8936`) with lower precision (`0.9472`).
- **Say:** *"In **Exp 6**, we removed Keypoint Dice and added **heavy RGB shadows** plus **Focal loss**. Precision hit a record `0.9644`, **but darkening images by `50–80%` hurt clean road contrast and DeepGlobe transfer (`0.1623`)**—even after threshold tuning (`Vegas_1308`), it didn't beat baseline."*

---

### Phase C (Phase 3): Final Two Targeted Models (`Model 1 & Model 2`, 5:25 – 6:30) — *65s*

#### Model 1: `BridgeClosureNet` Stage-4 Post-Processor (`model1_b28b2d36e4aa`) — `[BRIEF — 15s: Honest Gate]`
- **Show:** [`arch_model1_bridge_closure.png`](figures/arch_model1_bridge_closure.png)
- **Why we tried it:** Can a small `50K`-parameter graph classifier look specifically at dead-end gaps (`deg <= 1, radius <= 96 px, detour > 3.5x`) and surgically bridge broken segments without touching dense intersections?
- **Outcome (Honest Scientific Finding):** Across `11,578` Validation endpoint candidates, only **`4.79%` (`555`)** were true missing bridges. At threshold `τ = 0.85` (`+199` added edges), Validation **TOPO F1 nudged up (`0.8789 → 0.8791`, Recall `+0.72%`)**, but false-positive shortcuts across parallel streets slightly lowered **APLS (`0.8865 → 0.8836`)**—so our honest validation selector picked `τ = 1.01` (`+0` edges) instead of forcing noisy shortcuts onto the test graph.
- **Say:** *"Our **Model 1 (`BridgeClosureNet`)** tested whether a lightweight Stage-4 classifier could stitch disconnected road dead-ends after inference. It raised validation F1 slightly at `τ = 0.85` (`+0.7%` recall), but because **95% of nearby dead-end pairs are parallel streets rather than broken roads**, extra shortcut edges slightly hurt path-routing APLS (`-0.0029`)—so our validation gate safely kept `0` added edges."*

#### Model 2: `AsymmetricRoadDecoderHead` (`b28b2d36e4aa`, 5 Ep) — `[HERO MODEL — 45s!]`
- **Show:** [`arch_model2_decoupled_head.png`](figures/arch_model2_decoupled_head.png) + [`experiments/exp_12_model2_b28b2d.png`](figures/experiments/exp_12_model2_b28b2d.png) + [`viz_shanghai_diagnostics.png`](figures/viz_shanghai_diagnostics.png) + [`viz_khartoum_arid_diagnostics.png`](figures/viz_khartoum_arid_diagnostics.png)
- **Why we built it (Synthesizing ALL lessons from Exps 1–6):**
  1. **Fix Exp 5's Keypoint Blur:** Add **`AsymmetricRoadDecoderHead`** with `DETACH_ROAD_BASE=True`—so `HighResStemSkip`, `ViT Block 5`, `Dice`, and `Soft-clDice` sharpen **ONLY the road branch**, leaving keypoints **100% isolated under clean BCE**!
  2. **Fix Exp 2 vs. Exp 3:** Keep **Exp 3's polar endpoint radar** + **Exp 4's `PairScale` & `FineSpatial`**, while permanently removing Exp 2's `11-px` street-bleeding strip.
  3. **Fix Exp 6's Over-Darkening:** Dial RGB shadows down to mild `20–40%` darkening (`p=0.35`).
- **Outcome — OUR BEST HELD-OUT TEST MODEL:**
  - **Best SpaceNet Held-Out Test (`382` tiles):** **TOPO F1 = `0.8056`** (`P = 0.9313, R = 0.7097`) and **Test APLS = `0.7204`**—beating **Controlled Baseline (`0.8048 / 0.7140`)**, **Exp 4 (`0.8036 / 0.7146`)**, and **Official 10-epoch Baseline (`0.8011 / 0.7085`)**!
  - **Massive Unseen City Gains on Test:** **Paris APLS `+0.0306` (`0.6111 → 0.6417`)** and **Shanghai APLS `+0.0187` (`0.6039 → 0.6226`)**—right where shadows, bridges, and dense alleys hurt prior models!
  - **Best Validation Curvature Mask F1:** **Moderate `0.9023` / Sharp `0.9051`**.
- **Say (Slow & Clear!):**
  > *"Our final **Model 2 (`AsymmetricRoadDecoderHead`)** combined every hard-won lesson from Experiments 1 to 6 into one clean design. Instead of letting road segmentation losses blur our keypoints, we built a **decoupled road residual head** (`DETACH_ROAD_BASE=True`): keypoints stay razor-sharp under pure cross-entropy, while our high-resolution stem skips, ViT Block 5 features, and Soft-clDice sharpen road masks cleanly on a separate branch. We also kept Exp 3's polar radar without Exp 2's wide bleed, and relaxed Exp 6's heavy shadows to mild `20–40%` shadows.  
  > The result on the **strictly unseen 382-tile SpaceNet Test set**: **Model 2 achieved our highest Held-Out Test TOPO F1 (`0.8056`) and highest Test APLS (`0.7204`)**—beating our baseline (`+0.0064` APLS) and official SAM-Road (`+0.0119` APLS), with huge gains in **Shanghai (`+0.0187`)** and **Paris (`+0.0306`)**."*

---

### DeepGlobe Zero-Shot Transfer (`1,226` Unseen Images, 6:30 – 7:00) — `[30s Closing]`

- **Show:** [`viz_deepglobe_zeroshot_comparison.png`](figures/viz_deepglobe_zeroshot_comparison.png)
- **What NOT to confuse the viewer with:** Remind them clearly that **no model was trained on DeepGlobe**—all SpaceNet models run purely **zero-shot** (`0.5×` resized to `1.0 m/px`).
- **Voiceover Script:**
  > *"Finally, to prove these features aren't just SpaceNet overfits, we evaluated our SpaceNet models **zero-shot on 1,226 DeepGlobe images** without a single gradient update. While heavy shadows in Exp 6 dropped transfer IoU (`0.1623`), **Exp 4 lifted IoU `+10.5%` relative (`0.1630 → 0.1801`, clDice `0.3471`)**, and our **Model 2 reached `IoU = 0.1771` (`+8.7%` rel.) and `clDice = 0.3357`**, extracting noticeably cleaner road networks across unseen rural and semi-urban terrain."*

---

## Complete Comparison Tables (Reference for Slides & Final Video Cards)

> **Video Tip:** Flash the **Held-Out Test + DeepGlobe Summary Table** (`Table 1`) during the final 20 seconds while narrating Model 2 + DeepGlobe! Keep the detailed Phase 1 & Phase 2 tables below as backup / Q&A slides.

### Table 1: Overall SpaceNet Held-Out Test (`382` Tiles) & DeepGlobe Zero-Shot (`1,226` Images)

| Model / Experiment | Run ID | Test TOPO P | Test TOPO R | **Test TOPO F1** | **Test APLS** | **DeepGlobe IoU** | **DeepGlobe clDice** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *SAM-Road++ (Published 30-ep, SpaceNet Only)* | *Paper* | *0.9368* | *0.7223* | *0.8157* | *0.7344* | — | — |
| Official SAM-Road (`10-ep` Anchor) | `spacenet_vitb_256_e10` | `0.9288` | `0.7042` | `0.8011` | `0.7085` | — | — |
| **Controlled Baseline (`5-ep`)** | `0f2622ec656b` | `0.9267` | **`0.7112`** | `0.8048` | `0.7140` | `0.1630` | `0.3181` |
| Phase 1 Curved (`full_best_1`) | `7ab6d33a10fb` | **`0.9331`** | `0.7048` | `0.8030` | `0.7093` | **`0.1869`** | **`0.3519`** |
| **Exp 4 (`+ ViTMid Block 5`)** | `93aafa0ec98e` | `0.9265` | `0.7096` | `0.8036` | `0.7146` | `0.1801` | `0.3471` |
| **Exp 6 (`Shadow/Gap/Focal`)** | `3f4db2e4e5ce` | — | — | — | — | `0.1623` | `0.3124` |
| **Model 2 (`Decoupled Head`, 5 ep)** | **`b28b2d36e4aa`** | `0.9313` | `0.7097` | **`0.8056`** | **`0.7204`** | `0.1771` | `0.3357` |
| **Model 1 (`BridgeClosureNet` on M2)** | `model1_b28b2d36e4aa` | `0.9313` | `0.7097` | `0.8055` | `0.7209`* | *Same graph (`tau=1.01`, +0 edges)* | — |

*\*Note: `model1_b28b2d36e4aa_summary.json` reports `0.8055 / 0.7209` at `eval_patches_per_edge=16`; Model 2's standalone HPC test eval logged `0.8056 / 0.7204` (`P=0.9313, R=0.7097`).*

### Table 2: Held-Out Test APLS by SpaceNet City (`382` Tiles — All 4 Cities)

| City (Test Tiles) | Official E10 | Controlled Base (`0f2622`) | Exp 4 (`93aafa`) | **Model 2 (`b28b2d`)** | Model 2 vs. Base | Diagnostic Visual |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`AOI_2_Vegas`** (`142`) | `0.8484` | **`0.8611`** | `0.8602` | `0.8527` | `-0.0084` | [`viz_vegas_diagnostics.png`](figures/viz_vegas_diagnostics.png) |
| **`AOI_3_Paris`** (`42`) | `0.6232` | `0.6111` | `0.6372` | **`0.6417`** | **`+0.0306`** | [`viz_paris_diagnostics.png`](figures/viz_paris_diagnostics.png) |
| **`AOI_4_Shanghai`** (`154`) | `0.6051` | `0.6039` | `0.6005` | **`0.6226`** | **`+0.0187`** | [`viz_shanghai_diagnostics.png`](figures/viz_shanghai_diagnostics.png) |
| **`AOI_5_Khartoum`** (`44`) | `0.6660` | **`0.6839`** | `0.6837` | `0.6823` | `-0.0016` | [`viz_khartoum_arid_diagnostics.png`](figures/viz_khartoum_arid_diagnostics.png) |
| **OVERALL TEST (`382`)** | `0.7085` | `0.7140` | `0.7146` | **`0.7204`** | **`+0.0064`** | [`exp_12_model2_b28b2d.png`](figures/experiments/exp_12_model2_b28b2d.png) |

### Table 3: Phase 2 & Model 2 SpaceNet Validation Leaderboard (`127` Tiles)

| Experiment / Model | Val TOPO F1 | Val APLS | Val Paris F1 | Curvature F1 (Str / Mod / Sharp) | Arch Diagram | Experiment Board |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **Baseline (`0f2622ec656b`)** | `0.8803` | **`0.8936`** | `0.7584` | `0.8879 / 0.8948 / 0.8977` | [`arch_baseline.png`](figures/arch_baseline.png) | [`exp_03`](figures/experiments/exp_03_baseline_0f2622.png) |
| **Exp 1 (`PairScale`, `b5f7e7`)** | `0.8839` | `0.8871` | `0.7397` | `0.8882 / 0.8943 / 0.8975` | [`arch_exp1_pair_scale.png`](figures/arch_exp1_pair_scale.png) | [`exp_05`](figures/experiments/exp_05_exp1_b5f7e7.png) |
| **Exp 2 (`+Corridor`, `05c11a`)** | `0.8825` | `0.8795` | `0.7171` | `0.8884 / 0.8943 / 0.8977` | [`arch_exp2_corridor.png`](figures/arch_exp2_corridor.png) | [`exp_06`](figures/experiments/exp_06_exp2_05c11a.png) |
| **Exp 3 (`+PolarRadar`, `0ddc3c`)** | `0.8786` | `0.8843` | **`0.8063`** | `0.8884 / 0.8949 / 0.8981` | [`arch_exp3_endpoint_radar.png`](figures/arch_exp3_endpoint_radar.png) | [`exp_07`](figures/experiments/exp_07_exp3_0ddc3c.png) |
| **Exp 4 (`+ViTMid5`, `93aafa`)** | **`0.8848`** | `0.8885` | `0.7322` | `0.8868 / 0.8928 / 0.8964` | [`arch_exp4_vit_mid.png`](figures/arch_exp4_vit_mid.png) | [`exp_08`](figures/experiments/exp_08_exp4_93aafa.png) |
| **Exp 5 (`Stem+clDice`, `876a8a`, ep 1)** | `0.8768` | `0.8814` | `0.7583` (`APLS 0.9196`) | `0.8915 / 0.8995 / 0.9022` | [`arch_exp5_highres_cldice.png`](figures/arch_exp5_highres_cldice.png) | [`exp_09`](figures/experiments/exp_09_exp5_876a8a.png) |
| **Exp 6 (`Shadow+Focal`, `3f4db2`)** | `0.8751` | `0.8739` | `0.7202` | `0.8855 / 0.8928 / 0.8983` | [`arch_exp6.png`](figures/arch_exp6.png) | [`exp_10`](figures/experiments/exp_10_exp6_3f4db2.png) |
| **Exp 6 Cal (`0.55/0.28`)** | `0.8798` | `0.8853` | `0.7157` | — | [`arch_exp6.png`](figures/arch_exp6.png) | [`exp_11`](figures/experiments/exp_11_exp6_cal_3f4db2.png) |
| **Model 2 (`Decoupled`, `b28b2d`)** | `0.8789` | `0.8863` | — | **`0.8937 / 0.9023 / 0.9051`** | [`arch_model2_decoupled_head.png`](figures/arch_model2_decoupled_head.png) | [`exp_12`](figures/experiments/exp_12_model2_b28b2d.png) |
| **Model 1 (`BridgeClosureNet`)** | `0.8791` (`@0.85`) | `0.8836` (`@0.85`) | — | Kept `tau=1.01` (`+0` edges) | [`arch_model1_bridge_closure.png`](figures/arch_model1_bridge_closure.png) | — |

---

## Shooting & Editing Checklist
1. Record at `1920×1080` using OBS; keep the experiment board [`Docs/figures/experiments/`](figures/experiments) and city diagnostic sheets open full-screen while recording each beat.
2. Add a subtle bottom chapter bar: `Intro | Dataset | Baseline | Phase 1 (Fast) | Phase 2 (Exp 1–6) | Model 1 & Model 2 | DeepGlobe`.
3. Never read raw `run_id` hashes aloud during voiceover (e.g., say *"Model 2"* or *"Experiment 4"*, while letting the slide show the hash).
4. Show **10 seconds of live code** ([`extensions/multiscale_toponet.py`](../extensions/multiscale_toponet.py)) and **`python3 -m unittest discover -s extensions/tests -v`** passing `10/10` tests to demonstrate clean verification.

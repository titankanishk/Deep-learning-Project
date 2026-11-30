# Video Demonstration Storyboard, Script & Recording Guide (7 Minutes)

**Purpose of This Document:**  
If someone opens this repository with zero prior context, this guide gives both the **end-to-end story** (why every decision happened) and a **second-by-second video presentation blueprint** tailored strictly to the rubric:

| Segment | Target Duration | Strict Focus |
| :--- | :---: | :--- |
| **1. Introduction** | **0:30** | Exact input $\leftrightarrow$ output formulation (zero generic fluff) |
| **2. Dataset** | **0:30** | Sample counts, splits, pretraining anchors, city observations |
| **3. Baseline** | **2:00** | Closest SOTA (**SAM-Road++**): architecture, losses, exact baseline scores |
| **4. Innovations** | **4:00** | Hypothesis $\rightarrow$ Architecture/Loss change $\rightarrow$ Results $\rightarrow$ Root-cause lesson |

---

## Before You Hit Record: The Story Arc in One Breath

> *"We tried to improve `SAMRoadplus` on SpaceNet 3 road graph extraction. First, small node-sampling heuristics and naive on-policy targets didn't work—and our audit revealed **why**: the training loss metric (`0.982`) hid graph failures, a decoder channel edit accidentally wiped keypoint weights, and `~12.6%` of true road edges lacked nearby candidate dots before graph prediction even began. Across Phase 2 (`Exp 1–6`), **aggregate SpaceNet Test stayed at baseline parity (`80.36 / 71.46` vs. `80.48 / 71.40`, below published SAM-Road++ `81.57 / 73.44`)**, while our controlled ablations uncovered city-regime conflicts (`Paris +4.8%` in Exp 3 vs. `-4.1%` in Exp 2), broke the frozen mask/curvature wall (`Exp 5`), and boosted DeepGlobe zero-shot transfer (`IoU +10.5%` rel.) & Test Paris (`+3.75%`)."*

---

## Part 1: Introduction (0:00 – 0:30) — *30 Seconds (~70 words)*

> **Rubric Rule:** Do **NOT** spend time on "why autonomous driving matters" or "maps are useful." Go straight to the mathematical input $\leftrightarrow$ output problem.

### What to Show on Screen
- Split screen or Slide 1 + [viz_paris24_corridor_vs_radar.png](figures/viz_paris24_corridor_vs_radar.png) (Leftmost RGB tile $\rightarrow$ Rightmost yellow/orange graph overlay).

### Word-for-Word Script
> "Our task is **vector road network graph extraction** from overhead RGB imagery.  
> Given a **$256 \times 256$ (or tiled $400 \times 400$) 1.0 meter-per-pixel satellite RGB patch** $I \in \mathbb{R}^{H \times W \times 3}$, we learn an end-to-end model that outputs two intermediate pixel heatmaps—keypoint likelihood $M_{\text{kp}}$ and road probability $M_{\text{road}}$—and converts them into a **topological road graph $G = (V, E)$**, where vertices $V$ are 2D coordinates in pixel space and edges $E$ represent connected navigable road segments—not just flat pixel masks."

### Creative Tip
- Briefly animate or cursor-highlight **one RGB road** turning into **yellow vertex dots** and **orange connecting edges**, emphasizing that a single missing edge breaks graph connectivity even if pixel IoU looks fine.

---

## Part 2: Dataset (0:30 – 1:00) — *30 Seconds (~75 words)*

### What to Show on Screen
- Quick visual montage of the 4 SpaceNet cities (**Vegas**, **Paris**, **Shanghai**, **Khartoum**) + a DeepGlobe sample (`Docs/figures/` or Slide 9 chart).

### Word-for-Word Script
> "We train and benchmark on **SpaceNet 3** at **1.0 m/px**: **2,549 total tiles** using the standard split of **2,040 training**, **127 held-out validation**, and **382 strictly locked test tiles** across four distinct regimes—wide **Vegas** grids, narrow dense **Paris** alleys, tree/shadow-occluded **Shanghai** streets, and low-contrast **Khartoum** roads, where road half-widths span only **1.9 to 2.9 pixels**.  
> Models warm-start from Meta's **SAM ViT-B** (`SA-1B`) pretrained via official **SAM-Road `spacenet_vitb_256_e10.ckpt`** (10 epochs).  
> Finally, we test zero-shot transfer on **1,226 DeepGlobe evaluation images** downsampled $0.5\times$ to $1.0\text{ m/px}$."

### Creative Tip
- Point out **Paris vs. Vegas vs. Khartoum** right on screen—it sets up *why* a single heuristic behaves oppositely across cities later in Section 4!

---

## Part 3: Baseline — Closest SOTA Architecture & Losses (1:00 – 3:00) — *2 Minutes (~240 words)*

### What to Show on Screen
- **1:00 – 2:10:** Slide 3 diagram — [arch_baseline.png](figures/arch_baseline.png).
- **2:10 – 2:40:** Quick glimpse of [`sam_road/model.py`](../sam_road/model.py) / [`sam_road/graph_extraction.py`](../sam_road/graph_extraction.py) and **Slide 2 (`val_topo_f1` trap)** + **Slide 3 baseline box**.
- **2:40 – 3:00:** Show [`viz_shanghai485_bridge_cut.png`](figures/viz_shanghai485_bridge_cut.png) (left panel: connected vs split graph).

### Word-for-Word Script
> "Our closest literature SOTA is **SAM-Road** (`80.52 / 71.64`) and **SAM-Road++** (`81.57 / 73.44` SpaceNet-only `Ours`, or `82.07 / 74.35` `Ours*` pretrained on the **Global-Scale** dataset). Because we have **neither the Global-Scale dataset nor an official SAM-Road++ / Global-Scale checkpoint**, we train strictly on **SpaceNet 3 alone**, warm-starting our in-house **`SAMRoadplus`** (`vectorized_extendline`, `RESAMPLE_MODE=none`) for **5 epochs** (`lr=2e-4`, `batch=8×8`) from official `SAM-Road` `spacenet_vitb_256_e10.ckpt` (`80.11 / 70.85`). It has three stages:
> 1. **SAM ViT-B Encoder:** Converts $256 \times 256$ RGB into a $16\times$ downsampled $16 \times 16 \times 256$ embedding grid.
> 2. **4-Stage Transposed-Conv Mask Decoder + Priority NMS:** Upsamples back to $256 \times 256$ to predict binary Road and Keypoint masks under pixel **Binary Cross-Entropy (BCE)**. Non-Maximum Suppression picks intersection keypoints first (`threshold = 0.195`, radius `8 px`), then road points (`threshold = 0.341`, radius `16 px`), giving keypoints priority.
> 3. **TopoNet++:** For candidate node pairs within `64 px`, it samples ViT endpoint features via `BilinearSampler`, extracts `150` bilinear road-mask values along the straight line + `8 px` extensions (`vectorized_extendline`), and predicts edge connectivity using a Transformer under **masked pair-BCE loss**.
>
> **Controlled Baseline Scores (`0f2622ec656b`, 5 ep):**  
> On **Validation (`127` tiles)**: **TOPO F1 = `0.8803`** (`P 0.9573`, `R 0.8148`), **APLS = `0.8936`**, Road IoU `0.6705`.  
> On **Held-Out Test (`382` tiles)**: **TOPO F1 = `0.8048`**, **APLS = `0.7140`** (tracks published SAM-Road `80.52 / 71.64` rather than SAM-Road++ `81.57 / 73.44` / `82.07 / 74.35` because we had neither the Global-Scale dataset/checkpoint nor node resampling active in this 5-epoch SpaceNet-only fine-tune); **DeepGlobe Zero-Shot IoU = `0.1630`**. Note also why Test drops from Val (`0.8803 → 0.8048`): `test` has fewer Vegas grids (`37.2%` vs. `42.5%`), more dense Shanghai (`40.3%` vs. `33.9%`), and sharper mask difficulty under fixed val thresholds (`Road IoU: 0.6705 → 0.5472`).
>
> **Two key baseline observations pushed our work:** First, Lightning's built-in `val topo_f1 ~0.982` only checks clean ground-truth points—so we built a true full-graph **`--split validation`** gate. Second, ViT's $16\times 16$ patches blur narrow roads, while `TopoNet` saturates (`train_topo_loss ~0.00006`) on clean GT corridors."

### Creative Tip
- When explaining APLS vs TOPO, zoom briefly onto the broken edge in `viz_shanghai485_bridge_cut.png` and show how losing **just 1 bridge** cuts path-routing APLS by `-0.24` to `-0.33`.

---

## Part 4: Innovations, Equations & Empirical Results (3:00 – 7:00) — *4 Minutes (~500 words)*

Split your 4 minutes cleanly into **4 tight beats (`~1 min` each)**:

#### Beat 4A (3:00 – 3:45) — What Failed First (Phase 1 Discipline & Bug Catching)
- **Visual:** [arch_phase1.png](figures/arch_phase1.png) + Slide 5 results highlight.
- **Say:**
  > "First we hypothesized train-vs-test node drift and curved corridors were the culprit. Adding softmax node jitter (`A1/A2`) gave zero gain (`0.9807` vs `0.9817`), and on-policy NMS training targets (`A3`) collapsed patch TOPO F1 to **`0.5949`** due to Dijkstra snapping noise. Worse, our audit caught that expanding `map_decoder.7` from `2 → 4` output channels for tangent fields accidentally reset pretrained keypoint weights (`keypoint_iou: 0.203 → 0.000`). Fixing that with clean weight slicing—and freeing host RAM from `4.5 GB → 2.1 GB` by replacing 2,040 C++ R-trees—enabled our controlled Phase 2 suite."

#### Beat 4B (3:45 – 4:50) — Multi-Scale Features & Per-City Specialization (`Exp 1 – Exp 4`)
- **Visual:** [arch_exp1_3.png](figures/arch_exp1_3.png) + [viz_paris24_corridor_vs_radar.png](figures/viz_paris24_corridor_vs_radar.png) + [chart_per_aoi.png](figures/chart_per_aoi.png).
- **Say (show equations on slide/overlay):**
  > "To fix ViT's `16 m/px` blur inside `TopoNet`, every Phase 2 module uses **zero-initialized residual projections** so step-0 exactly matches SAM-Road++:
  > - **Exp 1 (`PairScaleFusion`):** Samples stride-4 decoder features at endpoints with a learned gate $\sigma(g)$. It boosted Vegas (`0.9075 → 0.9165`), yet `train_topo_loss ~0.0005` caused the gate to shrink (`0.50 → 0.17`).
  > - **Exp 2 (`MultiWidthCorridor`):** Sampled lateral strips at $\{0, \pm 2.5, \pm 5.5\}\text{ px}$. Shanghai hit **`0.8644`**, **but Paris dropped `-0.0413`** because an 11-px swath bleeds into parallel alleys (`AOI_3_Paris_24` APLS `0.798 → 0.496`).
  > - **Exp 3 (`EndpointLocalContext`):** Replaced wide strips with dual polar rings (`r=4, 10 px × 8 angles`) around endpoints—**surging Paris Validation TOPO F1 `+0.0479` (`0.7584 → 0.8063`)** and endpoint recall to **`0.5969`**.
  > - **Exp 4 (`Exp 1 + FineSpatialAdapter + ViTMidAdapter`, Block 5):** Combined `PairScaleFusion` with intermediate **ViT Block 5** (`768-d`) features (without isolating Block 5 alone) on `seed=42`. Adapter norm grew `2.5×` (`3.66`), nudging **Validation TOPO F1 by `+0.0009` over Exp 1 (`0.8839 → 0.8848`) and `+0.0045` over baseline**, while **APLS remained slightly below baseline (`0.8885` vs `0.8936`)**. On **382 Held-Out Test tiles**, Exp 4 remained at aggregate parity (`80.36 / 71.46` vs. `80.48 / 71.40`), while lifting **Test Paris by `+0.0375` F1** and **DeepGlobe Zero-Shot IoU `+10.5%` rel. (`0.1630 → 0.1801`)**."

#### Beat 4C (4:50 – 5:50) — Breaking the Frozen Mask Wall (`Exp 5`)
- **Visual:** [arch_exp4_5.png](figures/arch_exp4_5.png) + [chart_masks_curv.png](figures/chart_masks_curv.png).
- **Say:**
  > "Why didn't Exp 4 lift masks? Because Block 5 bypassed `map_decoder`, leaving `~12.6%` of GT edges missing any candidate node (`<12 px`). In **Exp 5**, we added a lightweight **71K-param `HighResStemSkip`** (`2m` & `4m` RGB skips directly into the decoder), routed **ViT Blocks `[5, 8]`** to **both** Decoder and TopoNet, added differentiable **`Soft-clDice`** ($\text{iter}=3$) alongside Dice, plus **Mask-Gap holes** & **`3×` Topo loss**.
  > Even when evaluated only on its saved **Epoch 1** checkpoint (`2,646` steps vs. `6,615` for Baseline and Exps 1–4), Exp 5 **broke the frozen segmentation wall**: best **Road Recall (`0.8761`, `+0.93%`)**, best **Centerline F1 across Straight/Moderate/Sharp bends (`0.8915 / 0.8995 / 0.9022` vs. Baseline `0.8879 / 0.8948 / 0.8977`)**, and best **Paris APLS (`0.9196`)**."

#### Beat 4D (5:50 – 7:00) — Diagnosis & Exp 6 Calibration Synthesis
- **Visual:** [arch_exp6.png](figures/arch_exp6.png) + [chart_bottlenecks.png](figures/chart_bottlenecks.png) + [viz_vegas1308_exp6_calibration.png](figures/viz_vegas1308_exp6_calibration.png).
- **Say:**
  > "Exp 5 also exposed a subtle NMS trap: **Keypoint Dice (`0.03`) widened sparse keypoint blobs** (`KP Precision: 0.455 → 0.408`), causing priority-1 keypoints to suppress neighboring road dots inside `ROAD_NMS_RADIUS=16`.  
  > So in **Exp 6 (`Epoch 4`, `6,615` steps)** we set **`KP_DICE_WEIGHT = 0.0`**, moved shadow occlusion directly onto training **RGB patches** (GT intact), focused mask gaps on road pixels, and added mean-normalized **Focal topology loss ($\gamma=1.5$)**.  
  > At baseline cutoffs (`0.705`), Exp 6 hit our **highest precision (`0.9644`)** but conservative recall (`0.8008`). Lowering inference cutoffs post-hoc (`0.55 / 0.28`) recovered recall (`0.8213`) and APLS (`0.8739 → 0.8853`, `440` components), at the cost of lower Precision (`0.9472 < 0.9573` baseline) and still trailing Baseline F1/APLS (`0.8798 / 0.8853` vs. `0.8803 / 0.8936`, with no calibrated baseline run). Together, Exps 1–6 prove **why aggregate SpaceNet scores plateaued** and show **where multi-scale priors actually transfer**: dense unseen **Paris (`+3.75%` F1)** and **DeepGlobe zero-shot (`+10.5%` rel. IoU)**."

---

## Shooting & Editing Checklist
1. Record at `1920×1080` using OBS; keep [`WEEKLY_EXPERIMENTS_PRESENTATION.pptx`](WEEKLY_EXPERIMENTS_PRESENTATION.pptx) open in full-screen presenter view for diagrams/tables.
2. Put a subtle **timer overlay / chapter bar** matching `Intro | Dataset | Baseline | Phase 1 | Exp 1-4 | Exp 5 | Exp 6` so graders immediately see structure.
3. Show **10 seconds of live code** ([`extensions/multiscale_toponet.py`](../extensions/multiscale_toponet.py)) and **`python3 -m unittest`** passing `8/8` tests to prove clean engineering execution.

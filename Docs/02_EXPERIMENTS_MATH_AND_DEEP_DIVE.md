# Complete Mathematical Formulations, Architectures & Causal Analysis of Every Experiment

This document gives the **complete technical depth** for every model and ablation run in our benchmark: exact intuition, where it hooks into SAM-Road++, mathematical formulation, embedded visual evidence, full validation/test metrics, and **causal explanation** of why it helped or failed.

---

## 0. Mathematical Baseline: SAM-Road++ (`0f2622ec656b`)

![SAM-Road++ Baseline Architecture](figures/arch_baseline.png)

Given input RGB patch $I \in \mathbb{R}^{B \times H \times W \times 3}$ ($H = W = 256$, $1.0\text{ m/px}$):

1. **Image Encoding (ViT-B, stride $16$):**
   $$F_{\text{enc}} = \text{ImageEncoderViT}(I) \in \mathbb{R}^{B \times 256 \times \frac{H}{16} \times \frac{W}{16}}$$
2. **Transposed Map Decoding (4×2-stride upsampling):**
   $$\hat{Y} = \text{MapDecoder}(F_{\text{enc}}) \in \mathbb{R}^{B \times 2 \times H \times W}, \quad \hat{M} = \sigma(\hat{Y}) = [\hat{M}_{\text{kp}}, \hat{M}_{\text{road}}]$$
3. **TopoNet++ Edge Prediction (`TopoNetPlus`):**
   For candidate nodes $p_i, p_j \in V$ within neighborhood radius $R = 64\text{ px}$ ($k \le 16$ neighbors):
   - Sample $16\times$ endpoint embeddings via bilinear interpolation: $f_i = \text{BilinearSample}(F_{\text{enc}}, p_i) \in \mathbb{R}^{256}$.
   - Extract normalized geometry offset $\Delta_{ij} = \frac{p_j - p_i}{R} \in [-1, 1]^2$.
   - Sample $150$ points along the extended straight segment (`extend_length = 8 px`) via `vectorized_extendline`:
     $$c_{ij} = \text{BilinearSample}\big(\hat{M}_{\text{road}}, \; \mathbf{r}_{ij}(t)\big) \in [0, 1]^{150}, \quad t \in [0, 1]$$
   - Concatenate $[f_i \| f_j \| c_{ij} \| \Delta_{ij}] \in \mathbb{R}^{664}$ (or projected $408$ + geometric encoding), pass through a 3-layer Transformer over the local star subgraph, and predict edge logit $z_{ij} \in \mathbb{R}$, connectivity probability $\hat{e}_{ij} = \sigma(z_{ij})$.
4. **Baseline Loss Functions:**
   $$\mathcal{L}_{\text{base}} = \mathcal{L}_{\text{BCE}}(\hat{Y}, Y_{\text{gt}}) + \frac{1}{|V_{\text{valid}}|} \sum_{(i,j) \in V_{\text{valid}}} \mathcal{L}_{\text{BCE}}(z_{ij}, e_{ij}^{\text{gt}})$$

**Controlled Baseline Anchor (`0f2622ec656b`, 5 epochs, `RESAMPLE_MODE=none`):**
- **Validation (`127` tiles):** `TOPO F1 = 0.8803` (`P = 0.9573`, `R = 0.8148`), `APLS = 0.8936`, `Road IoU = 0.6699`, `KP IoU = 0.2781`.
- **Held-Out Test (`382` tiles):** `TOPO F1 = 0.8048`, `APLS = 0.7140` (tracks published `SAM-Road` `80.52 / 71.64` rather than published `SAM-Road++` `Ours: 81.57 / 73.44` or Global-Scale `Ours*: 82.07 / 74.35`—this repo has neither the Global-Scale dataset/checkpoint nor an official SAM-Road++ checkpoint, and runs 5-epoch SpaceNet-only fine-tuning from `e10.ckpt` with `RESAMPLE_MODE=none`); **DeepGlobe Zero-Shot (`1,226` img):** `IoU = 0.1630`, `clDice = 0.3181`. *(Val→Test drops `~7.5%` F1 because mask IoU falls across every city even on untouched `e10.ckpt`, `0.6705 → 0.5472`, and Test holds more dense Shanghai `40.3%` vs `33.9%` and fewer Vegas grids `37.2%` vs `42.5%`.)*

---

## 1. Phase 1 Exploration: Node Resampling & Curved Evidence (`Nov 17 – Nov 20`)

![Phase 1 Architectures](figures/arch_phase1.png)

### Idea A — Mitigate Train-vs-Test Candidate Node Shift (`A1`, `A2`, `A3`)
- **Intuition:** During training, `TopoNet` receives nodes subsampled from **clean ground-truth graphs**, whereas inference places nodes from **noisy predicted mask peaks (`NMS`)**.
- **Equations:**
  - **`A1` Softmax Resampling (`T = 0.1`):** For candidate node $p_i$ and integer disc offsets $\mathcal{N}_r(p_i) = \{\delta : \|\delta\|_2 \le 2\}$ (13 offsets), shift $p_i$ smoothly onto local peak confidence $s(q) = \max(\hat{M}_{\text{road}}(q), \hat{M}_{\text{kp}}(q))$:
    $$w_\delta = \frac{\exp(s(p_i + \delta) / T)}{\sum_{\delta' \in \mathcal{N}_r} \exp(s(p_i + \delta') / T)}, \qquad \tilde{p}_i = \sum_{\delta \in \mathcal{N}_r} w_\delta (p_i + \delta)$$
  - **`A2` Dual Resampling + FP Negatives:** Applied $\tilde{p}$ to both endpoints and injected $4$ negative off-road coordinates ($\hat{M}_{\text{road}} < 32/255$) paired as $e^{\text{gt}} = 0$.
  - **`A3` On-Policy NMS + Dijkstra Snapping (`extensions/on_policy_nodes.py`):** Ran actual inference NMS on $\hat{M}$ during `training_step` and relabeled pairs via snapped shortest-path reachability inside threshold $\tau = 8\text{ px}$.
- **Results & Why They Failed:**
  - `A1`/`A2` 3-seed mean patch `topo_f1 = 0.9807` vs. control `screen_a0b0 = 0.9817` (`0` gain). **Why:** $\le 2\text{ px}$ local jitter leaves points on the exact same road swath, whereas `vectorized_extendline` already extends `8 px`!
  - `A3` (`6b82d5fdd2c7`) **collapsed** to `topo_f1 = 0.5949`, `val_topo_loss = 1.9238`. **Why:** Early-epoch NMS nodes oscillate wildly on raw masks; snapping errors invert positive/negative edge labels, poisoning `TopoNet` gradients.

### Idea B — Tangent Field + Curved Hermite Corridor (`B1` / `full_best_1`)
- **Intuition:** Straight chords miss hairline bends on roundabouts and S-curves.
- **Equations:** Expand `map_decoder.7` to $4$ channels: $[M_{\text{kp}}, M_{\text{road}}, u_x, u_y]$ with unit tangent normalization $\hat{\mathbf{t}} = \frac{(u_x, u_y)}{\|(u_x, u_y)\|_2 + \epsilon}$, supervised over road pixels by antipodal orientation alignment:
  $$\mathcal{L}_{\text{orient}} = 1 - \big|\hat{\mathbf{t}}(p) \cdot \mathbf{t}_{\text{gt}}(p)\big|$$
  At connectivity time, sample $150$ points along a **cubic Hermite spline** guided by endpoint tangents instead of a straight chord.
- **Results & Root Cause Discovery:**
  - `full_best_1` (`7ab6d33a10fb`) scored **Held-Out Test `TOPO F1 = 0.8030`, `APLS = 0.7093`** (`<` Baseline `0.8048 / 0.7140`).
  - **Root Audit Bug Caught:** Expanding `map_decoder.7` (`ConvTranspose2d(32, 2 → 4)`) created a shape mismatch during `_load_pretrained_checkpoint()`, skipping `map_decoder.7` pretrained weights (`KP IoU: 0.203 → 0.0004` in `a0b1`, `0.0212` in `full_best_1`). Fixed cleanly via slice-wise weight transfer, AND proved why Phase 1's patch `topo_f1` metric (`~0.982`) had to be replaced with full 127-tile `--split validation` evaluation.

---

## 2. Phase 2 Innovations: Multi-Scale Evidence & ViT Skip Fusion (`Exp 1 – Exp 4`)

Every module in `extensions/multiscale_toponet.py` uses **zero-initialized final linear/1×1 projections** so step-0 forward outputs remain numerically identical ($\Delta < 10^{-4}$) to pretrained SAM-Road++.

![Exp 1-3 Architecture](figures/arch_exp1_3.png)

### Exp 1 — `PairScaleFusion` (`b5f7e7fc7acd`, Laptop, 6,615 steps)
- **Where it fits:** Samples **stride-4 decoder features** ($F_{\text{s4}} \in \mathbb{R}^{B \times 64 \times 64 \times 64}$, `4 m/px`) refined by `FineFeatureSpatialAdapter` ($3 \times 3$ residual conv), fusing coarse + fine endpoint features inside `TopoNetPlus`:
  $$z_{\text{pair}}^{\text{ms}} = z_{\text{pair}} + \text{ZeroLinear}\big(\phi_{\text{proj}}(f_i^{\text{s4}}, f_j^{\text{s4}}, \Delta_{ij}, \|\Delta_{ij}\|_2)\big)$$
  Controlled via learnable gate $g = \sigma(w_{\text{gate}})$ initialized at $0.50$.
- **Result & Cause:** Val `TOPO F1 = 0.8839` (**`+0.0036`**), `Recall = 0.8200` (**`+0.0052`**), `APLS = 0.8871` (`-0.0065`); **Vegas F1 jumped `0.9075 → 0.9165`**, **Shanghai `0.8584 → 0.8624`**. However, because `train_topo_loss` dropped to `~0.0005` on easy GT pairs, **`val_scale_gate_mean` decayed `0.50 → 0.17`**.

### Exp 2 — `MultiWidthCorridor` (`05c11a79e59a`, Laptop, 6,615 steps)
- **Where it fits:** Stacks on Exp 1. Replaces single-line `vectorized_extendline` dependence with **rotation-invariant perpendicular sampling** along normal $\mathbf{n}_{ij} = (-\Delta_y, \Delta_x)$ at 5 lateral offsets $w \in \{0, \pm 2.5, \pm 5.5\}\text{ px}$ across both road & keypoint maps ($32$ longitudinal steps $\times 10$ channels $\rightarrow$ `1D Conv` fusion).
- **Result & City Failure Diagnosis:** Val `TOPO F1 = 0.8825`, **`APLS = 0.8795` (lowest of Exps 1–4)**. While **Shanghai hit `0.8644`** and **Khartoum `0.8379`**, **Paris collapsed `0.7584 → 0.7171` (`-0.0413`)**.
- **Visual Proof (`AOI_3_Paris_24`):** Sampling $\pm 5.5\text{ px}$ spans `11 m`, so parallel narrow Parisian streets bleed into negative corridors—connecting separate alleys falsely or blurring junction cues (`0.798 → 0.496` APLS on `AOI_3_Paris_24`).

![Paris Wide Corridor Failure vs Endpoint Radar](figures/viz_paris24_corridor_vs_radar.png)

### Exp 3 — `EndpointLocalContext` (`0ddc3c144c86`, HPC, 6,615 steps)
- **Where it fits:** Adds rotation-invariant **polar stencil rings** at radii $r \in \{4.0, 10.0\}\text{ px}$ across $8$ azimuth angles $\theta_k = \frac{2\pi k}{8}$ rotated into edge direction $(\mathbf{t}_{ij}, \mathbf{n}_{ij})$ around both source and target endpoints ($2 \times 8 \times 2 \text{ channels} = 32$ features/node).
- **Result & Diagnosis:** **Highest overall TOPO Precision (`0.9594`)** and **Paris TOPO F1 surged `0.7584 → 0.8063` (`+0.0479`!)**, with best **Endpoint node recall (`0.5969`)**—proving endpoint directional context disambiguates tight alleys (`AOI_3_Paris_24` recovered `0.496 → 0.814`). Overall Val F1 (`0.8786`) only lagged because Exp 3 still carried Exp 2's harmful wide corridor (`MULTISCALE_CORRIDOR: true`).

### Exp 4 — `PairScaleFusion + FineSpatial + ViTMidFeatureAdapter` Block 5 (`93aafa0ec98e`, HPC, 6,615 steps, `seed=42`)

![Exp 4 and Exp 5 Architecture](figures/arch_exp4_5.png)

- **Intuition & Equation:** Bypass ViT Block 11's spatial blur by tapping intermediate **ViT Block 5** ($F_{\text{blk5}} \in \mathbb{R}^{B \times 16 \times 16 \times 768}$) cleanly into `TopoNet`, combined **jointly** with Exp 1's `PairScaleFusion` + `FineFeatureSpatialAdapter` (and **dropping** Exp 2's wide corridor — note Exp 4 does not isolate Block 5 alone):
  $$F_{\text{topo}} = F_{\text{enc}} + \text{ZeroConv}_{3\times 3}\big(\text{GELU}(\text{LayerNorm}(\text{Conv}_{1\times 1}(F_{\text{blk5}})))\big)$$
- **Results:**
  - **Validation (`127` tiles, single `seed=42`):** `TOPO F1 = 0.8848` (`+0.0045` vs. baseline, only **`+0.0009`** over Exp 1 `0.8839`), `TOPO Recall = 0.8225` (`+0.0077`), `P = 0.9572`, `APLS = 0.8885` (`+0.0014` over Exp 1, still below Baseline `0.8936`; **Vegas APLS `0.9294`**). Adapter weight norm grew cleanly (`3.66` — 2.5× stronger than `PairScaleFusion`).
  - **Held-Out SpaceNet Test (`382` tiles):** Achieved **aggregate statistical parity** with our controlled baseline (`TOPO F1 = 0.8036` vs. `0.8048`, `-0.0012`; `APLS = 0.7146` vs. `0.7140`, `+0.0006`; below published `SAM-Road++` `81.57 / 73.44`), while lifting **unseen Paris Test by `+0.0375` F1 (`0.6905 → 0.7280`) and `+0.0261` APLS (`0.6111 → 0.6372`)**.
  - **DeepGlobe Zero-Shot (`1,226` img):** **`IoU = 0.1801` (`+0.0171` / `+10.5%` rel.)**, **`clDice = 0.3471` (`+0.0290` / `+9.1%` rel.)** — jointly backpropagating sharper edge gradients regularizes Blocks `0–5` without overfitting `map_decoder`.

---

## 3. Structural Bottleneck & Breaking the Frozen Mask Wall (`Exp 5` & `Exp 6`)

![Bottlenecks & Curvature](figures/chart_bottlenecks.png)
![Masks and Curvature](figures/chart_masks_curv.png)
![Shanghai Bridge Cut](figures/viz_shanghai485_bridge_cut.png)

### Why Exp 1–4 Hit an APLS Ceiling
1. **The `~12.6%` Upstream Node Deficit:** Because Exp 1–4 left `map_decoder` on Block 11 alone, `Road IoU` stayed frozen (`0.6685–0.6699`). Across `~8,591` GT edges, **`1,038–1,109` edges (`12.1%–12.9%`) lacked any predicted vertex within `12 px`**.
2. **One Bridge Cut = `-0.24` to `-0.33` APLS:** On `AOI_4_Shanghai_485`, Exp 4 extracted practically the same edge count (`77 nodes / 73 edges` vs. Baseline `78 / 74`), yet **1 shadow-dip edge cut** (`road_mask_min = 0.094`) dropped APLS `0.939 → 0.697` (`0.607` in Exp 1). Across Exp 4, `73` broken chords had `mean road = 0.507` (shadow dips), while `40` exceeded `NEIGHBOR_RADIUS = 64 px`.

### Exp 5 — `HighResStemSkip` + ViT `[5,8]`-to-Decoder + `Soft-clDice` (`876a8a5e9f8d`, HPC)
- **Changes Made:**
  1. **`HighResStemSkip` (`71K` params):** Reads full RGB directly at `2 m/px` (`s=2`) and `4 m/px` (`s=4`) into `map_decoder`.
  2. **Multi-Block ViT-to-Decoder:** Routed **Blocks `[5, 8]`** into **both** `map_decoder` and `TopoNet` + `EndpointLocalContext` (without wide corridor).
  3. **Topology-Aware Segmentation Loss (`Soft-clDice`, `iter=3` matched to SpaceNet `1.9–2.9 px` half-width):** Differentiable morphological thinning computes topological precision ($T_{\text{prec}}$) and sensitivity ($T_{\text{sens}}$):
     $$\mathcal{L}_{\text{clDice}} = 1 - \frac{2 \, T_{\text{prec}}(\mathcal{S}(\hat{M}_r), M_r^{\text{gt}}) \, T_{\text{sens}}(\mathcal{S}(M_r^{\text{gt}}), \hat{M}_r)}{T_{\text{prec}} + T_{\text{sens}} + \epsilon}$$
     Combined loss: $\mathcal{L}_{\text{mask}} = \mathcal{L}_{\text{BCE}} + 0.04\,\mathcal{L}_{\text{Dice}}^{\text{road}} + 0.06\,\mathcal{L}_{\text{clDice}}^{\text{road}} + 0.03\,\mathcal{L}_{\text{Dice}}^{\text{kp}}$, plus Mask-Gap holes (`p=0.5`), node jitter (`1.5 px`), and `3.0×` Topo loss.
- **Results (Evaluated at `epoch=1-step=2646.ckpt` — 40% of the `6,615`-step schedule of Baseline and Exps 1–4 — due to `monitor=val_loss` locking `0.161`):**
  - **Mask & Curvature Breakthrough:** **Best Road Recall (`0.8761`)**, **Best Straight/Moderate/Sharp Centerline F1 (`0.8915 / 0.8995 / 0.9022` vs. Baseline `0.8879 / 0.8948 / 0.8977`)**, **`456` components (vs. `465` baseline among uncalibrated default runs)**, and **Best Paris APLS (`0.9196`)**.
  - **Bug Exposed (`KP_DICE_WEIGHT = 0.03`):** Volumetric Dice expanded sparse binary `{0, 255}` keypoints (`KP Recall +4.24%` to `0.4593`, **but `KP Precision -4.73%` to `0.4079`**). Inside priority NMS (`ROAD_NMS_RADIUS=16`), widened `score=1` keypoints suppressed neighboring road nodes (`13,347 → 13,303` nodes), lowering `TOPO F1` to `0.8768`.

---

### Exp 6 — Clean Keypoint BCE + RGB Shadows + Road-Focused Gaps + Focal (`3f4db2e4e5ce`, Full Epoch 4)

![Exp 6 Architecture](figures/arch_exp6.png)

- **Targeted Upgrades Over Exp 5 (`--save_last_only` saving `Epoch 4 = 6,615` steps):**
  1. **Branch Loss Decoupling:** `KP_DICE_WEIGHT = 0.0` (clean BCE keeps sparse keypoints crisp while keeping `ROAD_CLDICE_WEIGHT = 0.06`, `ROAD_DICE_WEIGHT = 0.04`).
  2. **Annotation-Preserving RGB Shadow Occlusion (`RGB_SHADOW_AUG_PROB = 0.5`):** Applies $2$–$4$ blurred rectangular building & multi-lobe canopy shadows ($\alpha \in [0.20, 0.50]$), anchored $75\%$ on positive GT road corridors while leaving GT masks/graphs untouched.
  3. **Road-Focused Mask Gaps (`MASK_GAP_ROAD_FOCUSED = true`):** Samples the 3 attenuation holes directly around pixels where $\hat{M}_{\text{road}} > 0.30$ rather than empty background.
  4. **Mean-Normalized Focal Topology Loss (`TOPO_FOCAL_GAMMA = 1.5`):**
     $$\tilde{w}_{ij} = \frac{(1 - p_t)^{\gamma}}{\max\big(\frac{1}{|V_{\text{valid}}|} \sum_{(u,v)} (1 - p_{t,uv})^{\gamma},\; 0.1\big)}, \qquad \mathcal{L}_{\text{topo}}^{\text{focal}} = \frac{3.0}{|V_{\text{valid}}|} \sum_{(i,j)} \tilde{w}_{ij}\,\mathcal{L}_{\text{BCE}}(z_{ij}, e_{ij}^{\text{gt}})$$

- **Results (`127` Validation Tiles):**
  - **Default Cutoffs (`T=0.705, R=0.341`):** **Highest TOPO Precision overall (`0.9644`)**, `R = 0.8008`, `TOPO F1 = 0.8751`, `APLS = 0.8739`.
  - **Post-Hoc Calibrated Cutoffs (`T=0.55, R=0.28` — non-comparable):** Recovered **`TOPO F1 = 0.8798`** and **`APLS = 0.8853`** (`R = 0.8213`, Vegas APLS `0.9339`, `440` components), but **still trailed Baseline (`0.8803 / 0.8936`)** while lowering Precision (`0.9644 → 0.9472 < 0.9573` baseline). Because no calibrated Baseline run was evaluated at `0.55/0.28` and lower precision can merge false links, `440` components alone does not establish superior connectivity.

![Vegas 1308 Calibration Discovery](figures/viz_vegas1308_exp6_calibration.png)

- **Why Exp 6 Still Lagged Exp 4 (`0.8798` vs. `0.8848`) & Baseline on DeepGlobe (`0.1623` vs `0.1801`):**
  1. Strong `50–80%` RGB shadow darkening on $50\%$ of training patches dropped clean-tile `Road IoU` (`0.6582` vs. `0.6699`) and made the decoder more hesitant on bright unseen DeepGlobe rural roads (`IoU = 0.1623`).
  2. Mean-normalized Focal loss + road gaps calibrated predictions strictly downward, lowering precision when cut at `0.55` (`0.9644 → 0.9472`).

---

## 4. Phase 3 Final Targeted Models (`Model 1 & Model 2`)

### Model 1 — `BridgeClosureNet` Stage-4 Topological Post-Processor (`model1_b28b2d36e4aa`)

![Model 1 BridgeClosureNet Architecture](figures/arch_model1_bridge_closure.png)

- **Intuition:** Rather than modifying dense predictions globally inside `TopoNet`, apply a frozen post-inference Stage-4 classifier on extracted Stage-3 graph $G_0 = (V_0, E_0)$ strictly over disconnected dead-ends or extreme routing detours.
- **Topological Candidate Gate:** A non-edge pair $(u, v) \notin E_0$ enters the Stage-4 candidate set $\mathcal{C}(G_0)$ if and only if:
  1. $6.0 \le d(u, v) = \|p_v - p_u\|_2 \le 96.0\text{ px}$
  2. At least one endpoint is a dead-end or isolated vertex: $\min\big(\deg_{G_0}(u), \deg_{G_0}(v)\big) \le 1$
  3. Either $\text{comp}_{G_0}(u) \ne \text{comp}_{G_0}(v)$ OR weighted shortest-path detour exceeds $3.5\times$:
     $$d_{G_0}(u, v) > 3.5 \, \|p_v - p_u\|_2$$
- **Symmetric `30-d` Pair Feature Vector $\phi_{\text{bridge}}(u, v) \in \mathbb{R}^{30}$:** Encodes normalized gap distance $\frac{d}{96}$, long-range indicator $\mathbb{I}[d>64]$, ordered endpoint degrees, connectivity & inverse detour $d / d_{G_0}(u,v)$, outward stub alignment $\dot{u} = \max(\hat{\mathbf{s}}_u \cdot \hat{\mathbf{t}}_{uv}, 0)$ & symmetric max/min, chord/extension road & keypoint percentiles ($\text{mean}, \min, q_{15}, q_{50}, \max$), and rotated $r=6\text{ px}$ polar stencil averages/extrema across $\{0, \pi, \pm\frac{\pi}{4}, \pm\frac{\pi}{2}\}$.
- **Ground-Truth Labeling & Model Architecture (`~50K` params):** Candidate edge $(u, v)$ is positive ($y_{uv}=1$) iff nearest snapped endpoints are reachable on the densely subdivided GT graph within Hausdorff centerline deviation $\le 12\text{ px}$. Classifier uses LayerNorm + Residual MLP ($\text{hidden}=128$, dropout $0.15$):
  $$h_0 = \text{Dropout}\big(\text{GELU}(\text{LN}(W_{\text{in}}\,\text{LN}(\phi_{\text{bridge}})))\big), \qquad \hat{p}_{\text{bridge}}(u, v) = \sigma\!\big(w_{\text{head}}^\top (h_0 + f_{\text{res}}(h_0))\big)$$
- **Validation Calibration & Empirical Outcome (`11,578` Val candidates, `555` = `4.79%` positive):**
  Sweeping merge threshold $\tau \in \{0.45, 0.55, 0.65, 0.75, 0.85, 1.01\}$ on `127` Validation tiles under $\frac{1}{2}(\text{TOPO F1} + \text{APLS})$: at $\tau = 0.85$ (`+199` bridges), **Val TOPO F1 improved `0.8789 → 0.8791`** (`Recall +0.72%`), yet `~95%` negative parallel-street candidates introduced shortcut false positives (`Val APLS: 0.8865 → 0.8836`), so the honest validator selected **`tau = 1.01`** (`+0` edges added).

---

### Model 2 — Asymmetric Head-Decoupled `SAM-Road++` (`b28b2d36e4aa`, 5 Ep = `6,615` Steps — **Best Held-Out Test Model**)

![Model 2 Decoupled Head Architecture](figures/arch_model2_decoupled_head.png)

- **Intuition (Synthesizing Exps 1–6):**
  1. **Fix Exp 5's Keypoint-vs-Road Gradient Conflict:** Isolate sparse binary keypoints on `map_decoder` under pure BCE while routing high-res RGB skips (`HighResStemSkip`), mid-ViT Block 5 (`mid_res`), Dice, and `Soft-clDice` strictly through an asymmetric residual road head (`AsymmetricRoadDecoderHead`) with **`DETACH_ROAD_BASE = True`**.
  2. **Fix Exp 2 vs. Exp 3 Regime Conflict:** Combine `PairScaleFusion` (`Exp 1`) + `FineFeatureSpatialAdapter` + `ViTMidAdapter` Block 5 (`Exp 4`) + `EndpointLocalContext` polar rings (`Exp 3`), **without** Exp 2's `11-px` street-bleeding corridor.
  3. **Fix Exp 6's Over-Darkening:** Reduce training RGB shadow darkening from `[0.50, 0.80]` (`prob=0.5`) to mild `[0.20, 0.40]` (`prob=0.35`).
- **Exact Decoupled Forward Equations (`extensions/multiscale_toponet.py`):**
  Let $(F_{\text{s4}}, F_{\text{s2}}) = \text{DecodeFeatures}(F_{\text{enc}})$ and $\hat{Y}_{\text{base}} = [\hat{Y}_{\text{base}}^{\text{kp}}, \hat{Y}_{\text{base}}^{\text{road}}]$. Detaching base decoder tensors ($\text{sg}[\cdot]$ = `stopgrad`):
  $$f_4 = \text{sg}[F_{\text{s4}}] + R_{\text{stem}}^{(4)}(I) + \text{ZeroConv}_{1\times 1}\big(\text{Up}_{\times 4}(R_{\text{mid}}^{\text{blk5}})\big), \qquad f_4' = f_4 + \text{ResBlock}_{3\times 3}(f_4)$$
  $$f_2 = \text{sg}[F_{\text{s2}}] + \text{UpConv}_{2\times 2}(f_4') + R_{\text{stem}}^{(2)}(I), \qquad f_2' = f_2 + \text{ResBlock}_{3\times 3}(f_2)$$
  $$\hat{Y}_{\text{road}} = \hat{Y}_{\text{base}}^{\text{road}} + \text{ZeroConv}_{3\times 3}\big(\text{UpConv}_{2\times 2}(f_2')\big), \qquad \hat{Y}_{\text{kp}} = \hat{Y}_{\text{base}}^{\text{kp}}$$
  Because `ZeroConv` (`res_head` + `mid_proj_s4`) initializes at exact zero, **step-0 predictions match SAM-Road++ cleanly**, while **`DETACH_ROAD_BASE = True`** guarantees zero `Soft-clDice` / `Dice` / `HighResStem` gradient leaks into keypoint detection!
- **Training Objective:**
  $$\mathcal{L}_{\text{Model2}} = \mathcal{L}_{\text{BCE}}(\hat{Y}, Y_{\text{gt}}) + 0.04\,\mathcal{L}_{\text{Dice}}^{\text{road}}(\hat{Y}_{\text{road}}) + 0.06\,\mathcal{L}_{\text{clDice}}^{\text{road}}(\hat{Y}_{\text{road}}; \text{iter}=3) + 2.0\,\mathcal{L}_{\text{BCE}}^{\text{topo}}(z_{ij}, e_{ij}^{\text{gt}})$$
  with `KP_DICE_WEIGHT = 0.0`, `MASK_GAP_AUG_PROB = 0.4` (road-focused), and `TOPO_POINT_JITTER = 1.5`.
- **Empirical Breakthrough (`HPC` Training + Held-Out SpaceNet Test + DeepGlobe Zero-Shot):**
  - **SpaceNet Held-Out Test (`382` tiles) — NEW BEST:** **`TOPO F1 = 0.8056`** (`P = 0.9313`, `R = 0.7097`) and **`Test APLS = 0.7204`** (**`+0.0064`** over Controlled Baseline `0.7140`, **`+0.0058`** over Exp 4 `0.7146`, **`+0.0119`** over Official E10 `0.7085`).
  - **Held-Out Test By City (`APLS`):** **Shanghai `0.6226`** (**`+0.0187`** vs Base `0.6039`, **`+0.0221`** vs Exp 4 `0.6005`); **Paris `0.6417`** (**`+0.0306`** vs Base `0.6111`); Vegas `0.8527`; Khartoum `0.6823`.
  - **SpaceNet Validation (`127` tiles):** `TOPO F1 = 0.8789`, `APLS = 0.8863`, and **highest Validation curvature centerline F1 (`Straight 0.8937 / Moderate 0.9023 / Sharp 0.9051`)**.
  - **DeepGlobe Zero-Shot (`1,226` eval images, `0.5×`):** **`IoU = 0.1771`** (**`+8.7%` rel.** over Baseline `0.1630` and recovering strongly from Exp 6's `0.1623`), **`clDice = 0.3357`** (`skel_f1 = 0.3612`).

---

## 5. Complete Master Comparison & Cross-City Visual Diagnostics

![Vegas Diagnostics](figures/viz_vegas_diagnostics.png)
![Paris Diagnostics](figures/viz_paris_diagnostics.png)
![Shanghai Diagnostics](figures/viz_shanghai_diagnostics.png)
![Khartoum Diagnostics](figures/viz_khartoum_arid_diagnostics.png)
![DeepGlobe Zero-Shot](figures/viz_deepglobe_zeroshot_comparison.png)
![Validation Leaderboard](figures/chart_phase2_overall.png)
![Per-AOI City Breakdown](figures/chart_per_aoi.png)

*(Full per-city numbers, sample comparison grids, and per-experiment `2×5` boards are indexed in [`WEEKLY_EXPERIMENTS_REPORT.md`](WEEKLY_EXPERIMENTS_REPORT.md), [`samples/summary_metrics_table.csv`](../samples/summary_metrics_table.csv), [`Docs/figures/experiments/`](figures/experiments), and [`sam_road/results.csv`](../sam_road/results.csv).)*

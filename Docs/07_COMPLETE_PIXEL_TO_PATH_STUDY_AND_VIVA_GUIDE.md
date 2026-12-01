# Pixel to Path — Complete Research Story, Architecture Reasoning & Viva Mastery Guide

> **How to use this guide:** Nothing here is compressed or packed into dense paragraphs. Every stage is written with clear spacing, plain-English intuition, exact math and tensor mechanics, visual figures, verified metrics, and honest failure analyses—so you can explain *every decision*, answer *any follow-up*, and trace *why* each experiment happened in order.

---

## Quick Map of the Entire Project

Before diving into the details, look at the full causal arc of **Pixel to Path** (`SpaceNet 3` `1 m/px` road graph extraction + `DeepGlobe` zero-shot transfer):

```
Official SAM-Road e10 (80.11 F1 / 70.85 APLS on SpaceNet Test)
   │
   ▼
Phase 1: 1A–3A (Node Resampling) & 1B–3B (Curved Hermite Evidence)
   └─ Falsified on SpaceNet (~80.30 / 70.93), BUT lifted DeepGlobe IoU (0.1869)
      AND uncovered 3 silent engineering/metric bugs!
   │
   ▼
Engineering Audit Fix + Clean Controlled Baseline (0f2622ec656b: 80.48 Test F1 / 71.40 Test APLS)
   │
   ▼
Phase 2 Diagnostics (Exp 1 → Exp 6)
   ├─ Exp 1: PairScaleFusion s=4         → Proved fine endpoints help Vegas F1, gate shrank (0.50→0.17)
   ├─ Exp 2: +11px Wide Corridor         → Helped Shanghai wide roads, crashed Paris alleys (-4.13% F1)
   ├─ Exp 3: +Endpoint Polar Radar       → Paris jumped +4.79% Val F1, but hurt by keeping Exp 2 strip
   ├─ Exp 4: PairScale + Fine + ViT[5]   → Best Val F1 (0.8848), Test Paris (+3.75% F1), DG (+10.5% IoU)
   │                                       Revealed 12.6% GT edges have ZERO predicted nodes!
   ├─ Exp 5: RGB Skips + ViT[5,8]+clDice → Broke frozen mask recall wall (0.876), exposed KP Dice→NMS trap
   └─ Exp 6: Drop KP Dice+Shadow+Focal   → Record Precision (0.9644), over-darkening hurt Recall & DG
   │
   ▼
Phase 3 Final Architecture Design (Model 1 & Model 2)
   ├─ Model 2 (AsymmetricRoadDecoderHead) → Decouples road skips/clDice from keypoints (DETACH_ROAD_BASE=True)
   │                                        Best Held-Out Test: 0.8056 F1 / 0.7204 APLS (+3.06% Paris, +1.87% Shanghai)
   └─ Model 1 (BridgeClosureNet Stage-4)  → Tested post-hoc dead-end stitching; 95.2% pairs are parallel streets,
                                            so honest validation gate chose tau=1.01 (+0 edges).
```

---

## Part 1 — The Problem From First Principles (`Pixel` → `Path`)

### 1.1 Why Road Graph Extraction Is Harder Than Pixel Segmentation

If you train a standard segmentation U-Net on satellite images, you get a black-and-white probability mask (`IoU`, `Dice`). That looks fine visually, **but a GPS navigation engine cannot route cars on pixels**.

A navigation engine needs a topological graph $G = (V, E)$:

* **Vertices $V$:** Physical coordinates $(x, y)$ representing intersections, corners, dead ends, and intermediate curve waypoints.
* **Edges $E$:** Verified navigable road segments connecting pairs $(u, v) \in V \times V$.

**The "4-Pixel Bridge" Failure:**  
Suppose a tree shadow or dark overpass hides just `4 pixels` (`4 meters`) across a canal bridge:

* **Pixel IoU barely notices:** Missing `4` out of `10,000` road pixels changes IoU by `-0.04%`.
* **Graph Routing (`APLS`) collapses:** A whole neighborhood splits into two disconnected graph islands. Shortest-path driving distance shoots toward infinity, dropping that tile's APLS score by `0.24 – 0.33` in one shot.

Conversely, adding just **one false shortcut** between two parallel streets (separated by a `5 m` median) looks tiny in pixel space, yet illegally teleports cars through buildings and destroys routing accuracy.

---

### 1.2 How Baseline `SAM-Road++` (`SAMRoadplus`) Works

Our baseline architecture lives in [`sam_road/model_roadplus.py`](../sam_road/model_roadplus.py) and [`sam_road/graph_extraction.py`](../sam_road/graph_extraction.py).

![Baseline SAM-Road++ Architecture](figures/arch_baseline.png)

Walk through the 4 stages on a **`256 × 256` RGB satellite patch** (`1.0 meter / pixel`):

#### Stage 1 — Visual Backbone: `SAM ViT-B` Image Encoder

* Cuts the `256 × 256 × 3` patch into `16 × 16` pixel tokens.
* Outputs a spatial feature grid of shape **`(B, 256, 16, 16)`** — stride `16` (`1 token = 16 m × 16 m`).
* **Strength:** Meta's Segment Anything (`SA-1B`) pretraining gives strong road/building/foliage semantics across unseen geographies.
* **Fundamental Weakness:** Any narrow two-lane alley (`2–5 m` wide) sits inside a single `16 × 16 m` token alongside roofs, cars, and trees—**blurring fine spatial boundaries**.

#### Stage 2 — Upsampling Decoder: `map_decoder`

Four bilinear/transposed convolution stages (`16 → 32 → 64 → 128 → 256`) decode `(B, 256, 16, 16)` back to `(B, 2, 256, 256)`:

* **Channel 0 — Keypoint Heatmap $S_{\text{kp}}$:** Supervised with Binary Cross-Entropy (BCE) against intersections (degree $\ge 3$), dead ends (degree $= 1$), and sharp turns.
* **Channel 1 — Road Heatmap $S_{\text{road}}$:** Supervised with BCE against the `3 px`-thick dilated rasterized road centerlines.

#### Stage 3 — Vertex Extraction: `Priority NMS`

Before any edge can exist, `extract_graph_points()` converts the two continuous heatmaps into discrete nodes $V$:

1. **VIP Keypoints first:** Keep pixels with $S_{\text{kp}} > 0.195$ after circular Non-Maximum Suppression of radius **`ITSC_NMS_RADIUS = 8 px`**. Assign them **VIP Priority Score = `1.0`**.
2. **Road Continuation Dots second:** Keep pixels with $S_{\text{road}} > 0.341$, append them *behind* the keypoints, and run joint NMS with radius **`ROAD_NMS_RADIUS = 16 px`**.

> **Crucial Coupling Rule (Remember This for Exp 5!):**  
> Because keypoints get artificial Priority `1.0`, every surviving keypoint **erases any regular road dot within `16 px`**. If your keypoint heatmap becomes noisy or blurry (`KP Precision` drops), fake keypoint blips act like bullies—suppressing clean continuation dots along real roads!

#### Stage 4 — Edge Classification: `TopoNetPlus`

For every candidate vertex $u \in V$, gather up to **`max_nbr = 16`** nearest neighbors $v$ within **`NEIGHBOR_RADIUS = 64 px`**. Build a pair feature vector for $(u, v)$ from three sources:

1. **Node Appearance (`2 × 256 = 512` dims):** Bilinearly sample the final ViT feature map (`B, 256, 16, 16`) at endpoints $u$ and $v$.
2. **Relative Geometry (`2` dims):** Normalized vector $\left(\frac{\Delta x}{64}, \frac{\Delta y}{64}\right)$.
3. **Extended-Line Evidence (`150` dims):** `vectorized_extendline()` extends the segment from $u$ to $v$ by **`extend_length = 8 px`** at both ends and samples `150` equally spaced pixel values from the predicted **Road Mask** $S_{\text{road}}$ along that straight line.

*(Note: After projecting the node pair and relative geometry into `128` hidden dims (`[128, 258] -> [128, 408]` with `150` corridor samples or exact `topo_net.pair_proj` dimensions in the baseline), a **`3-layer Transformer Encoder`** attends across up to `16` neighbors around $u$ simultaneously so intersecting streets compete and disambiguate jointly.)*

Edges with predicted probability $p(u, v) > \mathbf{0.705}$ (`TOPO_THRESHOLD`) become the final graph $G = (V, E)$.

---

### 1.3 How We Measure Performance Without Fooling Ourselves

Never judge a road graph model by one single number. Every metric catches a different failure mode:

| Metric | What It Actually Checks | Blind Spot If Used Alone |
| :--- | :--- | :--- |
| **TOPO Precision / Recall / F1** | Walks random small subgraphs from matched seed points in GT and Prediction (`300 m` radius). Precision = fraction of predicted holes/branches that are real; Recall = fraction of real branches covered. | Checks *local intersection geometry*, not long-distance routing across an entire tile. |
| **APLS (Average Path Length Similarity)** | Native Go binary (`apls_eval`). Picks shortest driving paths between control nodes across the whole tile in GT vs Prediction and compares travel lengths. Score $= 1 - \text{mean relative path error}$. | Extremely harsh on tiny broken bridges; less sensitive to small duplicate stubs if main trunk stays intact. |
| **Road IoU & Keypoint IoU** | Pixel-level intersection-over-union of the raw decoder heatmaps *before* NMS or TopoNet runs. | Tells us whether pixels even exist upstream of Priority NMS (`0.6699` vs `0.5472`). |
| **Missing-Node Rate (`< 12 px`)** | Percentage of true GT edges whose endpoints do not even have a predicted NMS node within `12 pixels`. | Proves the hard ceiling on `TopoNet`: you cannot connect a dot that was never placed! |
| **Broken Bridges vs. Total Components** | Edges where endpoints *do* exist in $V$, yet TopoNet rejected the edge; plus total disconnected graph sub-islands. | Directly isolates `TopoNet` mistakes from vertex-placement mistakes. |
| **Curvature F1 (`Straight / Moderate / Sharp`)** | Centerline skeleton recall stratified by local skeleton tangent turning angle. | Shows whether gains come from straight grids (`Vegas`) or tight bends (`Paris`). |
| **DeepGlobe Zero-Shot (`IoU / clDice`)** | `1,226` rural/highway images downsampled `0.5×` (`0.5 m/px → 1.0 m/px`) with **zero retraining**. Checks domain transfer via IoU and **clDice** (Centerline Dice, topology-weighted thin-line overlap). | SpaceNet GT is vectorized centerlines while DeepGlobe GT is thick segmentation masks (pseudo-junctions on DeepGlobe are explicitly labeled noisy). |

---

## Part 2 — Datasets, Baselines & Engineering Audits

### 2.1 SpaceNet 3 Cities (`1 m/px`, `400 × 400 m` Tiles)

Our SpaceNet 3 partition (`data_split.json`) holds **`2,549`** labeled tiles: **`2,040` Train**, **`127` Validation**, **`382` Held-Out Test** (plus `928` unlabeled test images kept quarantined). Look at the **city distribution shift** between Validation and Test—this directly explains why scores drop from Validation to Test:

| City (`AOI`) | Urban Morphology | Val Tiles (`127`) | Test Tiles (`382`) | Primary Failure Mode |
| :--- | :--- | :---: | :---: | :--- |
| **`AOI_2_Vegas`** | Wide sunny suburban & highway grids | `54` (`42.5%`) | `142` (`37.2%`) | High baseline ceiling; occlusion under sparse backyard trees |
| **`AOI_3_Paris`** | Dense, narrow, crooked historic alleys | `12` (`9.4%`) | `42` (`11.0%`) | Adjacent narrow streets blur inside `16×16 m` ViT patches & bleed across wide strips |
| **`AOI_4_Shanghai`** | Dense towers, shadows, water canals, overpasses | `43` (`33.9%`) | `154` (`40.3%`) | Heavy building/tree shadows snapping bridges (`-0.25` to `-0.33` APLS drops) |
| **`AOI_5_Khartoum`** | Arid sand-colored roads, unpaved tracks | `18` (`14.2%`) | `44` (`11.5%`) | Extremely low pavement-vs-soil contrast |

> **Why Validation (`0.8803`) Drops to Test (`0.8048`) Across ALL Models:**  
> (1) Test contains substantially **more hard Shanghai (`40.3%` vs `33.9%`) and fewer easy Vegas (`37.2%` vs `42.5%`) tiles**.  
> (2) Fixed validation cutoffs (`0.195 / 0.341 / 0.705`) suffer a calibration shift on unseen Test masks (`Road IoU` falls from `0.6705` on Val to `0.5472` on Test across all 4 cities).

---

### 2.2 Setting an Honest Baseline Target (Avoiding Published-Weight Confusion)

If you read the `SAM-Road++` paper, you will see three benchmark numbers reported by the original authors:

| Benchmark Anchor | Training Setup / Weights | Test TOPO F1 | Test APLS | Our Access? |
| :--- | :--- | :---: | :---: | :---: |
| *Published `SAM-Road` (CVPRW 2024)* | Official ViT-B 256 SpaceNet | `0.8052` | `0.7164` | Yes — starts from `e10.ckpt` |
| *Published `SAM-Road++` (30 ep SpaceNet)* | Full resampling + ExtLine, 30 epochs | `0.8157` | `0.7344` | **No** official `++` weights released |
| *Published `SAM-Road++` (+ Global-Scale)* | Pretrained on massive external Global-Scale roads | `0.8207` | `0.7435` | **No** Global-Scale dataset/weights |
| **Official Checkpoint (`e10.ckpt`)** | Loaded untouched `spacenet_vitb_256_e10.ckpt` | **`0.8011`** | **`0.7085`** | Exact starting weight for our runs |
| **Controlled Baseline (`0f2622ec656b`)** | `SAMRoadplus`, `RESAMPLE_MODE=none`, `5 ep` (`6,615` steps), `seed=42` | **`0.8048`** | **`0.7140`** | **True apple-to-apple reference** |

Because we start every `5-epoch` fine-tune from `spacenet_vitb_256_e10.ckpt` (`80.11 / 70.85`) without Global-Scale pretraining, our controlled baseline (`0f2622ec656b`) sits cleanly at **`0.8048` F1 / `0.7140` APLS**—matching published `SAM-Road` (`80.52 / 71.64`). Every architectural comparison in Phase 2 and Phase 3 uses **`0f2622ec656b`** as the exact controlled baseline under identical compute budget (`5 epochs`, `seed=42`, `fp16`).

---

### 2.3 The Three Silent Engineering Bugs Caught After Phase 1

Between Phase 1 and Phase 2, a rigorous code & pipeline audit caught three critical bugs that would otherwise invalidate any research claim:

1. **Silent Weight Reset on `map_decoder.7` (`2 → 4` Channels):**  
   In Phase 1-B, adding 2 orientation tangent channels changed the final decoder conv layer (`map_decoder.7`) from `2` output channels to `4`. PyTorch warm-start loaded shape `[2, C, k, k]` into `[4, C, k, k]`—**causing a shape mismatch that silently dropped pretrained Keypoint & Road decoder weights back to random initialization!**  
   *Fix:* Explicit weight slicing: copy `ckpt['map_decoder.7.weight'][:2]` and `[:2]` biases into channels `0..1`, and **zero-initialize** channels `2..3`. Whenever Phase 2 expands `pair_proj` (`[128, 258] → [128, 408]`), we do the exact same surgical slice-copy + zero-init so Step 0 forward passes are mathematically identical to the baseline.

2. **Lightning's `val_topo_f1 = 0.982` Mirage:**  
   During training, PyTorch Lightning logs `val_topo_f1 ~ 0.982`, which looks near-perfect. Auditing [`model_roadplus.py`](../sam_road/model_roadplus.py) showed why: **it only scored TopoNet on clean ground-truth vertex pairs**—bypassing heatmap quality, Priority NMS placement errors, and missing dots!  
   *Fix:* Built direct **`--split validation`** end-to-end graph inference across all **127 validation tiles** using the exact SpaceNet TOPO and Go APLS binaries (`spacenet_val_*`). All Phase 2 model decisions used real `--split validation` graphs while keeping the **382 Test tiles strictly locked**.

3. **`--fast_dev_run` Promotion Guard + Host RAM & HPC Pipeline:**  
   - Added a strict guard in `promote_screen_configs.py` so sanity test runs never overwrite real benchmark entries in `results.csv`.
   - Replaced slow `rtree` spatial index rebuilds in [`dataset.py`](../sam_road/dataset.py) with vectorized NumPy / `DATA_WORKER_NUM=0`, cutting peak host RAM from **`4.5 GB` (OOM-prone) down to `2.1 GB`**.
   - Built an automated Plaksha HPC Slurm pipeline copying cached SpaceNet patches to local node `/scratch` NVMe (`2.0 hours / 5 epochs` on `NVIDIA RTX PRO 6000` 24 GB MIG vs ~8+ hours on laptop RTX 4050).

---

## Part 3 — Phase 1: Candidate Resampling (`1A–3A`) & Curved Hermite (`1B–3B`)

Phase 1 tested two intuitive ideas before touching the visual encoder. **Both ideas were cleanly falsified on SpaceNet—and those failures directly pointed to Phase 2.**

### 3.1 Phase 1-A: On-Policy Node Resampling (`1A → 2A → 3A`)

![Phase 1-A Visual Summary](figures/phase1_2slides/slide1_phase1a_node_resampling.png)

#### Core Intuition (The Train-vs-Test Mismatch Hypothesis)

During **training**, `dataset.py` feeds TopoNet vertex coordinates sampled near crisp **ground-truth skeleton nodes**.  
During **testing**, there is no ground truth—so `extract_graph_points()` runs **Priority NMS** on noisy model heatmaps. Could bridging this *coordinate jitter & false-positive exposure gap* boost graph F1?

We tested three escalating interventions in [`extensions/on_policy_nodes.py`](../extensions/on_policy_nodes.py):

1. **1A (`screen_a1_softmax`) — Softmax Exploration Sampling:**  
   Instead of snapping training nodes deterministically to the local maximum (`argmax`), sample an offset $(\Delta x, \Delta y)$ in a $r=2\text{ px}$ neighborhood using temperature-scaled softmax over predicted scores:
   $$P(\Delta x, \Delta y) = \frac{\exp(S(x+\Delta x, y+\Delta y) / T)}{\sum_{(\delta x, \delta y)} \exp(S(x+\delta x, y+\delta y) / T)}$$
   *What happened & Why it failed:* Adding stochastic coordinate jitter blurred clean positive examples while leaving real missing-road gaps untouched.

2. **2A (`screen_a2_sources`, `screen_a2_false_positives`) — Symmetric Source Jitter + Off-Road FP Injection:**  
   Resampled *both* source and target endpoints symmetrically, AND injected $K=4$ off-road false-positive dots per patch from low-confidence background ($S_{\text{road}} < 0.1$) with strict negative edge labels $y=0$.  
   *What happened & Why it failed:* Off-road dots with $S_{\text{road}} < 0.1$ are trivially obvious background pixels (`grass`, `desert`)—TopoNet already rejects them via `vectorized_extendline` sampling zeros! It failed to mimic true *hard* false positives near parallel curbs or rooftops.

3. **3A (`screen_a3_nms_gt`) — Full On-Policy Inference NMS + Dijkstra Snapping:**  
   During training, detach the predicted heatmaps, run the exact **inference Priority NMS extractor**, snap surviving predicted dots to the ground-truth graph within $\tau = 8\text{ px}$ via spatial KDTree, and label edges $y \in \{1, 0, -1\}$ via graph-geodesic vs Euclidean shortest-path ratio:
   $$y = \begin{cases} 1 & \text{if } D_{\text{graph}}(u_{\text{snap}}, v_{\text{snap}}) \le 1.25 \cdot D_{\text{euclid}}(u, v) + 2\text{ px} \\ 0 & \text{if unreachable or } D_{\text{graph}} > 1.25 \cdot D_{\text{euclid}} + 2\text{ px} \\ -1 & \text{ambiguous boundary (masked from BCE loss)} \end{cases}$$
   *What happened & Why it failed:* Early in fine-tuning, predicted heatmaps fluctuate rapidly. Changing the training node distribution on every step injected noisy snapping and ambiguous masked pairs instead of stabilizing TopoNet.

---

### 3.2 Why We Pivoted to 1-B, and What `1B → 2B → 3B` Found

![Why 1B and Phase 1-B Visual Summary](figures/phase1_2slides/slide2_why1b_and_phase1b_curved.png)

#### Why Move From Endpoints (`1A`) to Curve Geometry (`1B`)?

Phase 1-A proved that `TopoNetPlus` was **already robust to minor endpoint jitter**. Even with exact Priority NMS nodes in `3A`, the underlying flaw remained untouched:

> `vectorized_extendline` draws a **rigid straight ruler** between node $A$ and node $B$. On curved highway off-ramps, roundabouts, and bending Paris lanes, a straight chord cuts **off the road across grass or buildings**, feeding `0.0` road probability into TopoNet even when a curved street truly exists!

#### What We Built (`1B → 2B → 3B`)

* **1B (`screen_a0b1`, full run `full_best_1` / `7ab6d33a10fb`) — Orientation Head + Cubic Hermite Spline Evidence:**  
  Expanded `map_decoder` (`2 → 4` channels) to predict a continuous unit tangent field $(\cos \theta, \sin \theta)$, supervised with cosine loss on road centerlines:
  $$\mathcal{L}_{\text{orientation}} = \frac{1}{|M_{\text{road}}|} \sum_{p \in M_{\text{road}}} \left(1 - \cos(\mathbf{t}_{\text{pred}}(p), \mathbf{t}_{\text{gt}}(p))\right)$$
  Then replaced the straight chord with a **Cubic Hermite Spline** parameterized by $t \in [0, 1]$ using the endpoint coordinates $P_0, P_1$ and predicted tangents $\mathbf{m}_0, \mathbf{m}_1$:
  $$\mathbf{P}(t) = (2t^3 - 3t^2 + 1)P_0 + (t^3 - 2t^2 + t)\mathbf{m}_0 + (-2t^3 + 3t^2)P_1 + (t^3 - t^2)\mathbf{m}_1$$
  Sampling `150` corridor points along $\mathbf{P}(t)$ lets the detector follow curves faithfully.

* **2B (`screen_a1b1`) & 3B (3-Seed `2×2` Factorial `a0b0 / a1b0 / a0b1 / a1b1`, seeds `42, 43, 44`):**  
  Tested whether combining On-Policy Resampling (`A1`) + Curved Hermite (`B1`) produced synergy across 3 random seeds before promoting `full_best_1` (`7ab6d33a10fb`) to 5-epoch evaluation.

#### Verified Outcome of Phase 1 (`full_best_1` `7ab6d33a10fb` vs Controlled Baseline `0f2622ec656b`)

| Model | Test TOPO F1 | Test TOPO P | Test TOPO R | Test APLS | Test Sharp-Bend F1 | DeepGlobe Zero-Shot IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Controlled Baseline (`0f2622ec656b`) | **`0.8048`** | `0.9267` | **`0.7112`** | **`0.7140`** | `0.8374` | `0.1630` |
| **Phase 1 Curved (`7ab6d33a10fb`, pre-fix)** | `0.8030` | **`0.9331`** | `0.7048` | `0.7093` | **`0.8376`** | **`0.1869`** (`+14.7%` rel.) |

**Why Phase 1 Didn't Win Aggregate SpaceNet:**

1. Most SpaceNet urban roads (`Vegas`, `Shanghai`, `Khartoum`) are piecewise linear grids where `16 px` spacing (`ROAD_NMS_RADIUS = 16`) is already short enough for straight chords to stay on pavement.
2. When noisy tangent predictions bowed slightly outward on dense grids, precision rose (`0.9331`) at the cost of recall (`0.7048`).
3. Pre-audit `map_decoder.7` weight reset (`2 → 4` channels) handicapped road probability calibration.
4. Crucially, the orientation auxiliary loss forced the decoder to learn smoother directional continuity—**boosting DeepGlobe Zero-Shot IoU from `0.1630 → 0.1869`** and sharp curves slightly (`0.8376`)!

**Phase 1 Conclusion:**  
Stopping heuristic endpoint resampling and curved sampling on `RoadMask` led to one clear question for **Phase 2**:  
*What if the bottleneck isn't how we draw lines between two points, but that the ViT `16 m/px` feature map itself is blind to narrow alleys and shadowed bridges?*

---

## Part 4 — Phase 2 (`Exp 1 → Exp 6`): Multi-Scale Features, Spatial Context & Loss Geometry

### 4.1 Where Every Phase 2 & Model 2 Novelty Plugs Into Baseline `SAM-Road++`

Before examining each experiment individually, study this master architectural map showing the **exact insertion points** of every Phase 2 and Phase 3 module inside the baseline pipeline:

![Phase 2 Novelties Inside Baseline Architecture](figures/phase2_overview/phase2_novelties_in_baseline.png)

Notice there are only **three architectural zones** where modifications happen:

1. **Zone A — Feature Encoder & Skips (`Exp 4`, `Exp 5`, `Model 2`):** Tapping `ViT Block 5` / `ViT Block 8` intermediate layers (`256×256` tokens before deep semantic pooling washes out thin roads) and `HighResStemSkip` (raw RGB conv stem at strides `/1, /2, /4`).
2. **Zone B — Road & Keypoint Map Decoder (`Exp 5`, `Exp 6`, `Model 2`):** Adding `FineSpatial` / RGB skips into road mask decoding + changing pixel/skeleton losses (`Soft-clDice`, `RoadGap`, `Keypoint Dice` vs `Pure CE`), plus `Model 2`'s **`DETACH_ROAD_BASE = True`** stop-gradient barrier.
3. **Zone C — Pairwise Edge Evidence in `TopoNetPlus` (`Exp 1`, `Exp 2`, `Exp 3`, `Model 2`) + Stage-4 Post-Processing (`Model 1`):** Feeding stride-4 fine endpoint features (`PairScaleFusion`), wide strips (`MultiWidthCorridor`), `EndpointLocalContext` polar radar, and `Focal` topology loss.

---

### 4.2 Phase 2 Validation Leaderboard & Diagnostic Charts (`127` Tiles)

All Phase 2 and Phase 3 models share the exact same **zero-init residual warm start** from `spacenet_vitb_256_e10.ckpt`, `seed=42`, `precision=16`, and untouched `--split validation` evaluation.

| Experiment | Modules / Changes Active | Steps | Val F1 | Val P | Val R | Val APLS | Road IoU (`P / R`) | KP IoU (`P / R`) | Missing Nodes (`<12px`) | Broken Bridges | Comps |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`0f2622ec`)** | Clean `SAMRoadplus` (`RESAMPLE=none`) | `6,615` | `0.8803` | `0.9573` | `0.8148` | **`0.8936`** | **`0.6699`** (`0.747 / 0.867`) | `0.2781` (`0.455 / 0.417`) | `1,081` (`12.6%`) | **`78`** | `465` |
| **Exp 1 (`b5f7e7fc`)** | + `PairScaleFusion` (`s=4` endpoints) | `6,615` | `0.8839` | `0.9587` | `0.8200` | `0.8871` | `0.6692` (`0.746 / 0.867`) | **`0.2787`** (`0.459 / 0.415`) | `1,093` (`12.7%`) | `103` | `469` |
| **Exp 2 (`05c11a79`)** | Exp 1 + `MultiWidthCorridor` (`±5.5px`) | `6,615` | `0.8825` | `0.9576` | `0.8184` | `0.8795` | `0.6690` (`0.746 / 0.867`) | `0.2784` (`0.456 / 0.417`) | **`1,038`** (`12.1%`) | `95` | `464` |
| **Exp 3 (`0ddc3c14`)** | Exp 2 + `EndpointLocalContext` (Radar) | `6,615` | `0.8786` | `0.9594` | `0.8103` | `0.8843` | `0.6685` (`0.745 / 0.868`) | `0.2780` (`0.461 / 0.412`) | `1,098` (`12.8%`) | `81` | `479` |
| **Exp 4 (`93aafa0e`)** | `Exp 1` + `FineSpatial` + `ViTMid blk 5` | `6,615` | **`0.8848`** | `0.9572` | **`0.8225`** | `0.8885` | `0.6685` (`0.747 / 0.865`) | `0.2786` (`0.452 / 0.421`) | `1,039` (`12.1%`) | `113` | `477` |
| **Exp 5 (`876a8a5e`)** | `HighResStem` + `ViT[5,8]` + `clDice` + `KPDice` | **`2,646` (ep 1)** | `0.8768` | `0.9579` | `0.8084` | `0.8814` | `0.6685` (`0.738` / **`0.876`**) | `0.2756` (`0.408` / **`0.459`**) | `1,109` (`12.9%`) | `88` | `456` |
| **Exp 6 (`3f4db2e4`)** | Drop KP Dice + `Shadow(50–80%)` + `Gap` + `Focal` | `6,615` | `0.8751` | **`0.9644`** | `0.8008` | `0.8739` | `0.6582` (`0.733 / 0.866`) | `0.2628` (`0.430 / 0.403`) | `1,185` (`13.8%`) | `157` | `537` |
| **Exp 6 Cal (`0.55/0.28`)** | Post-hoc threshold tuning on Exp 6 *(non-comp.)* | Post-proc | `0.8798` | `0.9472` | `0.8213` | `0.8853` | `0.6447` (`0.697` / **`0.895`**) | `0.2628` (`0.430 / 0.403`) | `1,078` (`12.5%`) | **`68`** | `440` |
| **Model 2 (`b28b2d36`)** | `AsymmetricRoadDecoderHead` (`DETACH_ROAD_BASE`) + Radar | `6,615` | `0.8789` | `0.9617` | `0.8092` | `0.8863` | — | — | — | — | — |
| **Model 1 on M2 (`tau=1.01`)** | `BridgeClosureNet` Stage-4 *(honest gate: `+0` edges)* | Post-proc | `0.8789` | `0.9616` | `0.8093` | `0.8872` | — | — | — | — | — |

#### Per-City Validation Breakdown (`TOPO F1 / APLS` across Baseline → Exp 6 Cal)

| AOI (`Val Tiles`) | Urban Regime | Baseline (`0f2622ec`) | Exp 1 (`b5f7e7fc`) | Exp 2 (`05c11a79`) | Exp 3 (`0ddc3c14`) | Exp 4 (`93aafa0e`) | Exp 5 (`876a8a5e`, ep=1) | Exp 6 (`3f4db2e4`) | Exp 6 Cal (`0.55/0.28`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AOI_2_Vegas` (`54`)** | Wide sunny grids | `0.9075 / 0.9231` | **`0.9165`** `/ 0.9280` | `0.9155 / 0.9252` | `0.9136 / 0.9282` | `0.9036 / 0.9294` | `0.9059 / 0.9209` | `0.8934 / 0.9175` | `0.9048 /` **`0.9339`** |
| **`AOI_3_Paris` (`12`)** | Narrow alleys | `0.7584 / 0.9120` | `0.7397 / 0.9152` | `0.7171 / 0.8632` | **`0.8063`** `/ 0.9106` | `0.7322 / 0.9174` | `0.7583 /` **`0.9196`** | `0.7202 / 0.9149` | `0.7157 / 0.8867` |
| **`AOI_4_Shanghai` (`43`)** | Shadows / bridges | `0.8584 /` **`0.8661`** | `0.8624 / 0.8595` | **`0.8644`** `/ 0.8469` | `0.8546 / 0.8435` | `0.8623 / 0.8564` | `0.8540 / 0.8560` | `0.8517 / 0.8432` | `0.8544 / 0.8518` |
| **`AOI_5_Khartoum` (`18`)** | Arid low contrast | `0.8341 /` **`0.8631`** | `0.8345 / 0.8184` | **`0.8379`** `/ 0.8324` | `0.8286 / 0.8397` | `0.8333 / 0.8330` | `0.8245 / 0.8067` | `0.8302 / 0.8005` | `0.8263 / 0.8254` |

> **Diagnostic Plots Below (`Baseline → Exp 5`):**  
> These four generated charts visualize the quantitative diagnostic patterns observed across **Baseline through Exp 5 (`ep=1`)**. See the leaderboard tables above and Part 5 below for the subsequent **Exp 6, Model 2, and Model 1** results.

![Phase 2 Overall Comparison (Baseline to Exp 5)](figures/chart_phase2_overall.png)

![Phase 2 Per-City AOI Comparison (Baseline to Exp 5)](figures/chart_per_aoi.png)

![Mask Recall vs Keypoint Precision & Curvature F1 (Baseline to Exp 5)](figures/chart_masks_curv.png)

![Structural Graph Bottlenecks: Missing Nodes & Broken Bridges (Baseline to Exp 5)](figures/chart_bottlenecks.png)

---

### 4.3 Step-by-Step Experiment Deep Dive (`Exp 1 → Exp 6`)

#### Experiment 1 (`b5f7e7fc7acd`) — `PairScaleFusion`: Fine Stride-4 Endpoint Features

![Exp 1 Architecture: PairScaleFusion](figures/arch_exp1_pair_scale.png)

* **Diagnostic Trigger:**  
  `TopoNetPlus` samples endpoint appearance exclusively from the coarse **`16 × 16` ViT token map** (`16 m/px`). Two parallel service lanes or small alleys `8 meters` apart collapse into the same coarse feature pixel.

* **What We Changed:**  
  Extracted an intermediate feature tensor directly from `map_decoder` at **`stride 4`** (`64 × 64` spatial grid, `4 m/px`, `32 channels`). Sampled $(u, v)$ endpoints from both coarse ViT (`16 m/px`) and fine decoder (`4 m/px`), projecting and fusing via a learned sigmoid gate initialized at **`0.50`**:
  $$h_{\text{pair}} = \sigma(g) \cdot h_{\text{fine}}(u, v) + (1 - \sigma(g)) \cdot h_{\text{coarse}}(u, v)$$
  with the fine projection output layer **zero-initialized** so Epoch 0 starts identically to Baseline.

* **Observed Results:**  
  Val TOPO F1 rose (`0.8803 → 0.8839`), driven strongly by **`Vegas` F1 (`0.9075 → 0.9165`, `+0.0090`)**, while Val APLS dipped (`0.8936 → 0.8871`, `-0.0065`) and Broken Bridges rose (`78 → 103`).

* **Why It Partially Stalled:**  
  1. During training, Lightning's easy GT pairs already saturated loss near `0.982`, leaving weak gradient signal—the learned fusion gate **`scale_gate` actively shrank from `0.50 → 0.17`**.
  2. Fixing endpoint pixels does **nothing** for the `150` points sampled *between* $u$ and $v$.

---

#### Experiment 2 (`05c11a79e59a`) — `MultiWidthCorridor`: Widening the Mid-Edge Strip to `±5.5 px`

![Exp 2 Architecture: MultiWidthCorridor](figures/arch_exp2_corridor.png)

* **Diagnostic Trigger:**  
  `vectorized_extendline` walks a razor-thin `1 px` line between endpoints. On wide multi-lane avenues or slightly off-center NMS vertices, a `1 px` needle can graze a median or tree shadow and report `0` road probability.

* **What We Changed:**  
  Stacked a **multi-width normal-offset corridor** onto Exp 1: besides the centerline line, sample parallel lines offset perpendicularly across **`±5.5 px`** (`11 pixels` wide total) along `RoadMask`.

* **Observed Results:**  
  Best Val **`Shanghai` F1 (`0.8644`)** and **`Khartoum` F1 (`0.8379`)**, and dropped Missing-Node rate slightly (`1,081 → 1,038`), **BUT crushed `Paris` F1 (`0.7584 → 0.7171`, `-0.0413`) and global Val APLS (`0.8936 → 0.8795`)**.

* **Why It Failed (City-Regime Conflict Proven on `Paris_24`):**  
  Look directly at `AOI_3_Paris_24` below—the single clearest qualitative smoking gun in our project:

![Paris_24 Corridor Bleed vs Endpoint Radar Recovery](figures/viz_paris24_corridor_vs_radar.png)

An `11-meter` wide sampling corridor works great on `25-meter` Shanghai highways. In compact historic European grids like Paris, neighboring parallel alleys sit closer than `8 meters`. The `±5.5 px` strip **bleeds straight across buildings into adjacent parallel alleys**, causing `Paris_24` tile APLS to crash from **`0.798 → 0.496` (`-0.302`)**!

---

#### Experiment 3 (`0ddc3c144c86`) — `EndpointLocalContext`: Directional Polar Radar Rings

![Exp 3 Architecture: EndpointLocalContext](figures/arch_exp3_endpoint_radar.png)

* **Diagnostic Trigger:**  
  Exp 2 proved we **cannot widen the whole middle corridor** because neighboring alleys sit parallel along the mid-span. The ambiguity lives right at the **junction approach zone** (`8–12 px` around endpoints).

* **What We Changed:**  
  Added local polar radar sampling around *each* endpoint ($u$ and $v$): concentric radii with directional angular bins rotated cleanly into the candidate edge coordinate frame (testing right-branch vs straight-through vs T-turn geometry without stretching far laterally in the mid-span).

* **Observed Results:**  
  * **Biggest single-city validation jump of Phase 2:** `Paris` TOPO F1 soared from Exp 2's **`0.7171` → `0.8063`** (`+0.0479` above Baseline `0.7584`!), and `Paris_24` APLS recovered cleanly from `0.496 → 0.814`.
  * **Wait—why did overall Val F1 still sit at `0.8786` (Precision `0.9594`, Recall `0.8103`)?**  
    Because Exp 3 was **stacked on top of Exp 2's `±5.5 px` corridor** (`A = PairScale + MultiWidthCorridor + EndpointRadar`). Shanghai and Khartoum APLS stayed dragged down by Exp 2's wide strip (`0.8435` and `0.8397`), masking the clean Paris gain!

* **Key Lesson:**  
  Keep `EndpointLocalContext` polar radar, and **drop `MultiWidthCorridor` completely**.

---

#### Experiment 4 (`93aafa0ec98e`) — `FineSpatial` + Mid-Layer `ViT Block 5` Into TopoNet

![Exp 4 Architecture: Mid-Layer ViT Block 5](figures/arch_exp4_vit_mid.png)

* **Diagnostic Trigger:**  
  Even with fine decoder features at `stride 4` (Exp 1) and polar radar (Exp 3), `map_decoder` can only reconstruct details that survived the **final `ViT Block 11`** global self-attention. In `ViT-B`, deep blocks (`9–11`) pool global scene context (`"this whole patch is residential suburbs"`), erasing crisp geometric edges present in **middle transformer blocks**.

* **What We Changed:**  
  Dropped Exp 2's wide corridor. Kept `PairScaleFusion` (`s=4`), added multi-level `FineSpatial` features (`s=4, s=8`), and hooked an adapter directly onto **`ViT Block 5`** (`vit_mid_adapter`, residual norm grew smoothly to `3.66`)—feeding richer local appearance directly into **`TopoNetPlus`**, **without modifying the pixel mask decoder yet**.

* **Observed Results:**  
  * **Highest Validation TOPO F1 (`0.8848`, `+0.0045` vs Baseline) and Validation TOPO Recall (`0.8225`, `+0.0077`)**, with Vegas Val APLS rising (`0.9231 → 0.9294`).
  * **Held-Out Test (`382` tiles):** Aggregate parity (`0.8036` F1 / `0.7146` APLS vs Baseline `0.8048 / 0.7140`), **HOWEVER unseen Test `Paris` jumped `+0.0375` F1 (`0.6905 → 0.7280`) and `+0.0261` APLS (`0.6111 → 0.6372`)**, and **DeepGlobe Zero-Shot jumped `+10.5%` relative IoU (`0.1630 → 0.1801`) and `clDice` (`0.3181 → 0.3471`)**!

* **Why Aggregate APLS Still Stayed Near Baseline (The Structural Glass Ceiling):**  
  Look closely at the **bottleneck audit** (`chart_bottlenecks.png`) and `AOI_4_Shanghai_485` below:

  1. **The `12.1% – 13.8%` Missing-Node Ceiling:** Because `ViT Block 5` bypassed the **mask decoder (`map_decoder`)**, **`Road IoU` stayed completely frozen at `0.6685` (`~0.6699`)** and `1,039` ground-truth edges (`12.1%`) still had **zero predicted candidate dots within `12 px`**. If `extract_graph_points()` never places a vertex, `TopoNet` has nothing to connect!
  2. **The Shadow-Bridge Fragility (`Shanghai_485`):** Look at Exp 4's heatmap on `Shanghai_485` below: one faint shadow dip weakens the road mask score at a canal crossing, snapping 1 bridge and dropping that single tile from `0.939 → 0.697` APLS (`-0.242`), even while Exp 4 draws cleaner streets elsewhere!

![Shanghai_485 Shadow-Cut Bridge Diagnostic](figures/viz_shanghai485_bridge_cut.png)

---

#### Experiment 5 (`876a8a5e9f8d`) — `HighResStemSkip` + `ViT [5, 8]` Into Decoder + `Soft-clDice`

![Exp 5 Architecture: HighResStemSkip + Multi-ViT + Soft-clDice](figures/arch_exp5_highres_cldice.png)

* **Diagnostic Trigger:**  
  Exp 4 proved `ViT Block 5` carried sharper road geometry—now we finally needed to route high-resolution cues **into the `map_decoder` itself**, to actually paint shadowed bridges and missing alleys onto the **Road Mask** and **Keypoint Mask** *upstream of Priority NMS*.

* **What We Changed:**  
  1. Added a **`HighResStemSkip`** shallow CNN processing the raw `256 × 256` RGB image at high resolutions (`/1, /2, /4`) and injected it directly into `map_decoder` alongside **multi-block ViT skips (`Block 5` and `Block 8`)**.
  2. Added **topology-preserving skeleton loss (`Soft-clDice`)** + Dice (`0.03`) on the Road Mask to punish thin broken bridge gaps, PLUS **`KP_DICE_WEIGHT = 0.03`** on the Keypoint Mask.

* **Important Experimental Caveat (`Epoch 1` Checkpoint Bug):**  
  On HPC, 5 epochs ran completely (`val_loss`: Ep 0 `0.165`, Ep 1 `0.161`, Ep 2 `0.172`, Ep 3 `0.164`, Ep 4 `0.168`), **but Checkpoint saving kept `best_val_loss` (`Epoch 1 / 2,646` steps)**—meaning Exp 5 was evaluated at **only `40%` of the training budget** (`2,646` vs `6,615` steps)!

* **Breakthrough Even at `40%` Training — And the Hidden `NMS` Trap:**  
  * **Good News (Broke the Mask Ceiling):** Highest **`Road Recall` (`0.8761`)**, highest **`Keypoint Recall` (`0.4593`)**, lowest disconnected components among uncalibrated runs (**`456` vs `465` baseline**), best **`Paris` Val APLS (`0.9196`)**, and best **`Curvature F1` across Straight (`0.8915`), Moderate (`0.8995`), and Sharp bends (`0.9022`)**.
  * **Bad News (The NMS Trap We Discovered):** Why did overall Val TOPO F1 still dip (`0.8803 → 0.8768`)? Look at `chart_masks_curv.png`: **`KP Precision` plunged from `0.455 → 0.408`!**  
    Why? **`KP_DICE_WEIGHT = 0.03`!** Dice loss normalizes by mask area. Keypoint targets are sparse `3–5 px` dots, so Dice encourages **wider, mushier keypoint blobs** to maximize overlap. And under Priority NMS (Stage 3 in Part 1), every noisy keypoint blip holds VIP priority `1.0` and **erases legitimate road continuation pins within `16 px`**, punching artificial holes in the node graph!

---

#### Experiment 6 (`3f4db2e4e5ce`) — Drop Keypoint Dice + Heavy RGB Shadows + Road Gaps + Focal Topology Loss

![Exp 6 Architecture: Shadow + RoadGap + Focal](figures/arch_exp6.png)

* **Diagnostic Trigger:**  
  In Exp 5, `KP Dice` ruined vertex precision, while `Shanghai_485` showed tree shadows breaking bridges. Could removing `KP Dice`, teaching shadow robustness, and focusing TopoNet on hard bridges solve APLS?

* **What We Changed (Saving Full `Epoch 4 / 6,615` Steps with `--save_last_only`):**  
  1. Dropped `KP_DICE_WEIGHT = 0.0` (clean BCE keypoints) and `HighResStemSkip` (isolating shadow/focal changes cleanly).
  2. Added **training-only RGB Shadow Occlusion** (`prob = 0.5`, darkening random strips by **`50%–80%`**).
  3. Added **`RoadGap`** (road-focused occlusion loss) + **`Focal Topology Loss`** ($\gamma = 1.5$) down-weighting easy negative pairs.

* **Observed Results:**  
  * **Default cutoffs (`0.195 / 0.341 / 0.705`):** Hit an all-time record **`TOPO Precision = 0.9644`**, **but crashed Recall (`0.8008`)**, Val F1 (`0.8751`), Val APLS (`0.8739`), Broken Bridges (`78 → 157`), and **DeepGlobe Zero-Shot IoU (`0.1630 → 0.1623`, worse than Baseline!)**.
  * **Post-Hoc Calibration Sweep (`0.55 / 0.28`):** Because `Focal Loss` ($\gamma = 1.5$) systematically shifts output probability calibration downward (fewer probabilities cross `0.705`), sweeping thresholds post-hoc recovered `0.8798` F1 / `0.8853` APLS, cut Broken Bridges (`157 → 68`), lifted `Vegas_1308` (`0.699 → 0.964`, see below), and lifted Vegas APLS (`0.9339`)—**yet STILL trailed uncalibrated Baseline (`0.8803 / 0.8936`) at lower precision (`0.9472 < 0.9573`), and is non-comparable without a calibrated baseline run.**

![Vegas_1308 Calibration Discovery](figures/viz_vegas1308_exp6_calibration.png)

* **Why Exp 6 Failed:**  
  Randomly darkening satellite patches by **`50%–80%` on `50%` of training batches** distorted clean pavement luminance statistics—hurting clear roads (`Road IoU: 0.6699 → 0.6582`) and breaking zero-shot transfer on sunny/arid DeepGlobe highways.

---

## Part 5 — Phase 3 Architecture (`Model 1` & `Model 2`) & Generalization Results

Every experiment from Phase 1 and Phase 2 handed us one unambiguous blueprint:

| Lesson Learned From | What Worked | What Hurt (Drop It!) |
| :--- | :--- | :--- |
| **Exp 1 & Exp 4** | Stride-4 fine endpoints + `ViT Block 5` features | Skipping `map_decoder` left `12.6%` missing dots |
| **Exp 2 & Exp 3** | Endpoint **Polar Radar** (`Paris +4.79%`) | Wide `±5.5 px` mid-corridor strip (`Paris -4.13%`) |
| **Exp 5** | `HighResStem` + `ViT[5]` skips + `Soft-clDice` broke mask recall wall | `KP_DICE_WEIGHT = 0.03` blurred keypoints & triggered NMS suppression |
| **Exp 6** | Mild shadow robustness helps bridge continuity | Extreme `50%–80%` darkening + uncalibrated `Focal` hurt clean contrast & DeepGlobe |

![Model 1 and Model 2 Visual Overview](figures/model1_2_slide/model1_and_model2_visual.png)

---

### 5.1 Model 2 (`b28b2d36e4aa`): `AsymmetricRoadDecoderHead` (Decoupled Final Model)

![Model 2 Architecture: AsymmetricRoadDecoderHead](figures/arch_model2_decoupled_head.png)

#### Exact Architecture & Why `DETACH_ROAD_BASE = True` Changes Everything

Instead of letting pixel/skeleton losses pollute tiny intersection dots through shared decoder weights (the Exp 5 trap), **Model 2 separates the two decoder roles physically**:

1. **Shared Frozen-Gradient Base Decoder → Clean Keypoint Branch:**  
   Keypoint logits $z_{\text{kp}}$ come purely from the clean base decoder $f_{\text{base}}(F_{\text{ViT}})$ under **pure Binary Cross-Entropy**:
   $$z_{\text{kp}} = \mathbf{W}_{\text{kp}}(f_{\text{base}}), \qquad \mathcal{L}_{\text{kp}} = \mathcal{L}_{\text{BCE}}(\sigma(z_{\text{kp}}), Y_{\text{kp}})$$
   No Dice, no RGB stem noise—keeping intersection dots **razor-sharp** for Priority NMS!

2. **Decoupled Asymmetric Road Residual Branch (`DETACH_ROAD_BASE = True`):**  
   Road logits combine the base decoder *detached from road gradients* (`sg[f_base]`) plus a zero-initialized lightweight residual fusion CNN taking `HighResStemSkip(I_RGB)` + `ViT Block 5`:
   $$z_{\text{road}} = \mathbf{W}_{\text{road}}\big(f_{\text{base}}\big) + \mathcal{R}_{\text{road}}\Big(\operatorname{sg}[f_{\text{base}}],\; \text{Stem}(I_{\text{RGB}}),\; \text{ViT}_5\Big)$$
   Here `sg[·]` is the stop-gradient operator (`detach()`). Gradients from our **Road Topology Loss** (`0.04 Dice + 0.06 Soft-clDice`) sharpen thin road bridges and shadowed alleys inside $\mathcal{R}_{\text{road}}$ **without ever pushing weights that generate Keypoint clouds!**

3. **Clean Edge Evidence + Lighter Regularization:**  
   Retains Exp 3's **`EndpointLocalContext` polar radar** (with **zero** wide `±5.5 px` corridor bleed), **`PairScaleFusion` (`s=4`)**, `ViT Block 5`, pure BCE `2.0 × TopoNet` (no focal shift), and gentler **`30%` shadow probability** (`15%–45%` mild darkening).

---

### 5.2 Model 1 (`model1_b28b2d36e4aa`): `BridgeClosureNet` Stage-4 Post-Processor (Honest Negative Gate)

![Model 1 Architecture: BridgeClosureNet Stage-4](figures/arch_model1_bridge_closure.png)

Even with Model 2's improved road masks, we asked one final question:  
*Can a lightweight Stage-4 binary classifier inspect nearby degree-1 dead ends after inference and stitch missed bridge crossings?*

* **Setup ([`extensions/bridge_closure.py`](../extensions/bridge_closure.py)):**  
  Given an already-extracted graph from Model 2, collect every candidate pair $(u, v)$ where at least one node is a **degree-1 dead end**, Euclidean distance is $10\text{–}96\text{ px}$, and no edge already exists.  
  Extract a **`30-dimensional` geometric + evidence feature vector** (distance, cosine turn alignment at $u$ and $v$, predicted midpoint gap dip, $S_{\text{road}}$ min/mean/p10 along segment, degree/angle stats) and train a lightweight **`ResMLP`** on **`11,578` validation candidate pairs** (and train split cache).

* **Why It Triggered Its Own Safety Gate (`tau = 1.01`, `+0` Edges):**  
  Look at the exact class balance in the `11,578` validation candidate pairs:
  * **Only `555` (`4.79%`)** are genuine broken bridges!
  * **Over `95.2%` (`11,023` pairs)** are **unrelated parallel suburban streets, cul-de-sacs facing neighbors, or alley stubs separated by yards/walls!**

  Look at the validation threshold sweep ([`model1_b28b2d36e4aa_summary.json`](../sam_road/save/model1_b28b2d36e4aa_summary.json)):

| Threshold $\tau$ | Added Bridges | Val TOPO P | Val TOPO R | Val TOPO F1 | Val APLS | Combined Score | Gate Decision |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`1.01` (Baseline M2)** | **`0`** | `0.9616` | `0.8093` | `0.8789` | **`0.8865`** | **`0.8827`** | **Selected (`tau=1.01`)** |
| `0.85` | `+199` | `0.9521` | `0.8166` | **`0.8791`** | `0.8836` | `0.8814` | Rejected (APLS drops `-0.0029`) |
| `0.75` | `+355` | `0.9420` | `0.8173` | `0.8752` | `0.8794` | `0.8773` | Rejected |
| `0.65` | `+562` | `0.9266` | `0.8136` | `0.8664` | `0.8688` | `0.8676` | Rejected |
| `0.55` | `+799` | `0.9089` | `0.8083` | `0.8557` | `0.8571` | `0.8564` | Rejected |
| `0.45` | `+1,114` | `0.8868` | `0.8029` | `0.8428` | `0.8426` | `0.8427` | Rejected |

Notice the textbook lesson here: at $\tau = 0.85$, TOPO F1 ticked up (`0.8789 → 0.8791`, Recall `+0.72%`) while **APLS dropped (`0.8865 → 0.8836`)** because false shortcut bridges illegally connect adjacent blocks! **Model 1 stayed clean because its honest validation gate refused to add harmful shortcut edges.**

---

### 5.3 Held-Out SpaceNet Test (`382` Tiles) & DeepGlobe Zero-Shot (`1,226` Images)

#### Master Test & Transfer Scoreboard

| Model / Run | Run ID / Source | SpaceNet Test F1 | SpaceNet Test P | SpaceNet Test R | SpaceNet Test APLS | DeepGlobe Zero-Shot IoU | DeepGlobe clDice (`Skel F1`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *SAM-Road (Published CVPRW 2024)* | *Paper (SpaceNet ViT-B)* | *`0.8052`* | *`0.9303`* | *`0.7097`* | *`0.7164`* | — | — |
| *SAM-Road++ (Published 30ep)* | *Paper (no public weights)* | *`0.8157`* | *`0.9368`* | *`0.7223`* | *`0.7344`* | — | — |
| *SAM-Road++ (+ Global-Scale)* | *Paper (external pretrain)* | *`0.8207`* | *`0.9397`* | *`0.7284`* | *`0.7435`* | — | — |
| Official SAM-Road (`e10.ckpt`) | `spacenet_official_baseline` | `0.8011` | `0.9288` | `0.7042` | `0.7085` | — | — |
| **Controlled Baseline (`SAMRoadplus`)** | **`0f2622ec656b`** (5 ep, `RESAMPLE=none`) | `0.8048` | `0.9267` | **`0.7112`** | `0.7140` | `0.1630` | `0.3181` |
| Phase 1 Curved (`full_best_1`) | `7ab6d33a10fb` (5 ep, pre-fix) | `0.8030` | **`0.9331`** | `0.7048` | `0.7093` | **`0.1869`** | **`0.3519`** |
| **Exp 4 (`PairScale + ViTMid[5]`)** | **`93aafa0ec98e`** (5 ep, single seed) | `0.8036` | `0.9265` | `0.7096` | `0.7146` | `0.1801` (`+10.5%`) | `0.3471` (`+9.1%`) |
| Exp 6 (`Shadow + Gap + Focal`) | `3f4db2e4e5ce` (5 ep) | — | — | — | — | `0.1623` | `0.3124` |
| **Model 2 (`AsymmetricRoadDecoderHead`)** | **`b28b2d36e4aa`** (5 ep = `6,615` steps) | **`0.8056`** | `0.9313` | `0.7097` | **`0.7204`** | `0.1771` (`+8.7%`) | `0.3357` (`0.3612`) |
| Model 1 on M2 (`tau=1.01`, `+0` edges) | `model1_b28b2d36e4aa` (`patches=16`) | `0.8055` | `0.9313` | `0.7097` | `0.7209` | — | — |

*(Note: Model 2 beats **Controlled Baseline (`+0.0064` APLS, `+0.0008` F1)**, **Exp 4 (`+0.0058` APLS, `+0.0020` F1)**, **Official `e10` (`+0.0119` APLS, `+0.0045` F1)**, AND beats published **`SAM-Road` (`0.8052 / 0.7164`)** under just `5` epochs of SpaceNet-only fine-tuning! Tiny `0.7204` vs `0.7209` difference between Model 2 and Model 1 at `tau=1.01` is purely `eval_patches_per_edge=16` inference batching.)*

#### Per-City Held-Out Test APLS & Test Curvature Comparison

| Held-Out Test City | Official `e10` | Controlled Baseline (`0f2622ec`) | Exp 4 (`93aafa0e`) | **Model 2 (`b28b2d36e4aa`)** | Model 2 vs. Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`AOI_2_Vegas` (`142` tiles)** | `0.8484` | **`0.8611`** | `0.8602` | `0.8527` | `-0.0084` |
| **`AOI_3_Paris` (`42` tiles)** | `0.6232` | `0.6111` | `0.6372` (`F1: 0.7280`) | **`0.6417`** | **`+0.0306`** |
| **`AOI_4_Shanghai` (`154` tiles)** | `0.6051` | `0.6039` | `0.6005` | **`0.6226`** | **`+0.0187`** |
| **`AOI_5_Khartoum` (`44` tiles)** | `0.6660` | **`0.6839`** | `0.6837` | `0.6823` | `-0.0016` |
| **Overall Test APLS (`382` tiles)** | `0.7085` | `0.7140` | `0.7146` | **`0.7204`** | **`+0.0064`** |

**Curvature F1 (`Straight / Moderate / Sharp`):**

* **Validation (`127` tiles):** Controlled Baseline `0.8879 / 0.8948 / 0.8977` → Exp 5 (`ep=1`) `0.8915 / 0.8995 / 0.9022` → **Model 2 (`b28b2d36`) `0.8937 / 0.9023 / 0.9051`** (highest on every bin!).
* **Held-Out Test (`382` tiles):** Controlled Baseline `0.8189 / 0.8288 / 0.8374` → Exp 4 `0.8159 / 0.8260 / 0.8360` → **Model 2 (`b28b2d36`) `0.8255 / 0.8381 / 0.8493`** (`+0.0119` on sharp turns!).

---

### 5.4 Multi-City & Cross-Domain Qualitative Proof Boards

#### Model 2 Across All 4 SpaceNet Cities + DeepGlobe Zero-Shot

![Model 2 All-City SpaceNet and DeepGlobe Extractions](figures/experiments/exp_12_model2_b28b2d.png)

#### City-by-City Diagnostic Boards

![Paris Narrow Alleys Across Models](figures/viz_paris_diagnostics.png)

![Shanghai Bridges & Shadows Across Models](figures/viz_shanghai_diagnostics.png)

![Vegas Wide Grids & Calibration Across Models](figures/viz_vegas_diagnostics.png)

![Khartoum Arid Low-Contrast Across Models](figures/viz_khartoum_arid_diagnostics.png)

#### Zero-Shot Domain Transfer (`SpaceNet → DeepGlobe 1,226 Images @ 1 m/px`)

![DeepGlobe Zero-Shot Visual Comparison](figures/viz_deepglobe_zeroshot_comparison.png)

Notice what happens visually on DeepGlobe (`229907`, `140314`, `237186`):
* `Exp 6` (with `50%–80%` training darkening) loses clean contrast on dry rural dirt/asphalt tracks (`0.1623` overall IoU, even lower than Baseline `0.1630`).
* Both **`Exp 4` (`0.1801` IoU, `0.3471` clDice)** and **`Model 2` (`0.1771` IoU, `0.3357` clDice)** generalize far better across unfamiliar rural road textures because `ViT Block 5` + high-res features capture local geometry rather than SpaceNet city color memorization.

---

## Part 6 — Comprehensive Viva & Defense Q&A (16 Essential Questions)

Every question below pairs the **concise 2-sentence intuition** with the **technical rigor** needed if an examiner pushes deeper.

---

### Q1. Why can't you just use standard semantic segmentation (like U-Net / DeepLab) and skeletonize the output?
* **Short Answer:** Skeletonizing a binary mask turns a `4-pixel` tree shadow into a permanent severed bridge, whereas vector graph prediction (`TopoNet`) reasons over long-range collinear geometry (`±64 px`) and neighbor structure to connect gaps cleanly.
* **Technical Detail:** Post-hoc morphological skeletonization (`skimage.morphology.skeletonize`) also creates noisy topological hair spurs at intersections and fails when two parallel lanes (`4–6 px` apart) touch cleanly inside the mask (`Paris`). `SAM-Road++` converts masks into Priority NMS vertices first (`8 px` / `16 px` spacing) and runs multi-neighbor `3-layer` Transformer attention across candidate pairs $(u, v)$.

---

### Q2. Why is your Controlled Baseline (`80.48 F1 / 71.40 APLS`) lower than the paper's `SAM-Road++` (`81.57 / 73.44`) and `Ours*` (`82.07 / 74.35`)?
* **Short Answer:** We neither had access to the Global-Scale pretraining dataset (`Ours*`: `82.07 / 74.35`), nor to an official `SAM-Road++` checkpoint (`81.57 / 73.44`); all runs fine-tuned strictly on SpaceNet 3 for `5` epochs from official `SAM-Road` `e10.ckpt` (`80.11 / 70.85`).
* **Technical Detail:** Additionally, `0f2622ec656b` sets `RESAMPLE_MODE=none`, `extend_length=8`, so it directly matches `SAM-Road` (`80.52 / 71.64`) rather than a 30-epoch from-scratch re-run with paper resampling. Keeping baseline identical across compute (`5 epochs`, `6,615` steps, `seed=42`) ensures **zero confounded gains**.

---

### Q3. Why do Validation metrics (`0.8803 F1 / 0.8936 APLS`) drop to Held-Out Test (`0.8048 F1 / 0.7140 APLS`) across every single model?
* **Short Answer:** Test is structurally harder—more crowded Shanghai (`40.3%` vs `33.9%`) and fewer clean Vegas tiles (`37.2%` vs `42.5%`)—and fixed validation thresholds under-extract dense test masks (`Road IoU` falls from `0.6705 → 0.5472`).
* **Technical Detail:** Remember that Validation had `127` tiles and Test had `382` tiles locked throughout architecture search. Notice that **Model 2 widens its Test lead over Baseline (`+0.0064` Test APLS vs `-0.0073` Val APLS)** specifically because its decoupled road head + polar radar gains land on unseen **Paris (`+0.0306` Test APLS)** and **Shanghai (`+0.0187` Test APLS)**, which represent **`51.3%`** of Test (`196 / 382` tiles) vs **`43.3%`** of Validation (`55 / 127`)!

---

### Q4. Explain the exact `map_decoder.7` bug you caught after Phase 1. Why didn't PyTorch crash?
* **Short Answer:** `torch.load(..., strict=False)` or custom warm-start loops skip parameter tensors whose shapes don't match—so changing `map_decoder.7` from `2` channels (`KP, Road`) to `4` channels (`KP, Road, cosθ, sinθ`) silently threw away pretrained `map_decoder.7` weights and left them randomly initialized!
* **Technical Detail:** We fixed warm-start loading cleanly with explicit **weight slicing**: copy `[0:2]` weights and biases from checkpoint, zero-init `[2:4]` (or zero-init `pair_proj[:, 258:408]` residual dims when expanding `topo_net.pair_proj.weight` from `[128, 258] → [128, 408]`). Wait—how do you verify zero-init worked? Step 0 forward pass outputs match `0f2622ec656b` up to `fp16` rounding!

---

### Q5. Why did PyTorch Lightning report `val_topo_f1 = 0.982` during training when real graph F1 was `0.880` (Val) / `0.805` (Test)?
* **Short Answer:** Lightning's validation step fed **ground-truth skeleton vertices** directly into `TopoNetPlus`, checking only edge classification on true nodes while completely ignoring Priority NMS errors and missing candidate dots (`12.6%` GT edges have no nodes!).
* **Technical Detail:** This created an illusion of near-saturation (`0.982`) during early runs and caused `Exp 1`'s `scale_gate` to shrink from `0.50 → 0.17` because training pair-BCE gradients were tiny. Building full end-to-end **`--split validation`** inference (`extract_graph_points()` + `TopoNetPlus` + `apls_eval`) fixed model selection completely.

---

### Q6. Why did BOTH Phase 1-A (`1A–3A`) and Phase 1-B (`1B–3B`) fail to improve SpaceNet Test, yet Phase 1-B boosted DeepGlobe IoU (`0.1630 → 0.1869`)?
* **Short Answer:** Phase 1-A showed `TopoNet` was already tolerant to minor node jitter, and `2A`'s easy background negative dots ($S_{\text{road}} < 0.1$) didn't mimic hard parallel street confusion. Phase 1-B's curved splines didn't beat straight chords on mostly linear SpaceNet city grids (`16 px` spacing), **but** its auxiliary tangent orientation loss $(\cos\theta, \sin\theta)$ regularized `map_decoder` to follow directional pavement streaks on rural DeepGlobe images (`0.1869` IoU)!

---

### Q7. In Exp 2, why did widening the edge corridor to `11 px` help Shanghai (`0.8644` F1) while crashing Paris (`-0.0413` F1)?
* **Short Answer:** City morphology! Shanghai boulevards and highways are wide (`> 12–20 m`), so `±5.5 px` catches slightly offset centerlines; Paris alleys sit closer than `8–10 m`, so `±5.5 px` bleeds straight across narrow houses into adjacent alleys (`Paris_24` APLS `0.798 → 0.496`).

---

### Q8. How did Exp 3 (`EndpointLocalContext`) recover Paris (`+0.0479` F1), and why didn't Exp 3 win overall?
* **Short Answer:** Polar radar rings concentrated directional sampling right around each intersection endpoint without fattening the middle corridor—lifting Paris Val F1 to `0.8063`! Overall APLS didn't peak yet only because Exp 3's config still left **Exp 2's wide mid-corridor turned ON**, dragging down dense Shanghai/Khartoum (`0.8435 / 0.8397`).

---

### Q9. Why did Exp 4 hit our highest Validation F1 (`0.8848`) and lift Test Paris (`+0.0375` F1), yet leave Test aggregate parity (`0.8036 / 0.7146`)?
* **Short Answer:** Exp 4 hooked `ViT Block 5` and `FineSpatial` strictly into `TopoNet` (edge classifier), **never touching the mask decoder**. So `Road IoU` stayed frozen (`0.6685`) and `12.1%` (`1,039`) of GT road edges still had **zero predicted candidate dots** for TopoNet to connect.
* **Honest Ablation Caveat:** Exp 4 changed **three** things simultaneously vs Baseline (`PairScaleFusion` + `FineSpatial` + `ViT Block 5`) with `seed=42`—so we cannot mathematically separate how much of Paris's `+0.0375` gain came from `ViT Block 5` alone vs `FineSpatial` without a 1-factor-at-a-time run. Still, paired with Exp 1 (`PairScale` alone = `0.8839` Val, Vegas-heavy), adding `ViT Block 5` clearly shifted generalization toward fine European geometry (`Test Paris` + `DeepGlobe`).

---

### Q10. What exact mechanism caused Exp 5 (`HighResStemSkip + ViT[5,8] + clDice`) to hit best Road Recall (`0.876`) yet hurt Keypoint Precision (`0.455 → 0.408`)?
* **Short Answer:** Two factors: (1) adding `KP_DICE_WEIGHT = 0.03` smeared tiny keypoint spots outward, dropping KP Precision from `0.455 → 0.408`, and (2) under Priority NMS, noisy keypoints hold **priority `1.0`**, deleting genuine road continuation pins within **`16 px`**! Additionally, `val_loss` best-ckpt saving froze Exp 5 at **Epoch 1 (`2,646 / 6,615` steps, `40%` budget)**.

---

### Q11. Why did `Exp 2..Exp 6` Val APLS sit slightly below Baseline (`0.8936`), and why is Exp 6 Calibrated (`0.55 / 0.28`) not fairly comparable to Baseline?
* **Short Answer:** Any modification (`Exp 1–6`) alters `TopoNet` logit calibration relative to fixed validation cutoffs (`0.195 / 0.341 / 0.705`) tuned for `SAM-Road++`! Exp 6's `Focal Loss` ($\gamma = 1.5$) down-weights confident easy pairs and compresses probabilities downward—hitting `0.9644` Precision at `0.705` only by dropping recall (`0.8008`). Post-hoc tuning (`0.55 / 0.28`) recovers recall (`0.8213`) **but is non-comparable because we did not run the same threshold sweep on Controlled Baseline**. (And even tuned, `0.8798 / 0.8853` still trails uncalibrated Baseline `0.8803 / 0.8936`!)

---

### Q12. Why did `Model 2` solve the Exp 5 bottleneck—what does `DETACH_ROAD_BASE = True` actually do in backpropagation?
* **Short Answer:** `sg[f_base]` blocks gradients from `Dice + Soft-clDice` and `HighResStemSkip` from flowing backward into the shared decoder trunk (`f_base`) that feeds Keypoints.
* **Technical Detail:**
  $$z_{\text{kp}} = \mathbf{W}_{\text{kp}}(f_{\text{base}}), \qquad z_{\text{road}} = \mathbf{W}_{\text{road}}(f_{\text{base}}) + \mathcal{R}_{\text{road}}(\operatorname{sg}[f_{\text{base}}], \text{Stem}(I), \text{ViT}_5)$$
  Because `f_base` receives **only pure BCE keypoint + pure base road BCE gradients**, Keypoint Precision stays sharp (`Val TOPO Precision = 0.9617`, higher than Baseline `0.9573`!), while $\mathcal{R}_{\text{road}}$ freely optimizes `0.04 Dice + 0.06 Soft-clDice` using raw RGB stem skips and `ViT Block 5` to bridge shadowed gaps—yielding **`0.8056` Test F1**, **`0.7204` Test APLS**, **`+0.0306` Test Paris APLS**, **`+0.0187` Test Shanghai APLS**, and **`0.8493` Test Sharp-Bend F1**!

---

### Q13. Wait—why was Model 2's *Validation* APLS (`0.8863`) lower than Baseline (`0.8936`), while its *Test* APLS (`0.7204`) beat Baseline (`0.7140`) cleanly?
* **Short Answer:** Look at the per-city split mix and failure modes!
* **Technical Detail:** On Validation (`127` tiles, `42.5%` Vegas), Baseline already achieves a high `0.8936` APLS (`Vegas 0.9231`, `Khartoum 0.8631`). Model 2 trades a tiny margin on clean `Vegas` (`-0.0084` Test APLS) and `Khartoum` (`-0.0016`) in exchange for massive gains on occluded/narrow geometry: **`Paris` (`+0.0306` Test APLS)** and **`Shanghai` (`+0.0187` Test APLS)**. Because unseen Test (`382` tiles) has `51.3%` `Paris + Shanghai` (`196` tiles vs `55` on Val), those structural gains dominate on held-out Test (`0.7204 > 0.7140`, `+0.0064`)!

---

### Q14. What did Model 1 (`BridgeClosureNet`) actually learn, and why is returning `tau = 1.01` (`+0` edges) a *scientific success* rather than a bug?
* **Short Answer:** Among all nearby dead-end pairs (`10–96 px`), **`95.21%` (`11,023 / 11,578`) are genuinely separate parallel streets** rather than broken bridges (`555 = 4.79%`). Any post-hoc threshold (`tau <= 0.85`) that stitches enough gaps to nudge TOPO F1 (`0.8789 → 0.8791`) also introduces false shortcut edges that hurt path-routing **APLS (`0.8865 → 0.8836`)**. Choosing `tau = 1.01` via a strict validation gate proves empirically that **broken bridges must be fixed inside the visual mask/encoder representations (Model 2), not patched geometrically after the graph is already cut**.

---

### Q15. How did you verify that all custom modules don't subtly corrupt tensor shapes or break zero-init parity?
* **Verification Suite:** [`extensions/tests/`](../extensions/tests/) contains deterministic unit and CUDA smoke tests ([`test_multiscale.py`](../extensions/tests/test_multiscale.py) and [`test_contributions.py`](../extensions/tests/test_contributions.py)) runnable via `python3 -m unittest -v extensions/tests/test_*.py`, verifying:
  - Exact zero-init parity on `PairScaleFusion`, `ViTMidAdapter`, `AsymmetricRoadDecoderHead` (`z_road == z_road_base` at initialization).
  - Exact gradient isolation when `DETACH_ROAD_BASE = True` (`loss_cldice.backward()` yields zero gradient into `f_base` and keypoint weights).
  - End-to-end SpaceNet & DeepGlobe dataloader/metric pipeline without OOM (`< 2.5 GB` host RAM).

---

### Q16. What are the honest limitations of our study right now, and what should come next?
1. **Single Seed (`seed = 42`) in Phase 2 & Model 2:** Due to compute budget (`2h / run` on shared HPC GPU), `Exp 1–6` and `Model 2` ran at single `seed = 42` (whereas Phase 1 short screens ran 3 seeds `42, 43, 44`). Next step: run `Model 2` across seeds `{42, 43, 44}` and `30` epochs to directly benchmark against full 30-epoch `SAM-Road++` (`81.57 / 73.44`).
2. **Paired Baseline Calibration:** We never swept `(T_kp, T_road, T_topo)` on `Controlled Baseline (0f2622ec656b)` or `Model 2 (b28b2d36e4aa)`—fair joint threshold calibration on both models could unlock further recall without hurting precision.
3. **Joint `Focal` + `Model 2` / `Vegas` Protection:** Understanding why `Model 2` trades `-0.0084` Test APLS on `Vegas` (`0.8611 → 0.8527`) while winning `+0.0306` Paris / `+0.0187` Shanghai points toward city-aware or confidence-gated residual blending ($\alpha_{\text{res}}$).

---

## Navigation Index (Other Docs in [`Docs/`](./))

| Document | Best For |
| :--- | :--- |
| [`01_VIDEO_DEMO_SCRIPT_AND_GUIDE.md`](01_VIDEO_DEMO_SCRIPT_AND_GUIDE.md) | Presentation demo structure & master tables |
| [`02_EXPERIMENTS_MATH_AND_DEEP_DIVE.md`](02_EXPERIMENTS_MATH_AND_DEEP_DIVE.md) | Concise formula sheet & failure ledger |
| [`03_SAMROAD_PLUS_FOR_BEGINNERS.md`](03_SAMROAD_PLUS_FOR_BEGINNERS.md) | First-time analogies ("LEGO tiles, highlighters & tightrope walker") |
| [`04_VIVA_AND_DEFENSE_GUIDE.md`](04_VIVA_AND_DEFENSE_GUIDE.md) | Rapid-fire viva bullet cards |
| [`05_FULL_PROJECT_CONTEXT_AND_LOG.md`](05_FULL_PROJECT_CONTEXT_AND_LOG.md) | Chronological lab notebook (`Nov 15 – Dec 1`) |
| [`06_VOICEOVER_SCRIPT_3M50S.md`](06_VOICEOVER_SCRIPT_3M50S.md) | Exact `3:50` video narration script |
| [`WEEKLY_EXPERIMENTS_REPORT.md`](WEEKLY_EXPERIMENTS_REPORT.md) | Official log IDs & run summary |

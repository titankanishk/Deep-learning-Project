# SAM-Road++ Explained From Scratch (Simple Analogies for Every Component)

If you have never worked with Transformers, satellite maps, or graph neural networks before, this guide explains **every single moving part of SAM-Road++** as simply as possible—how an aerial photograph turns into an actual clickable, navigable road map.

---

## Big Picture in 3 Sentences

1. A **road pixel mask** (white road lines on a black background) looks pretty, **but a GPS app cannot drive on a flat picture**—it needs **intersection pins (dots)** and **connections between pins (edges)**.
2. **SAM-Road++** reads a satellite photo and builds that road network in **three assembly-line steps**: **See & Summarize $\rightarrow$ Paint & Pin Dots $\rightarrow$ Connect the Dots**.
3. Even **one tiny missed connection** (like 4 dark tree-shadow pixels hiding a bridge) is harmless to a pixel score, **yet forces a 5 km detour in GPS driving distance**—which is why vector graph metrics (**TOPO** and **APLS**) matter so much.

---

## Step-by-Step Walkthrough of the Model

### Step 1: The "Big-Picture Glasses" — **SAM ViT-B Encoder** ([`model_roadplus.py`](../sam_road/model_roadplus.py))
* **What goes in:** A $256 \times 256$ satellite photo ($1\text{ pixel} = 1\text{ meter}$ on the ground).
* **How it works (Analogy):** Imagine cutting the photo into **$16 \times 16$ meter LEGO tiles** ($16 \times 16$ grid of tiles, so $256 / 16 = 16$). Each LEGO tile holds $256$ rich numbers describing what's inside and around it ("is this part of a highway? a backyard? a roundabout?").
* **Strength:** SAM was pretrained by Meta on millions of images, so it recognizes roads, buildings, and trees instantly—even in unfamiliar cities.
* **Weakness:** Looking at $16 \times 16\text{ m}$ LEGO chunks **blurs away tiny 2-pixel narrow alleys** (like old European streets in Paris).

---

### Step 2: The "Tracing Paper & Two Highlighters" — **Map Decoder (`map_decoder`)**
* **How it works (Analogy):** Now we take that coarse $16 \times 16$ summary grid and **zoom it back out $4$ times** ($16 \rightarrow 32 \rightarrow 64 \rightarrow 128 \rightarrow 256$) using four transposed convolution layers (`ConvTranspose2d`), painting two heatmaps back at full $256 \times 256$ resolution:
  1. **Yellow Highlighter — Road Mask (`road_mask`):** Glows bright anywhere a pixel is road pavement.
  2. **Red Sticker Dots — Keypoint Mask (`keypoint_mask`):** Glows bright ONLY at **intersections, sharp corners, and dead ends**.

---

### Step 3: The "Pin-Placer With Elbow Room" — **Priority NMS** ([`graph_extraction.py`](../sam_road/graph_extraction.py))
Heatmaps are fuzzy clouds, not crisp vector dots. So `extract_graph_points()` drops physical pins using **Non-Maximum Suppression (NMS)**—our **"personal space rule"**:
1. First, drop **Red Intersection Pins** anywhere Keypoint brightness $> 0.195$, keeping at least `8 pixels` between two intersections (`ITSC_NMS_RADIUS = 8`).
2. Give **Intersection Pins VIP priority `1.0`** (so they are never deleted by regular road pins!).
3. Next, drop **Yellow Road Pins** along long straight/curved stretches anywhere Road brightness $> 0.341$, spaced every `16 pixels` (`ROAD_NMS_RADIUS = 16`).
4. **Why Exp 5 taught us a hard lesson here:** Because VIP Keypoints erase any regular road pin within `16 px`, making keypoint clouds noisy/blurry (`KP Precision` drop) accidentally bullies away clean continuation pins!

---

### Step 4: The "Line Detective" — **BilinearSampler + `vectorized_extendline` + TopoNet++**
Now we have a bag of pins $V$ on the map, **but zero lines connecting them yet**.  
Suppose Pin A and Pin B are less than **`64 pixels` (`64 meters`)** apart (`NEIGHBOR_RADIUS = 64`). How does SAM-Road++ decide *"Should I draw a street between Pin A and Pin B?"*

`TopoNetPlus` gathers three clues for every candidate pair $(A, B)$:
1. **What does the map look like AT Pin A and Pin B?** (`BilinearSampler`)
   Looks up the ViT LEGO-tile numbers right under Pin A and Pin B.
2. **Where are they relative to each other?** (`dx / 64, dy / 64`)
   Checks distance and compass angle.
3. **Is there painted road between Pin A and Pin B?** (`vectorized_extendline` — SAM-Road++'s signature trick!)
   - Walks like a **tightrope walker** along the line from $A$ to $B$ (plus **`8 px` extra past each pin** so slightly misaligned endpoints still align cleanly), sampling **`150` points** from the Road Mask.
   - If all 150 steps are bright yellow pavement $\rightarrow$ **Connected!**
   - If the tightrope crosses black background grass $\rightarrow$ **Not connected!**
4. Finally, a **Transformer neural network** reads up to **`16` neighbors** around Pin A at once (so it can see T-junctions and parallel lanes together!) and outputs a confidence score between `0` and `1`. If score $> 0.705$, we add edge $(A, B)$ to our road graph!

---

## How We Score the Final Graph (No Cheating With Pixels!)

| Metric | Everyday Analogy | Why It's Hard |
| :--- | :--- | :--- |
| **TOPO F1** | "Walk from intersection X in real life and on our predicted map: do the same branches go left, right, and straight?" (**Precision** = no fake streets; **Recall** = no missing streets) | Catches disconnected dead ends and wrong street shapes. |
| **APLS** | "Ask Google Maps for shortest driving routes between 100 random address pairs on both maps—do the travel distances match?" | **Brutally strict:** missing just *one* 5-pixel bridge across a highway splits one town into two disconnected islands and crashes APLS by `-0.30`! |
| **Road & KP IoU** | Plain pixel overlap before pinning dots | Useful as a health check upstream of NMS, though it ignores whether routes connect. |

---

## Summary Cheat Sheet: How Each Part Maps to Code

| Component | Analogy | Exact File in This Repo |
| :--- | :--- | :--- |
| Image cropping, rotation & point-pair labels | Cutting puzzle pieces & answer keys | [`sam_road/dataset.py`](../sam_road/dataset.py) |
| SAM ViT-B + MapDecoder + `vectorized_extendline` + `TopoNetPlus` | Glasses + Highlighters + Line Detective | [`sam_road/model_roadplus.py`](../sam_road/model_roadplus.py) |
| Priority NMS pin placement | Placing intersection & road pins cleanly | [`sam_road/graph_extraction.py`](../sam_road/graph_extraction.py) |
| Stitching full $400 \times 400$ SpaceNet tiles (`inferencer.py`) | Merging overlapping patches into one city graph | [`sam_road/inferencer.py`](../sam_road/inferencer.py) |
| **Our New Multi-Scale, Stem, Radar & ClDice Modules** | Sharper magnifying glass, compass radar & unbreakable-line trainer | [`extensions/multiscale_toponet.py`](../extensions/multiscale_toponet.py) |

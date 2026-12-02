# 3:50 Video Voiceover Script — Complete Phase 1, Phase 2 & Model 1/2 Story

A natural, teleprompter-ready **`3:50` (`516`-word, ~`135 wpm`)** voiceover script structured strictly around the **failure → diagnosis → next fix** story across every architecture.

---

## Timing & Visual Map

| Segment | Time | Duration | Words | Visuals on Screen |
| :--- | :---: | :---: | :---: | :--- |
| **1. Phase 1 (`1A–3A`, `Why 1B`, `1B–3B`)** | `0:00 – 0:30` | `0:30` | `69` | [`slide1_phase1a_node_resampling.png`](figures/phase1_2slides/slide1_phase1a_node_resampling.png), [`slide2_why1b_and_phase1b_curved.png`](figures/phase1_2slides/slide2_why1b_and_phase1b_curved.png) |
| **2. Phase 2 (Audit + `Exp 1–6`)** | `0:30 – 3:20` | `2:50` | `376` | [`08_experiment_evolution_flowchart.svg`](figures/diagrams/08_experiment_evolution_flowchart.svg) + `arch_exp*` / `exp_*` boards |
| **3. Model 1 & Model 2 + DeepGlobe** | `3:20 – 3:50` | `0:30` | `71` | [`model1_and_model2_visual.png`](figures/model1_2_slide/model1_and_model2_visual.png) |
| **Total** | **`0:00 – 3:50`** | **`3:50`** | **`516`** | **~`135 words/min` speaking pace** |

---

## Beat-by-Beat Script with Visual Cues

### Part 1: Phase 1 Slides (`0:00 – 0:30` | 30s | 69 words)
- **Show (`0:00 – 0:15`):** [`slide1_phase1a_node_resampling.png`](figures/phase1_2slides/slide1_phase1a_node_resampling.png)
- **Show (`0:15 – 0:30`):** [`slide2_why1b_and_phase1b_curved.png`](figures/phase1_2slides/slide2_why1b_and_phase1b_curved.png)

> *"In Phase 1, we first asked if noisy test dots caused broken roads. Nudging training dots slightly (`1A`, `2A`) changed nothing, and training on live predicted dots (`3A`) collapsed accuracy from wrong-branch snaps. So in `1B`, we tried curved splines instead of straight lines (`1B–3B`). That still trailed baseline—but it exposed two bugs: a `2→4` channel reset wiping keypoints, and a fake `0.982` validation metric."*

---

### Part 2: Phase 2 (`0:30 – 3:20` | 2m 50s | 376 words)

#### 2.0 Audit Fixes (`0:30 – 0:50` | 20s | 40 words)
- **Show:** [`08_experiment_evolution_flowchart.svg`](figures/diagrams/08_experiment_evolution_flowchart.svg) *(Phase 1 Falsification -> Built 127-tile Val Gate)*
> *"Before Phase 2, we fixed those bugs. We preserved pretrained keypoints with slice-wise loading, replaced the fake `0.982` check with real graph scoring on 127 validation tiles, and cut host RAM from `4.5` to `2.1` gigabytes."*

#### 2.1 Exp 1: Stride-4 Endpoint Features (`0:50 – 1:15` | 25s | 55 words)
- **Show:** [`arch_exp1_pair_scale.png`](figures/arch_exp1_pair_scale.png) + [`exp_05_exp1_b5f7e7.png`](figures/experiments/exp_05_exp1_b5f7e7.png)
> *"Now we looked at the real bottleneck: ViT's `16×16` grid blurs narrow streets together. So in **Exp 1**, we gave TopoNet sharper `4-meter` decoder features at each endpoint. Validation F1 ticked up, especially in Vegas—**but APLS dropped**: easy training pairs saturated the loss, shrinking our fusion gate from `0.50` down to `0.17`."*

#### 2.2 Exp 2: Wide 11-Pixel Corridor (`1:15 – 1:40` | 25s | 54 words)
- **Show:** [`arch_exp2_corridor.png`](figures/arch_exp2_corridor.png) + [`viz_paris24_corridor_vs_radar.png`](figures/viz_paris24_corridor_vs_radar.png) + [`exp_06_exp2_05c11a.png`](figures/experiments/exp_06_exp2_05c11a.png)
> *"Exp 1 only zoomed in on the two endpoint dots—it ignored the road **between** them. So in **Exp 2**, we widened the path sampler to an 11-pixel strip. Wide avenues in Shanghai improved, **but Paris crashed by `4.1%` F1**: in dense cities, an 11-meter strip bleeds straight across neighboring parallel alleys."*

#### 2.3 Exp 3: Endpoint Polar Radar (`1:40 – 2:05` | 25s | 54 words)
- **Show:** [`arch_exp3_endpoint_radar.png`](figures/arch_exp3_endpoint_radar.png) + [`exp_07_exp3_0ddc3c.png`](figures/experiments/exp_07_exp3_0ddc3c.png)
> *"Exp 2 taught us not to widen the middle of an edge. So in **Exp 3**, we kept the middle thin and placed tight directional radar rings around the two endpoints instead. **Paris surged `+4.8%` in F1.** Overall APLS still lagged only because Exp 3 kept Exp 2's wide strip—telling us to drop it."*

#### 2.4 Exp 4: Mid-Layer ViT Block 5 (`2:05 – 2:30` | 25s | 58 words)
- **Show:** [`arch_exp4_vit_mid.png`](figures/arch_exp4_vit_mid.png) + [`exp_08_exp4_93aafa.png`](figures/experiments/exp_08_exp4_93aafa.png)
> *"In **Exp 4**, we dropped that wide strip and tapped sharper middle **ViT Block 5** features into TopoNet. It hit our highest validation F1 (`0.8848`) and boosted Test Paris (`+3.75%`). **Yet overall Test stayed flat (`80.36` vs `80.48`).** Why? `12.6%` of ground-truth roads still had **zero predicted dots**—because Block 5 skipped the mask decoder."*

#### 2.5 Exp 5: High-Res Skips + ViT `[5,8]` + Soft-clDice (`2:30 – 2:55` | 25s | 62 words)
- **Show:** [`arch_exp5_highres_cldice.png`](figures/arch_exp5_highres_cldice.png) + [`exp_09_exp5_876a8a.png`](figures/experiments/exp_09_exp5_876a8a.png)
> *"To create those missing dots, **Exp 5** routed raw RGB skips and ViT Blocks 5 and 8 straight into the **mask decoder**, plus `Soft-clDice` to protect thin bridges. Even at `40%` training (because `val_loss` locked Epoch 1), it hit our best road recall and sharp-bend F1. **The trap:** adding Dice loss bloated tiny keypoints, making NMS suppress nearby road dots."*

#### 2.6 Exp 6: Clean Keypoints + Shadows + Focal Loss (`2:55 – 3:20` | 25s | 53 words)
- **Show:** [`arch_exp6.png`](figures/arch_exp6.png) + [`viz_vegas1308_exp6_calibration.png`](figures/viz_vegas1308_exp6_calibration.png) + [`exp_10_exp6_3f4db2.png`](figures/experiments/exp_10_exp6_3f4db2.png)
> *"So in **Exp 6**, we removed Keypoint Dice, saved the true final epoch, and added heavy RGB shadows plus Focal loss to fix dark bridge cuts. Precision hit a record `0.9644`, **but `50–80%` shadows darkened clean roads**, hurting recall and DeepGlobe transfer—even after threshold tuning, it didn't beat baseline APLS."*

---

### Part 3: Model 1 & Model 2 Slide (`3:20 – 3:50` | 30s | 71 words)
- **Show:** [`model1_and_model2_visual.png`](figures/model1_2_slide/model1_and_model2_visual.png) *(optional quick cutaways: [`exp_12_model2_b28b2d.png`](figures/experiments/exp_12_model2_b28b2d.png), [`viz_deepglobe_zeroshot_comparison.png`](figures/viz_deepglobe_zeroshot_comparison.png))*

> *"Next, **Model 1** tested stitching dead-ends after inference—but `95%` of nearby dead-ends are parallel streets, so shortcuts hurt APLS and our gate kept zero edges. That forced our final **Model 2**: a decoupled road head keeps keypoints sharp under cross-entropy while `clDice`, Block 5, polar radar, and mild shadows refine roads separately. Model 2 won unseen Test **F1 (`0.8056`)** and **APLS (`0.7204`)**, lifting Paris, Shanghai, and zero-shot DeepGlobe (`0.1771` IoU)."*

---

## Full Teleprompter Read-Through (Unbroken, `3:50`)

> **[0:00 — Phase 1 Slides]**  
> In Phase 1, we first asked if noisy test dots caused broken roads. Nudging training dots slightly (1A, 2A) changed nothing, and training on live predicted dots (3A) collapsed accuracy from wrong-branch snaps. So in 1B, we tried curved splines instead of straight lines (1B–3B). That still trailed baseline—but it exposed two bugs: a 2-to-4 channel reset wiping keypoints, and a fake 0.982 validation metric.
>
> **[0:30 — Phase 2: Audit + Exp 1–6]**  
> Before Phase 2, we fixed those bugs. We preserved pretrained keypoints with slice-wise loading, replaced the fake 0.982 check with real graph scoring on 127 validation tiles, and cut host RAM from 4.5 to 2.1 gigabytes.
>
> Now we looked at the real bottleneck: ViT's 16-by-16 grid blurs narrow streets together. So in Exp 1, we gave TopoNet sharper 4-meter decoder features at each endpoint. Validation F1 ticked up, especially in Vegas—but APLS dropped: easy training pairs saturated the loss, shrinking our fusion gate from 0.50 down to 0.17.
>
> Exp 1 only zoomed in on the two endpoint dots—it ignored the road between them. So in Exp 2, we widened the path sampler to an 11-pixel strip. Wide avenues in Shanghai improved, but Paris crashed by 4.1% F1: in dense cities, an 11-meter strip bleeds straight across neighboring parallel alleys.
>
> Exp 2 taught us not to widen the middle of an edge. So in Exp 3, we kept the middle thin and placed tight directional radar rings around the two endpoints instead. Paris surged +4.8% in F1. Overall APLS still lagged only because Exp 3 kept Exp 2's wide strip—telling us to drop it.
>
> In Exp 4, we dropped that wide strip and tapped sharper middle ViT Block 5 features into TopoNet. It hit our highest validation F1 (0.8848) and boosted Test Paris (+3.75%). Yet overall Test stayed flat (80.36 vs 80.48). Why? 12.6% of ground-truth roads still had zero predicted dots—because Block 5 skipped the mask decoder.
>
> To create those missing dots, Exp 5 routed raw RGB skips and ViT Blocks 5 and 8 straight into the mask decoder, plus Soft-clDice to protect thin bridges. Even at 40% training (because val_loss locked Epoch 1), it hit our best road recall and sharp-bend F1. The trap: adding Dice loss bloated tiny keypoints, making NMS suppress nearby road dots.
>
> So in Exp 6, we removed Keypoint Dice, saved the true final epoch, and added heavy RGB shadows plus Focal loss to fix dark bridge cuts. Precision hit a record 0.9644, but 50 to 80% shadows darkened clean roads, hurting recall and DeepGlobe transfer—even after threshold tuning, it didn't beat baseline APLS.
>
> **[3:20 — Model 1 & Model 2 Slide]**  
> Next, Model 1 tested stitching dead-ends after inference—but 95% of nearby dead-ends are parallel streets, so shortcuts hurt APLS and our gate kept zero edges. That forced our final Model 2: a decoupled road head keeps keypoints sharp under cross-entropy while clDice, Block 5, polar radar, and mild shadows refine roads separately. Model 2 won unseen Test F1 (0.8056) and APLS (0.7204), lifting Paris, Shanghai, and zero-shot DeepGlobe (0.1771 IoU).

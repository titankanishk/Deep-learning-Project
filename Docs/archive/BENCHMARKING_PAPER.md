# A Benchmark of Satellite Road Extraction Models: Repository Evidence and Study Plan

**Status:** working paper / benchmark protocol, not a completed comparative study. The repository contains several model families and stored evaluations, but they do not all solve the same task or use the same split. Results below are separated by task and provenance. No new training or evaluation was run to prepare this document.

## Benchmark results at a glance

The following is the main results table. The first two rows are measured values read from the repository's stored evaluation JSON files. They are useful benchmark data, but the audit issues in Section 4 mean they should be called **stored local evaluations**, not fresh reproductions. External and raster-only entries are included as benchmark coverage, with unavailable graph scores left blank rather than invented.

| Track | Model / run | Split / domain | TOPO P | TOPO R | TOPO F1 | APLS | Raster IoU / Dice | Status / source |
|---|---|---|---:|---:|---:|---:|---:|---|
| Graph | Official SAM-Road ViT-B 256 | SpaceNet 3 held-out local test | 0.9288 | 0.7042 | 0.8011 | 0.7085 | — | Stored local JSON; 371 TOPO and 356 APLS records |
| Graph | SAM-Road++ / RoadPlus local | SpaceNet 3 held-out local test | 0.9320 | 0.7078 | 0.8046 | 0.7072 | — | Stored local JSON; 371 TOPO and 355 APLS records |
| Graph | SAM-Road paper result | Paper's SpaceNet protocol | — | — | 0.8052 | 0.7164 | — | Published reference reported in repository docs; protocol not locally reconciled |
| Graph | RNGDet++ | Paper benchmark | — | — | — | — | — | Relevant published comparator; no same-protocol local result recorded |
| Graph | Sat2Graph | Paper benchmark | — | — | — | — | — | Relevant published comparator; no same-protocol local result recorded |
| Raster | SAM 1 curriculum tuning, Exp4 | Legacy SpaceNet raster split | — | — | — | — | IoU 0.1355 / Dice 0.2386 | Historical leaderboard; noncanonical and not graph-comparable |
| Raster transfer | SAM 1 curriculum tuning, Exp4 | Legacy DeepGlobe eval | — | — | — | — | IoU 0.4794 / Dice — | Historical leaderboard; not the requested clean zero-shot protocol |
| Raster transfer | SAM 2 decoder checkpoints | DeepGlobe / SpaceNet exploratory | — | — | — | — | — | Checkpoints present; no paper-grade aggregate entered here |
| Transfer graph | SAM-Road CityScale 512 | Cross-domain | — | — | — | — | — | Checkpoint available; evaluate separately and report actual result |

**Stored local delta (RoadPlus − SAM-Road):** TOPO F1 **+0.00353**, APLS **−0.00129**. No variance or significance claim is justified from these single stored runs. Full source paths and count caveats are in Section 4.

## Abstract (proposed)

We study road extraction from satellite imagery across two supervision regimes: graph-supervised road-network reconstruction on SpaceNet 3 and raster road segmentation under cross-domain evaluation on DeepGlobe. The repository contains SAM-Road and SAM-Road++ graph pipelines, SAM 1 and SAM 2 raster segmentation experiments, and pretrained SAM-Road checkpoints. We propose a controlled benchmark that compares pixel accuracy, graph topology, path fidelity, domain transfer, runtime, and error strata under fixed data splits and metric implementations. The leading research hypothesis is that training-time node-distribution mismatch and straight evidence sampling limit graph connectivity on curved roads and junctions; inference-aligned node supervision and tangent-conditioned curved evidence may improve topology. These changes are hypotheses requiring ablation and external literature review, not established novel contributions. Existing local artifacts show a small stored SAM-Road++ TOPO gain over the stored SAM-Road reference, paired with slightly lower APLS; seed variance and artifact provenance remain unresolved.

## 1. Research question and scope

**Question.** Under a reproducible SpaceNet 3 protocol, how do graph-native and raster-first approaches compare in topology, path fidelity, pixel segmentation, cross-domain transfer, and compute cost? Which design choices explain performance on curved roads, junctions, and occlusions?

This project contains both graph extraction and raster segmentation. They must not be ranked in one undifferentiated leaderboard: a raster-only model has no predicted graph and therefore cannot be assigned TOPO/APLS without an explicit, fixed raster-to-graph conversion. The main comparable track is graph-supervised SpaceNet. DeepGlobe is a zero-shot raster transfer track: it has road masks in this repository, but no graph labels.

## 2. Baseline inventory

| Family / model | Local implementation or artifact | Task and supervision | Benchmark role | Comparability |
|---|---|---|---|---|
| SAM-Road, ViT-B, 256 px | `sam_road/model.py`; official `checkpoints/spacenet_vitb_256_e10.ckpt` | Road/intersection masks + TopoNet edge prediction | Primary graph baseline | Direct on SpaceNet when evaluated with identical split and metrics |
| SAM-Road++, ViT-B, 256 px | `sam_road/model_roadplus.py`; local `save/spacenet_roadplus_eval/`; official-style components | SAM-Road++ node-guided resampling and extended-line evidence | Strongest stored local graph result | Comparable only after provenance, checkpoint, test IDs, and metric runs are reconciled |
| SAM-Road, ViT-B, 512 px | `checkpoints/cityscale_vitb_512_e10.ckpt`; cityscale configs | Graph extraction trained for CityScale | Transfer / resolution baseline | Not a direct SpaceNet in-domain baseline; use zero-shot only and report domain/resolution |
| SAM-Road ViT-L / ViT-H configs | `sam_road/config/toponet_vitl_256.yaml`, `toponet_vith_256.yaml` | Graph model configurations | Scale ablations to run if weights/compute available | Config presence alone is not a measured baseline |
| SAM-Road architecture ablations | `sam_road/config/toponet_vitb_512_cityscale_{no_transformer,no_tgt_features,no_sam,no_offset}.yaml` and 4x4/8x8 configs | Graph model ablations | Useful architectural controls | Mostly CityScale-configured; no scores inferred from config names |
| SAM 1 raster decoder | `legacy_raster_experiments/models/sam1_road.py`; curriculum checkpoints/results | Binary road mask; selected small-sample experiments | Raster segmentation baseline | Legacy 40-tile / noncanonical protocol; not comparable to official SpaceNet graph track |
| SAM 2 raster decoder | `legacy_raster_experiments/models/sam2_road.py`; `checkpoints/sam2_road_*.pt` | Binary road mask | Raster / transfer exploration | Small sample, no graph head; no TOPO/APLS |
| SAM 2.1 Hiera Tiny adaptation | `sam2_repo/` foundation weights and roadmap in README | Backbone scaffold, not a completed graph model | Future architecture baseline | Do not list as an achieved model result until trained/evaluated |
| Meta SAM ViT-B encoder | `checkpoints/sam_vit_b_01ec64.pth` | Pretrained image encoder | Initialization baseline | Not a road extraction model by itself |
| External graph models: Sat2Graph, RNGDet++, RoadTracer, CRESI | Literature and public implementations | Graph extraction | Essential paper-level comparators | In-repo execution/weights are not established; label literature numbers separately unless re-run on same split |
| External raster models: D-LinkNet/CRESI raster heads, U-Net/ResNet, standard SAM fine-tunes | Literature / future implementations | Road-mask segmentation | Useful raster track | Need fixed rasterization, split, resolution, threshold selection and metric protocol |

Relevant graph extraction lineages include iterative tracing (RoadTracer), graph-tensor prediction (Sat2Graph), and node/edge graph prediction (RNGDet++ and SAM-Road). SAM-Road predicts geometry masks and NMS vertices, then uses a transformer graph module for edges; its authors report comparable accuracy to RNGDet++ and substantially faster CityScale inference. SAM-Road++ explicitly proposes node-guided resampling and extended-line evidence. Thus implementing those two mechanisms in this project is reproduction/adaptation, not novelty by itself. [SAM-Road paper](https://arxiv.org/abs/2403.16051), [SAM-Road++ paper](https://arxiv.org/abs/2411.16733), [Sat2Graph paper](https://arxiv.org/abs/2007.09547), [SpaceNet 3 dataset/metric page](https://www.spacenet.ai/spacenet-roads-dataset/)

## 3. Datasets and protocol

### SpaceNet 3 graph track

The local data documentation specifies 2,549 valid benchmark tiles split into 2,040 train, 127 validation, and 382 test. The canonical images are 400×400 at 1 m/px, with road and intersection masks and serialized graph labels. Use the validation split for threshold selection and all design choices; reserve test for the final locked evaluation. The data docs say the competition's separate 928-image test set has no public labels and is quarantined.

**Metric policy:** retain the repository TOPO and APLS implementations unchanged. Report TOPO precision/recall/F1 and APLS, along with graph extraction runtime. Preserve the per-tile scores and test tile IDs. Report the actual number of graphs included by each evaluator, since stored files below show 371 TOPO entries and 355–356 APLS entries rather than the full 382 tile count.

### DeepGlobe transfer track

Evaluate raster IoU and clDice after resizing the imagery from 0.5 m/px to 1 m/px (downsample factor 0.5), using no DeepGlobe labels for training or threshold tuning if the claim is zero-shot. The repository's legacy raster experiments are useful exploratory baselines but used a small sample and/or noncanonical split. There are no road graph labels here, so skeleton-derived pseudo-graph measures must be reported as **noisy proxies**, never as ground-truth TOPO/APLS. Keep a fixed skeletonization and graph conversion pipeline and publish its parameters.

### Fairness controls

1. Fix split manifests, image resolution, tile IDs, label rasterization, and training budget.
2. Keep graph-native and raster-only tasks in separate tables. For a raster-to-graph comparator, define one graphification procedure and apply it uniformly.
3. Tune thresholds on validation only. Report both tuned and fixed-threshold results when threshold sensitivity is material.
4. Use the same untouched TOPO/APLS code for every graph model. Track any excluded tile and reason.
5. Report parameter count, trainable parameters, GPU model, peak memory, training GPU-hours, inference time per tile, and seeds.
6. For proposed contributions, run the 2×2 A×B factorial plus baseline and component controls, with 2–3 seeds for screening and full schedules only for selected configurations.

## 4. Existing local measurements (artifact audit)

The metric JSON files in `sam_road/save/` contain the following aggregates:

| Local artifact | TOPO P | TOPO R | TOPO F1 | APLS | Count note |
|---|---:|---:|---:|---:|---|
| `save/spacenet_official_baseline/` | 0.92881 | 0.70422 | 0.80107 | 0.70847 | TOPO per-tile list 371; APLS list 356 |
| `save/spacenet_roadplus_eval/` | 0.93199 | 0.71078 | 0.80460 | 0.70718 | TOPO per-tile list 371; APLS list 355 |

These values are computed from the checked-in JSON artifacts, not newly reproduced in this document. The repository README and checkpoint registry report rounded values 80.11/92.88/70.42 and 80.46/93.20/70.78; the latter precision/recall values do not exactly match the current JSON (`0.93199`, `0.71078`). Treat the JSON aggregates as the current artifact record and reconcile stale prose. The stored difference is +0.00353 TOPO F1 and −0.00129 APLS for RoadPlus. Since the artifacts contain unequal APLS item counts, and checkpoint/run provenance and seed variance are not documented here, this is descriptive evidence only—not a statistically supported improvement.

The local `sam_road/results.csv` currently includes two rows with `status=running` and no end time, checkpoint, metric, epoch-time, or GPU-hour values. They represent short baseline configs with seed 42. No active training process was visible in the process check at document preparation. Do not treat these rows as completed experiments or claim a measured epoch time from them.

Legacy segmentation leaderboards (from `checkpoints/curriculum_tuning/LEADERBOARD.md` and `checkpoints/test_tune/LEADERBOARD.md`) list raster IoU/Dice for historical SAM 1 tuning runs. The better listed table gives DeepGlobe IoU 0.4794 and SpaceNet IoU 0.1355 / Dice 0.2386 for `Exp4_Fast_LR_pos2.5`, but the separate test-tuning table reports radically different SpaceNet results and identical DeepGlobe IoU 0.0398 across configurations. Their protocol/provenance mismatch means these are legacy exploratory numbers, not paper-grade comparisons. Do not merge them with graph scores.

## 5. Proposed contributions and novelty assessment

### What is already established in prior work

- **SAM-Road++ node-guided resampling** directly targets the training/inference node-distribution mismatch.
- **SAM-Road++ extended-line strategy** targets road occlusion by extending straight-line evidence.
- Straight-line sampling and graph-edge prediction are established design choices in the SAM-Road lineage.

Accordingly, Phase 1 A1/A2/A3 and a direct replication of extended-line sampling should be presented as reproduction/ablation work, unless a careful related-work search reveals a distinct formulation and the implementation clearly differs. Merely adding flags or testing these mechanisms on SpaceNet is not a novelty claim.

### Candidate contribution: curvature-conditioned edge evidence

The most defensible candidate is an **orientation-aware, curvature-conditioned edge evidence sampler**: predict local tangent directions from graph supervision, use them to form cubic Hermite paths between candidate nodes, and pool image evidence along that path for edge classification. The claim should be narrow: evidence sampling adapts to road curvature rather than relying on a straight segment or a fixed extended-line corridor. This appears to be a plausible extension of the paper's corridor strategy, but novelty is **not yet established**; search specifically for curve-aware road graph extraction, tangent fields, path-integral graph evidence, and spline-based edge prediction before writing “first”.

### Candidate contribution: topology-aligned node discrepancy as diagnosis

The node-set Chamfer and match-F1 diagnostic can make train/inference mismatch measurable. On its own, a diagnostic metric is weak novelty. It becomes useful as analysis if (i) it predicts downstream TOPO/APLS errors, (ii) node policy changes reduce the discrepancy, and (iii) this correlates across seeds, AOIs, curvature strata, and junction types. Avoid implying causal benefit from discrepancy reduction absent ablations.

### Better paper framing

Frame this as a **controlled benchmark and error analysis of graph evidence representations under node-distribution shift**, with curved evidence as the algorithmic hypothesis. The benchmark contribution is credible only if it includes same-split model comparisons, artifact-level reproducibility, multiple seeds, runtime/cost, and error strata. If the project only runs one SAM-Road baseline and its RoadPlus variant, frame the result as a focused replication/ablation study rather than a broad benchmark paper.

## 6. Experiment matrix

### Primary factorial

| A: node training policy | B: edge evidence | Model |
|---|---|---|
| A0: baseline sampling | B0: existing straight/extended evidence | Baseline |
| A1: on-policy/resampled nodes | B0 | Node-only |
| A0 | B1: tangent-conditioned Hermite evidence | Curve-only |
| A1 | B1 | Combined |

Run the exact SAM-Road++ baseline first if that is the chosen starting checkpoint. Add A0/A1 source-node and injected false-positive controls, then A3 NMS+GT snapping as a separately declared node policy. Keep temperature/radius/tolerance fixed from validation design. Use 2–3 seeds for screening, followed by full runs for the selected configurations. Every run requires a frozen YAML, git hash, seed, logged launch, wall time, GPU-hours, checkpoint, and metrics row.

### Baseline coverage

Prioritize: (1) official SAM-Road checkpoint, (2) exact SAM-Road++ baseline, (3) A/B ablations, (4) one non-SAM graph-native comparator such as Sat2Graph or RNGDet++ if feasible to run under the same protocol, (5) raster baseline U-Net/D-LinkNet or local SAM raster model on IoU/clDice, and (6) CityScale checkpoint for explicitly zero-shot cross-domain transfer. Literature scores can contextualize but must be tabled separately from locally reproduced scores.

### Error strata

Define curvature from GT polylines (e.g., heading change per arc length or turning angle over a fixed-length segment) and junction type from GT graph degree / geometric configuration. Pre-register bin edges on training data or use quantiles fixed before test scoring. Report sample counts, metrics, and confidence intervals per stratum. Add occlusion/bridge and road-width strata only if the labels or annotation procedure are reliable.

## 7. Limitations and validity risks

- The public competition test set is unlabeled; local evaluation uses the documented held-out 382-tile split from training data.
- Stored metric counts do not currently match all 382 tiles; exclusion handling needs reconciliation.
- The RoadPlus JSON and repository prose disagree slightly on aggregate precision/recall.
- Legacy raster runs have noncanonical small-sample protocols and conflicting leaderboard values.
- DeepGlobe pseudo-graph metrics lack graph truth and are intrinsically noisy.
- With one GPU and a 14-day limit, broad reproduction of all external models may not be feasible; prioritize strong, directly comparable baselines.
- No evidence from this document establishes seed robustness, significance, or a new state of the art.

## 8. Literature for the related-work review

- Hetang et al., “Segment Anything Model for Road Network Graph Extraction,” CVPRW 2024. [Paper](https://arxiv.org/abs/2403.16051)
- Yin et al., “Towards Satellite Image Road Graph Extraction: A Global-Scale Dataset and A Novel Method,” SAM-Road++, 2024 preprint. [Paper](https://arxiv.org/abs/2411.16733)
- He et al., “Sat2Graph: Road Graph Extraction through Graph-Tensor Encoding,” ECCV 2020. [Paper](https://arxiv.org/abs/2007.09547)
- Bastani et al., “RoadTracer: Automatic Extraction of Road Networks from Aerial Images,” CVPR 2018. [Paper](https://openaccess.thecvf.com/content_cvpr_2018/html/Bastani_RoadTracer_Automatic_Extraction_CVPR_2018_paper.html)
- SpaceNet 3 road challenge and APLS metric documentation. [Dataset and metric](https://www.spacenet.ai/spacenet-roads-dataset/)

## 9. Decision gate for a paper claim

Call the project a benchmarking paper only after the method table contains completed same-split baseline runs, the evaluation item counts are reconciled, the short/full timing and hardware are logged, and variance is reported. Claim a novel curved-evidence contribution only if the factorial shows a repeatable topology/path benefit over the exact SAM-Road++ baseline, particularly on high-curvature strata, without relying on a test-tuned threshold. Until then, use “proposed” and “hypothesis” language.

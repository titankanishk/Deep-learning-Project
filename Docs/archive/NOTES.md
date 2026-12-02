# Road graph extraction: repository notes

## Scope and repository layout

- The active SAM-Road implementation is in `sam_road/`, which is a separate Git repository at commit `04b67c5` and already has uncommitted files. Preserve that work when making later changes.
- `sam_road/train.py` selects `SAMRoad` by default, or `SAMRoadplus` when `ROAD_PLUS: true` or `TOPONET_VERSION: road_plus` is set. The SpaceNet 1 m/px data and the pretrained/trained checkpoints exist in this workspace.
- `sam_road/config/toponet_vitb_256_spacenet.yaml` is the standard SpaceNet config (30 epochs, batch 64, base LR 0.001). `toponet_vitb_256_spacenet_roadplus.yaml` is the modified RoadPlus config (5 epochs, batch 8, gradient accumulation 8, base LR 0.0002, extended line length 8). There are 32 YAMLs in `sam_road/config/`, including archived and CityScale ablation configs; the two above are the applicable SpaceNet configs for baseline and current RoadPlus work.
- `sam_road/dataset.py` loads SpaceNet train/validation/test indices from `sam_road/spacenet/data_split.json`. Training uses train only; Lightning validation uses validation only; test stays isolated for inference. Each patch's topology points are sampled from a graph subdivided every 4 px, with crossover neighborhoods excluded and NMS radius `ROAD_NMS_RADIUS`. Intersections are retained; sample probabilities favor intersection/crossover neighborhoods. Neighbor labels come from graph BFS, constrained by `NEIGHBOR_RADIUS`, with up to `MAX_NEIGHBOR_QUERIES` targets.

## Existing node resampling and pair evidence

- `sam_road/model_roadplus.py::vectorized_node_resampling` searches integer offsets inside a configured radius. It supports argmax and temperature-softmax sampling over predicted keypoint+road scores and preserves `(0, 0)` padding points. Resampling is now disabled by default.
- `BilinearSamplerPlus` uses resampled coordinates for target features and optionally for source features. Inference graph nodes are generated separately from fused masks by `graph_extraction.extract_graph_points` and NMS.
- `vectorized_extendline` samples 150 road-mask values along three straight sections: 8 px extended before the source, between endpoints, and 8 px beyond the target. `TopoNetPlus` concatenates those values with source/target image features and endpoint offset. This is the extended-line feature path to replace if curved evidence is implemented.
- The standard `SAMRoad` implementation in `model.py` uses the baseline straight pair feature path and has no RoadPlus mask-guided resampler.

## Training and evaluation

- Training currently logs through Weights & Biases, saves epoch checkpoints, and has `--fast_dev_run`/`--dev_run`; neither is a two-hour screening schedule. `--short` now caps a fit at two hours. Each run creates a `sam_road/results.csv` row before fit starts, then records status, callback metrics, epoch wall times, flags, seed, Git commit, and allocated wall hours on completion. Epoch duration includes validation and is also logged as `epoch_seconds`.
- `sam_road/inferencer.py` tiles each image into configured patches, fuses keypoint/road masks, extracts inference nodes with `graph_extraction.extract_graph_points`, then scores candidate edges with TopoNet. It writes predicted graphs and masks under `sam_road/save/<output>/` and records inference time.
- SpaceNet evaluation wrappers are `sam_road/spacenet_metrics/topo.bash` and `apls.bash`. They call the existing TOPO and APLS implementations and aggregate outputs to `topo.json` and `results/apls.json`. Metric source files have not been edited.
- `scripts/train_and_eval_roadplus.sh` is a pre-existing pipeline for the RoadPlus config. It logs to `sam_road/save/roadplus_pipeline.log`, but it resumes the newest checkpoint automatically, does not establish an experiment row/config per run, and its summary contains fixed baseline numbers. Do not use it as-is for controlled baseline reproduction.
- Existing predictions and a saved config are present at `sam_road/save/spacenet_official_baseline/`; that is an evaluation artifact, not proof that a fresh baseline training run has been reproduced. `checkpoints/spacenet_vitb_256_e10.ckpt` is available as a pretrained/project checkpoint.

## Run status and current state

- Hardware & Driver: NVIDIA GeForce RTX 4050 Laptop GPU (Driver 595.104.02, CUDA 13.2, 6 GB VRAM) is active, verified, and idle.
- Fast dry-run (`--fast_dev_run`) has been executed and confirmed to log cleanly to `sam_road/results.csv` with git hash, seed, flags, metrics, epoch timing, and run duration.
- Unit testing via `sam_road/tests/test_contributions.py` passes CPU checks across 3 real SpaceNet tiles (`AOI_2_Vegas_1001`, `1002`, `1003`) and 3 real DeepGlobe evaluation images in 1.24s.
- `sam_road/experiments/configs/` contains explicit baseline short/full configs, sequential A1/A2/A3 screening configs, and the 2x2 A/B grid configs. The training entrypoint writes a unique effective YAML and CSV row before GPU work, records validation metrics and per-epoch wall times, and isolates checkpoints by run ID.
- DeepGlobe does not have graph labels in this project scope; use raster segmentation metrics and clearly mark skeleton-derived graph metrics as noisy pseudo-label metrics.

## Contributions and experiment workflow

- A0 logs node-set symmetric Chamfer distance and match precision/recall/F1 every `NODE_DIAG_EVERY_N_EPOCHS` on validation patches.
- A1/A2 are controlled by `--resample_mode`, `--resample_temp`, `--resample_sources`, and `--inject_fp_nodes`. Off-road injected nodes create valid negative pair labels.
- A3 uses detached predicted masks and the exact inference NMS to build training nodes, snaps them to a dense GT graph within `SNAP_TAU`, labels with `shortest_path <= 1.25 * euclidean + 2 px`, and masks pairs near the decision boundary.
- B is enabled with `--curved_evidence`: the decoder predicts unit tangents supervised from rasterized GT graph edges, and TopoNet samples road evidence along cubic Hermite curves. Straight/extended-line evidence remains the default.
- `scripts/run_logged_experiments.sh` runs baseline short/full, sequential A changes, and the 3-seed 2x2 short grid under a single-GPU lock and 14-day budget. It promotes configs by validation `topo_f1` only. `scripts/run_full_best.sh` runs promoted variants with three seeds.
- `scripts/evaluate_spacenet.py` performs test inference and runs unchanged TOPO/APLS wrappers in a temporary metrics workspace, then records test metrics and error strata. `scripts/evaluate_deepglobe.py` evaluates DeepGlobe zero-shot after 0.5x downsampling and labels skeleton-derived pseudo-graph metrics noisy.
- `sam_road/tests/test_contributions.py` passes CPU checks on three SpaceNet and three DeepGlobe images, covering the new sampling, tangent, topology-target, diagnostic, and metric code.

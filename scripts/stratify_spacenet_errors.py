#!/usr/bin/env python3
"""Stratify SpaceNet test road errors by curvature and GT graph degree."""

import argparse
import csv
import json
import os
import pickle
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
SAM_ROAD = PROJECT / "sam_road"
EXTENSIONS = PROJECT / "extensions"
for _p in (SAM_ROAD, EXTENSIONS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from dataset import spacenet_data_partition
from error_stratification import curvature_error_counts, junction_error_counts, summarize_counts


def _merge_metrics(run_id, result, split="test"):
    path = SAM_ROAD / "results.csv"
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    found = False
    metric_key = "spacenet_error_stratification" if split == "test" else "spacenet_val_error_stratification"
    for row in rows:
        if row.get("run_id") != run_id:
            continue
        found = True
        metrics = json.loads(row.get("metrics") or "{}")
        metrics[metric_key] = result
        row["metrics"] = json.dumps(metrics, sort_keys=True)
    if not found:
        raise KeyError(f"run_id {run_id} not found in {path}")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True, help="Inferencer output directory")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    output_dir = Path(args.output_dir).resolve()
    with config_path.open() as f:
        config = yaml.safe_load(f)

    # spacenet_data_partition() reads ./spacenet/data_split.json relative to CWD.
    os.chdir(SAM_ROAD)
    _, val_ids, test_ids = spacenet_data_partition()
    tile_ids = val_ids if args.split == "validation" else test_ids
    if args.limit:
        tile_ids = tile_ids[:args.limit]
    curvature_totals = {name: {"tp": 0, "fp": 0, "fn": 0, "sampled_centerline_pixels": 0}
                        for name in ("straight", "moderate", "sharp")}
    junction_totals = {name: {"tp": 0, "fp": 0, "fn": 0, "gt_nodes": 0, "pred_nodes_assigned": 0}
                       for name in ("endpoint", "continuation", "junction")}
    processed = 0

    for tile in tile_ids:
        road_pred_path = output_dir / "mask" / f"{tile}_road.png"
        pred_graph_path = output_dir / "graph" / f"{tile}.p"
        gt_road_path = SAM_ROAD / "spacenet" / "processed" / f"road_mask_{tile}.png"
        gt_graph_path = SAM_ROAD / "spacenet" / "RGB_1.0_meter" / f"{tile}__gt_graph.p"
        if not all(path.is_file() for path in [road_pred_path, pred_graph_path, gt_road_path, gt_graph_path]):
            continue

        pred_road = cv2.imread(str(road_pred_path), cv2.IMREAD_GRAYSCALE) >= int(255 * config["ROAD_THRESHOLD"])
        gt_road = cv2.imread(str(gt_road_path), cv2.IMREAD_GRAYSCALE) > 0
        with gt_graph_path.open("rb") as f:
            gt_graph = pickle.load(f)
        with pred_graph_path.open("rb") as f:
            pred_graph = pickle.load(f)

        # SpaceNet graph dictionary keys are (row, column); OpenCV uses (x,y).
        junctions_xy = [(float(col), float(row)) for (row, col), neighbors in gt_graph.items()
                        if len(neighbors) != 2]
        curve = curvature_error_counts(gt_road, pred_road, junctions_xy)
        for category, counts in curve.items():
            for key in curvature_totals[category]:
                curvature_totals[category][key] += counts[key]
        junction = junction_error_counts(gt_graph, pred_graph, tolerance=float(config.get("NODE_MATCH_TAU", 8)))
        for category, counts in junction.items():
            for key in junction_totals[category]:
                junction_totals[category][key] += counts[key]
        processed += 1

    result = {
        "n_tiles": processed,
        "curvature_bins_use_local_skeleton_tangent_turn_proxy": {
            key: summarize_counts(value) for key, value in curvature_totals.items()
        },
        "junction_type_by_gt_degree": {
            key: summarize_counts(value) for key, value in junction_totals.items()
        },
    }
    (output_dir / "error_stratification.json").write_text(json.dumps(result, indent=2))
    _merge_metrics(args.run_id, result, split=args.split)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

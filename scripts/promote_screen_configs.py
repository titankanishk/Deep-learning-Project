#!/usr/bin/env python3
"""Promote top screening variants using validation topology F1 only."""

import argparse
import csv
import json
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[1]
SAM_ROAD = PROJECT / "sam_road"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    rows = list(csv.DictReader((SAM_ROAD / "results.csv").open(newline="")))
    grouped = {}
    for row in rows:
        source = row.get("config")
        if row.get("status") != "completed" or not source or "--fast_dev_run" in (row.get("flags") or ""):
            continue
        effective_path = SAM_ROAD / source
        if not effective_path.is_file():
            continue
        effective = yaml.safe_load(effective_path.read_text())
        source_config = effective.get("SOURCE_CONFIG", "")
        if Path(str(source_config)).name not in {
            "screen_a0b0.yaml", "screen_a1b0.yaml", "screen_a0b1.yaml", "screen_a1b1.yaml"
        }:
            continue
        try:
            metrics = json.loads(row.get("metrics") or "{}")
        except json.JSONDecodeError:
            continue
        score_val = metrics.get("val_topo_f1", metrics.get("topo_f1"))
        if score_val is None:
            continue
        group = grouped.setdefault(source_config, {"topo_f1": [], "road_iou": []})
        group["topo_f1"].append(float(score_val))
        if "road_iou" in metrics:
            group["road_iou"].append(float(metrics["road_iou"]))

    ranked = sorted(grouped.items(), key=lambda item: (
        sum(item[1]["topo_f1"]) / len(item[1]["topo_f1"]),
        sum(item[1]["road_iou"]) / len(item[1]["road_iou"]) if item[1]["road_iou"] else 0,
    ), reverse=True)
    if not ranked:
        raise RuntimeError("No completed screening variants with validation topo_f1 were found")

    config_dir = SAM_ROAD / "experiments" / "configs"
    for rank, (source_name, score) in enumerate(ranked[:args.top_k], start=1):
        if Path(source_name).is_file():
            source_path = Path(source_name)
        elif (SAM_ROAD / source_name).is_file():
            source_path = SAM_ROAD / source_name
        else:
            source_path = (PROJECT / source_name).resolve()
        config = yaml.safe_load(source_path.read_text())
        config["TRAIN_EPOCHS"] = args.epochs
        config["SAVE_DIR"] = f"save/experiments/full_best_{rank}"
        config["NODE_DIAG_EVERY_N_EPOCHS"] = 5
        out = config_dir / f"full_best_{rank}.yaml"
        out.write_text(yaml.safe_dump(config, sort_keys=True))
        print(f"rank={rank} source={source_name} mean_val_topo_f1={sum(score['topo_f1'])/len(score['topo_f1']):.6f} config={out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run SpaceNet test inference and the repository's unchanged TOPO/APLS metrics."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch
import yaml

PROJECT = Path(__file__).resolve().parents[1]
SAM_ROAD = PROJECT / "sam_road"


def _merge_results_csv(run_id, values, split="test"):
    path = SAM_ROAD / "results.csv"
    if not path.exists():
        raise FileNotFoundError(f"Training results log not found: {path}")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    found = False
    metric_key = "spacenet_test" if split == "test" else "spacenet_val"
    for row in rows:
        if row.get("run_id") == run_id:
            found = True
            try:
                metrics = json.loads(row.get("metrics") or "{}")
            except json.JSONDecodeError:
                metrics = {"training_metrics_unparsed": row.get("metrics", "")}
            metrics[metric_key] = values
            row["metrics"] = json.dumps(metrics, sort_keys=True)
    if not found:
        raise KeyError(f"run_id {run_id} not found in {path}")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Effective per-run YAML")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run_id")
    parser.add_argument("--output_name")
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is unavailable; SpaceNet evaluation was not started")

    config_path = Path(args.config).resolve()
    with config_path.open() as f:
        config = yaml.safe_load(f)
    run_id = args.run_id or config.get("RUN_ID")
    if not run_id:
        raise ValueError("run_id is required or must be present in the effective experiment config")
    split_tag = "test" if args.split == "test" else "val"
    output_name = args.output_name or f"spacenet_{split_tag}_{run_id}"
    output_dir = SAM_ROAD / "save" / output_name
    metrics_already_present = output_dir.exists() and (output_dir / "topo.json").exists() and (output_dir / "results" / "apls.json").exists()
    if output_dir.exists() and not metrics_already_present:
        print(f"Directory {output_dir} already exists but is incomplete. Cleaning up before re-evaluation.")
        shutil.rmtree(output_dir)

    if not metrics_already_present:
        log_path = output_dir.parent / f"{output_name}_metrics.log"
        with log_path.open("w") as log:
            infer_cmd = [
                sys.executable, "inferencer.py", "--config", str(config_path),
                "--checkpoint", str(Path(args.checkpoint).resolve()),
                "--output_dir", output_name,
                "--split", args.split,
            ]
            subprocess.run(infer_cmd, cwd=SAM_ROAD, stdout=log, stderr=subprocess.STDOUT, check=True)

            # The metric wrappers write prop.json/gt.json beside themselves. Run an
            # isolated copy so pre-existing workspace metric artifacts remain intact.
            with tempfile.TemporaryDirectory(prefix="samroad_metrics_") as tmp:
                tmp_root = Path(tmp)
                shutil.copytree(SAM_ROAD / "spacenet_metrics", tmp_root / "spacenet_metrics")
                if args.split == "validation":
                    sn_tmp = tmp_root / "spacenet"
                    sn_tmp.mkdir()
                    (sn_tmp / "RGB_1.0_meter").symlink_to(SAM_ROAD / "spacenet" / "RGB_1.0_meter", target_is_directory=True)
                    (sn_tmp / "processed").symlink_to(SAM_ROAD / "spacenet" / "processed", target_is_directory=True)
                    split_data = json.loads((SAM_ROAD / "spacenet" / "data_split.json").read_text())
                    (sn_tmp / "data_split.json").write_text(json.dumps({
                        **split_data,
                        "test": split_data["validation"],
                    }))
                else:
                    (tmp_root / "spacenet").symlink_to(SAM_ROAD / "spacenet", target_is_directory=True)
                (tmp_root / "save").symlink_to(SAM_ROAD / "save", target_is_directory=True)
                metric_dir = tmp_root / "spacenet_metrics"
                subprocess.run(["bash", "topo.bash", f"save/{output_name}"], cwd=metric_dir,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
                subprocess.run(["bash", "apls.bash", f"save/{output_name}"], cwd=metric_dir,
                               stdout=log, stderr=subprocess.STDOUT, check=True)

    topo = json.loads((output_dir / "topo.json").read_text())
    apls = json.loads((output_dir / "results" / "apls.json").read_text())
    log_path = output_dir.parent / f"{output_name}_metrics.log"
    with log_path.open("a") as log:
        subprocess.run([
            sys.executable, str(PROJECT / "scripts" / "stratify_spacenet_errors.py"),
            "--output_dir", str(output_dir), "--config", str(config_path), "--run_id", run_id,
            "--split", args.split,
        ], cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, check=True)
    stratification = json.loads((output_dir / "error_stratification.json").read_text())
    values = {
        "topo_precision": topo["mean topo"][1],
        "topo_recall": topo["mean topo"][2],
        "topo_f1": topo["f1"],
        "apls": apls["final_APLS"],
        "error_stratification": stratification,
    }
    _merge_results_csv(run_id, values, split=args.split)
    print(json.dumps({"run_id": run_id, "split": args.split, "output": str(output_dir), "metrics": values}, indent=2))


if __name__ == "__main__":
    main()

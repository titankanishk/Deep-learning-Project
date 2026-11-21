#!/usr/bin/env python3
"""Evaluate one completed logged checkpoint on SpaceNet test and DeepGlobe."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
SAM_ROAD = PROJECT / "sam_road"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--deepglobe_limit", type=int, default=0)
    args = parser.parse_args()
    with (SAM_ROAD / "results.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    row = next((item for item in rows if item.get("run_id") == args.run_id), None)
    if row is None:
        raise KeyError(f"run_id {args.run_id} not found")
    if row.get("status") != "completed" or not row.get("checkpoint"):
        raise RuntimeError(f"run {args.run_id} has no completed checkpoint to evaluate")
    config = (SAM_ROAD / row["config"]).resolve()
    checkpoint = Path(row["checkpoint"]).resolve()
    subprocess.run([
        sys.executable, str(PROJECT / "scripts" / "evaluate_spacenet.py"),
        "--config", str(config), "--checkpoint", str(checkpoint), "--run_id", args.run_id,
    ], cwd=SAM_ROAD, check=True)
    deepglobe_cmd = [
        sys.executable, str(PROJECT / "scripts" / "evaluate_deepglobe.py"),
        "--config", str(config), "--checkpoint", str(checkpoint), "--run_id", args.run_id,
        "--output_dir", str(SAM_ROAD / "save" / f"deepglobe_{args.run_id}"),
    ]
    if args.deepglobe_limit:
        deepglobe_cmd.extend(["--limit", str(args.deepglobe_limit)])
    subprocess.run(deepglobe_cmd, cwd=SAM_ROAD, check=True)


if __name__ == "__main__":
    main()

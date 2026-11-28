"""Runs controlled ablations comparing DLinkNet34 vs ConvNeXtFPNTopo and topology losses."""

from __future__ import annotations

import argparse
import copy
import json
import os
import os.path as osp
import sys

# Ensure repo root is importable when running `python3 scripts/run_ablation.py`
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from road_topo_net.evaluate import evaluate_checkpoint
from road_topo_net.train import load_config, train_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run road topology model & loss ablations.")
    parser.add_argument("--base_config", default="configs/smoke_mps.yaml", help="Base YAML config.")
    parser.add_argument("--output_dir", default="outputs/ablation", help="Output folder.")
    parser.add_argument("--device", default="auto", help="Device override.")
    args = parser.parse_args()

    base_cfg = load_config(args.base_config)
    variants = [
        {
            "experiment_name": "ablation_1_dlinknet_bce_dice",
            "model": {"name": "dlinknet34_topo", "pretrained_backbone": False, "use_topo_head": False},
            "loss": {"w_road": 1.0, "w_cldice": 0.0, "w_kp": 0.25, "w_orient": 0.0, "w_edge": 0.0},
        },
        {
            "experiment_name": "ablation_2_dlinknet_cldice_orient",
            "model": {"name": "dlinknet34_topo", "pretrained_backbone": False, "use_topo_head": True},
            "loss": {"w_road": 1.0, "w_cldice": 0.5, "w_kp": 0.5, "w_orient": 0.5, "w_edge": 0.5},
        },
        {
            "experiment_name": "ablation_3_convnext_fpn_topo",
            "model": {"name": "convnext_fpn_topo", "pretrained_backbone": False, "use_topo_head": True},
            "loss": {"w_road": 1.0, "w_cldice": 0.5, "w_kp": 0.5, "w_orient": 0.5, "w_edge": 0.5},
        },
    ]

    os.makedirs(args.output_dir, exist_ok=True)
    summaries = []
    for var in variants:
        cfg = copy.deepcopy(base_cfg)
        cfg["experiment_name"] = var["experiment_name"]
        cfg["model"].update(var["model"])
        cfg["loss"] = var["loss"]

        train_row = train_from_config(cfg, device_override=args.device)
        eval_out = evaluate_checkpoint(
            cfg,
            checkpoint_path=train_row["checkpoint"],
            output_dir=osp.join(args.output_dir, var["experiment_name"]),
            device_override=args.device,
        )
        summaries.append({"train": train_row, "eval": eval_out})

    json_path = osp.join(args.output_dir, "ablation_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    md_lines = [
        "# Ablation Summary",
        "",
        "| Variant | Model | IoU | clDice | TOPO F1 (No Bridge) | TOPO F1 (Orientation Bridge) | Wall (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for item in summaries:
        tr = item["train"]
        ev = item["eval"]
        iou = ev["pixel_metrics"].get("iou", 0.0)
        cl = ev["cldice_metrics"].get("cldice", 0.0)
        tf_raw = ev["graph_topo_without_gap_bridging"].get("topo_f1", 0.0)
        tf_br = ev["graph_topo_with_gap_bridging"].get("topo_f1", 0.0)
        md_lines.append(
            f"| {tr['experiment']} | `{tr['model']}` | {iou:.4f} | {cl:.4f} | {tf_raw:.4f} | {tf_br:.4f} | {tr['wall_seconds']} |"
        )

    md_path = osp.join(args.output_dir, "ablation_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()

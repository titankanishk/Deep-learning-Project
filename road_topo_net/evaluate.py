"""Evaluation script: segmentation, clDice, TOPO graph F1, gap-bridging delta, and error stratification."""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import pickle
from typing import Any

import numpy as np
import torch

from road_topo_net.datasets import build_dataloaders
from road_topo_net.graph_extractor import extract_road_graph
from road_topo_net.metrics import (
    compute_cldice,
    compute_graph_topo_metrics,
    compute_pixel_metrics,
    stratify_errors,
)
from road_topo_net.models import build_model
from road_topo_net.train import load_config, select_device


def _aggregate_stratification(items: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for group in ("junction_degree", "curvature"):
        group_out: dict[str, dict[str, float | int]] = {}
        keys = items[0][group].keys() if items else []
        for k in keys:
            total_count = sum(it[group][k]["count"] for it in items)
            weighted_hits = sum(it[group][k]["count"] * it[group][k]["recall"] for it in items)
            group_out[k] = {
                "count": total_count,
                "recall": round(weighted_hits / max(total_count, 1), 4),
            }
        out[group] = group_out
    return out


@torch.no_grad()
def evaluate_checkpoint(
    cfg: dict[str, Any],
    checkpoint_path: str,
    output_dir: str,
    device_override: str = "auto",
    road_thresh: float = 0.45,
) -> dict[str, Any]:
    device = select_device(device_override if device_override != "auto" else cfg.get("device", "auto"))
    _, val_loader = build_dataloaders(cfg)

    model_cfg = cfg["model"]
    model = build_model(
        model_cfg["name"],
        pretrained_backbone=False,
        use_topo_head=bool(model_cfg.get("use_topo_head", True)),
        num_curve_samples=int(model_cfg.get("num_curve_samples", 16)),
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    os.makedirs(output_dir, exist_ok=True)
    graphs_dir = osp.join(output_dir, "pred_graphs")
    os.makedirs(graphs_dir, exist_ok=True)

    pixel_rows: list[dict[str, float]] = []
    cldice_rows: list[dict[str, float]] = []
    topo_no_bridge_rows: list[dict[str, float]] = []
    topo_bridge_rows: list[dict[str, float]] = []
    strat_rows: list[dict[str, Any]] = []

    for batch in val_loader:
        images = batch["image"].to(device)
        outputs = model(images)

        road_probs = torch.sigmoid(outputs["road_logits"]).cpu().numpy()[:, 0]
        kp_probs = torch.sigmoid(outputs["keypoint_logits"]).cpu().numpy()[:, 0]
        orient_vecs = outputs["orientation_vec"].cpu().numpy()

        gts = batch["road_mask"].numpy()[:, 0]
        for idx, tile_id in enumerate(batch["tile_id"]):
            rp = road_probs[idx]
            kp = kp_probs[idx]
            ov = orient_vecs[idx]
            gt_mask = gts[idx]
            gt_graph = batch["gt_graph"][idx]

            pixel_rows.append(compute_pixel_metrics(rp, gt_mask, thresh=road_thresh))
            cldice_rows.append(compute_cldice(rp, gt_mask, thresh=road_thresh))

            g_raw = extract_road_graph(
                rp, orient_vec=ov, keypoint_prob=kp, road_thresh=road_thresh, enable_gap_bridging=False
            )
            g_bridged = extract_road_graph(
                rp, orient_vec=ov, keypoint_prob=kp, road_thresh=road_thresh, enable_gap_bridging=True
            )

            with open(osp.join(graphs_dir, f"{tile_id}_pred_graph.p"), "wb") as f:
                pickle.dump(g_bridged, f)

            if gt_graph:
                topo_no_bridge_rows.append(compute_graph_topo_metrics(g_raw, gt_graph))
                topo_bridge_rows.append(compute_graph_topo_metrics(g_bridged, gt_graph))
                strat_rows.append(stratify_errors(g_bridged, gt_graph))

    def mean_dict(rows: list[dict[str, float]]) -> dict[str, float]:
        if not rows:
            return {}
        return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}

    summary = {
        "experiment": cfg.get("experiment_name", model_cfg["name"]),
        "model": model_cfg["name"],
        "dataset": cfg["dataset"]["type"],
        "num_tiles": len(pixel_rows),
        "pixel_metrics": mean_dict(pixel_rows),
        "cldice_metrics": mean_dict(cldice_rows),
        "graph_topo_without_gap_bridging": mean_dict(topo_no_bridge_rows),
        "graph_topo_with_gap_bridging": mean_dict(topo_bridge_rows),
        "error_stratification": _aggregate_stratification(strat_rows) if strat_rows else {},
    }

    summary_path = osp.join(output_dir, "eval_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained road topology checkpoint.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", required=True, help="Path to trained best.pt checkpoint.")
    parser.add_argument("--output_dir", default="outputs/eval_run", help="Directory for evaluation artifacts.")
    parser.add_argument("--device", default="auto", help="Device override.")
    parser.add_argument("--road_thresh", type=float, default=0.45, help="Road probability threshold.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary = evaluate_checkpoint(
        cfg,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        device_override=args.device,
        road_thresh=args.road_thresh,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

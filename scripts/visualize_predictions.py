"""Generates 4-panel visual comparisons of RGB, GT graph, Orientation field, and Extracted graph."""

from __future__ import annotations

import argparse
import os
import os.path as osp
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from road_topo_net.datasets import build_dataloaders
from road_topo_net.graph_extractor import AdjGraph, extract_road_graph
from road_topo_net.models import build_model
from road_topo_net.train import load_config, select_device


def _plot_graph(ax: plt.Axes, graph: AdjGraph, color: str = "cyan", lw: float = 1.6) -> None:
    seen = set()
    for u, nbrs in graph.items():
        for v in nbrs:
            ek = tuple(sorted((u, v)))
            if ek in seen:
                continue
            seen.add(ek)
            ax.plot([u[1], v[1]], [u[0], v[0]], color=color, linewidth=lw)
    if graph:
        pts = np.array(list(graph.keys()))
        ax.scatter(pts[:, 1], pts[:, 0], s=8, c="yellow", zorder=4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize predicted road masks, orientation, and graphs.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint best.pt.")
    parser.add_argument("--output_dir", default="outputs/visuals", help="Directory for output PNGs.")
    parser.add_argument("--num_samples", type=int, default=4, help="Number of validation samples to plot.")
    parser.add_argument("--device", default="auto", help="Device override.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = select_device(args.device if args.device != "auto" else cfg.get("device", "auto"))
    _, val_loader = build_dataloaders(cfg)

    model_cfg = cfg["model"]
    model = build_model(
        model_cfg["name"],
        pretrained_backbone=False,
        use_topo_head=bool(model_cfg.get("use_topo_head", True)),
        num_curve_samples=int(model_cfg.get("num_curve_samples", 16)),
    ).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    os.makedirs(args.output_dir, exist_ok=True)
    saved = 0
    with torch.no_grad():
        for batch in val_loader:
            outputs = model(batch["image"].to(device))
            road_probs = torch.sigmoid(outputs["road_logits"]).cpu().numpy()[:, 0]
            kp_probs = torch.sigmoid(outputs["keypoint_logits"]).cpu().numpy()[:, 0]
            orient_vecs = outputs["orientation_vec"].cpu().numpy()

            for i, tile_id in enumerate(batch["tile_id"]):
                if saved >= args.num_samples:
                    return
                rgb = batch["image_rgb"][i]
                gt_mask = batch["road_mask"][i, 0].numpy()
                gt_graph = batch["gt_graph"][i]
                rp = road_probs[i]
                ov = orient_vecs[i]
                pred_graph = extract_road_graph(rp, orient_vec=ov, keypoint_prob=kp_probs[i])

                fig, axes = plt.subplots(1, 4, figsize=(16, 4))
                axes[0].imshow(rgb)
                axes[0].set_title(f"{tile_id} RGB")

                axes[1].imshow(rgb)
                axes[1].imshow(gt_mask, alpha=0.35, cmap="Reds")
                _plot_graph(axes[1], gt_graph, color="lime")
                axes[1].set_title("GT Mask + Graph")

                axes[2].imshow(rp, cmap="magma", vmin=0, vmax=1)
                step = 12
                yy, xx = np.mgrid[step // 2 : rp.shape[0] : step, step // 2 : rp.shape[1] : step]
                mask = rp[yy, xx] > 0.45
                theta = 0.5 * np.arctan2(ov[1, yy[mask], xx[mask]], ov[0, yy[mask], xx[mask]])
                u = np.cos(theta)
                v = np.sin(theta)
                if np.any(mask):
                    axes[2].quiver(
                        xx[mask], yy[mask], u, -v, color="cyan", scale=18, headwidth=0, pivot="middle"
                    )
                axes[2].set_title("Pred Prob + Orientation")

                axes[3].imshow(rgb)
                _plot_graph(axes[3], pred_graph, color="cyan")
                axes[3].set_title("Extracted Graph")

                for ax in axes:
                    ax.axis("off")
                plt.tight_layout()
                out_path = osp.join(args.output_dir, f"{tile_id}_panel.png")
                fig.savefig(out_path, dpi=140)
                plt.close(fig)
                print(f"Saved {out_path}")
                saved += 1


if __name__ == "__main__":
    main()

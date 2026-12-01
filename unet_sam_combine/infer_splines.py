"""
infer_splines.py
================
Inference, Spline Curve Fitting, and GeoJSON Vector Export for Road Networks:
  1. Runs SAM 2 + UNet+++ + TopoNet model on satellite images.
  2. Extracts predicted control-point vertices and connects edges (edge_prob > 0.5).
  3. Decomposes the predicted graph at junction nodes (degree != 2) into ordered road polylines.
  4. Arc-length resamples and fits smooth cubic splines (scipy.interpolate.splprep / splev)
     while strictly preserving junction coordinates.
  5. Exports:
     - Vector road lines in GeoJSON / JSON format per tile.
     - 4-Panel visual comparisons:
       (1) Original Satellite Image
       (2) Predicted UNet+++ Road Segmentation Mask
       (3) Predicted Control Points & Graph Edges
       (4) Final Smooth Cubic Spline Curves overlaid on Satellite Image

Usage:
    # Run on sample test images:
    python infer_splines.py --checkpoint runs/sam2_unet3plus_road/phase_2/best.pth --split test --max_images 5

    # Run on a single satellite image:
    python infer_splines.py --checkpoint runs/sam2_unet3plus_road/phase_2/best.pth --image deep_globe/train/100034_sat.jpg
"""

import argparse
import glob
import json
import os
import os.path as osp
import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from graph_utils import (
    decompose_graph_into_branches,
    fit_cubic_spline,
    resample_polyline_arclength,
)
from model import build_sam2_unet3plus_model

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def load_inference_model(checkpoint_path, device, model_cfg="tiny", top_k=512):
    if not osp.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    print(f"[infer_splines] Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("state_dict", ckpt)

    model = build_sam2_unet3plus_model(
        freeze_backbone=False, model_cfg=model_cfg, topo_top_k=top_k
    ).to(device)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def process_single_image(model, image_path, device, kp_threshold=0.3, edge_threshold=0.5, step_px=24.0):
    """
    Runs model inference, graph extraction, and spline fitting on a single satellite image.
    """
    # 1. Load and normalize image
    img_pil = Image.open(image_path).convert("RGB")
    orig_np = np.array(img_pil, dtype=np.uint8)
    h, w = orig_np.shape[:2]

    img_tensor = TF.to_tensor(img_pil)
    img_tensor = TF.normalize(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    img_tensor = img_tensor.unsqueeze(0).to(device)

    # 2. Model Forward Pass
    with torch.no_grad():
        dense_out = model.forward_dense(img_tensor)
        seg_prob = torch.sigmoid(dense_out["seg_logits"])[0, 0]
        kp_prob = torch.sigmoid(dense_out["keypoint_logits"])[0, 0]
        feat_1024 = dense_out["feat_1024"][0]

        # Candidate control points via NMS
        cand_pts = model.topo_head.extract_control_points_nms(
            kp_prob,
            threshold=kp_threshold,
            min_dist=8,
            max_points=model.topo_head.top_k,
        )

        cand_pts_np = cand_pts.cpu().numpy()
        pred_edges = []

        if len(cand_pts) >= 2:
            tree = cKDTree(cand_pts_np)
            pairs = tree.query_pairs(r=80.0, output_type="ndarray")
            if len(pairs) > 0:
                pairs_tensor = torch.from_numpy(pairs).long().to(device)
                node_feats = model.topo_head.sample_node_features(feat_1024, cand_pts)
                edge_logits = model.topo_head.forward_pairs(node_feats, cand_pts, pairs_tensor)
                connected = (torch.sigmoid(edge_logits) > edge_threshold).cpu().numpy()
                pred_edges = pairs[connected]

    pred_mask_np = (seg_prob.cpu().numpy() > 0.5).astype(np.uint8)

    # 3. Decompose Graph into Branches and Fit Cubic Splines
    branches = decompose_graph_into_branches(cand_pts_np, pred_edges)
    spline_curves = []

    for branch in branches:
        if len(branch) < 2:
            continue
        # Resample along arc length
        resampled_branch = resample_polyline_arclength(branch, step_px=step_px)
        # Fit smooth cubic B-spline
        spline_pts = fit_cubic_spline(resampled_branch, num_samples=max(20, len(resampled_branch) * 5))
        spline_curves.append(spline_pts)

    return {
        "orig_image": orig_np,
        "pred_mask": pred_mask_np,
        "vertices": cand_pts_np,
        "edges": pred_edges,
        "spline_curves": spline_curves,
        "height": h,
        "width": w,
    }


def export_geojson(spline_curves, out_path):
    """
    Exports predicted spline curves to GeoJSON format.
    """
    features = []
    for curve in spline_curves:
        coords = [[float(pt[0]), float(pt[1])] for pt in curve]
        feature = {
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": coords,
            },
            "properties": {
                "num_points": len(coords),
            },
        }
        features.append(feature)

    geojson_dict = {
        "type": "FeatureCollection",
        "features": features,
    }

    with open(out_path, "w") as f:
        json.dump(geojson_dict, f, indent=2)


def render_4panel_visualization(orig_img, pred_mask, vertices, edges, spline_curves, save_path):
    """
    Renders 4-panel visual comparison:
    (1) Satellite Image
    (2) Predicted UNet+++ Road Segmentation Mask
    (3) Predicted Control Points & Graph Edges
    (4) Final Fitted Cubic Spline Curves
    """
    h, w = orig_img.shape[:2]
    canvas = np.zeros((h, w * 4, 3), dtype=np.uint8)

    # Panel 1: Original Image
    canvas[:, :w, :] = orig_img

    # Panel 2: Predicted Segmentation Mask
    mask_3c = np.stack([pred_mask * 255] * 3, axis=-1)
    canvas[:, w:2*w, :] = mask_3c

    # Panel 3: Predicted Graph (Edges in cyan, Vertices in red)
    graph_overlay = orig_img.copy()
    if len(edges) > 0 and len(vertices) > 0:
        for u, v in edges:
            if u < len(vertices) and v < len(vertices):
                pt1 = (int(round(vertices[u][0])), int(round(vertices[u][1])))
                pt2 = (int(round(vertices[u][0])), int(round(vertices[u][1])))
                pt2_v = (int(round(vertices[v][0])), int(round(vertices[v][1])))
                cv2.line(graph_overlay, pt1, pt2_v, (255, 255, 0), 2)

    if len(vertices) > 0:
        for vx, vy in vertices:
            cv2.circle(graph_overlay, (int(round(vx)), int(round(vy))), 4, (0, 0, 255), -1)

    canvas[:, 2*w:3*w, :] = graph_overlay

    # Panel 4: Smooth Cubic Spline Curves (neon green)
    spline_overlay = orig_img.copy()
    for curve in spline_curves:
        pts = np.round(curve).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(spline_overlay, [pts], isClosed=False, color=(0, 255, 0), thickness=3)

    canvas[:, 3*w:4*w, :] = spline_overlay

    # Add Text Titles
    titles = [
        "1. Satellite Input",
        "2. UNet+++ Road Mask",
        "3. Control Points & Graph",
        "4. Fitted Cubic Splines",
    ]
    for i, t in enumerate(titles):
        cv2.putText(canvas, t, (i * w + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)

    Image.fromarray(canvas).save(save_path)


def main():
    parser = argparse.ArgumentParser(description="SAM 2 + UNet+++ + SAM-Road Spline Curve Inference")
    parser.add_argument("--checkpoint", required=True, type=str,
                        help="Path to trained model checkpoint")
    parser.add_argument("--data_dir", default="./deep_globe", type=str)
    parser.add_argument("--split", default="valid", choices=["valid", "test", "train"])
    parser.add_argument("--image", default=None, type=str,
                        help="Single image path (overrides --split)")
    parser.add_argument("--out_dir", default="./predictions_splines", type=str)
    parser.add_argument("--kp_threshold", default=0.3, type=float)
    parser.add_argument("--edge_threshold", default=0.5, type=float)
    parser.add_argument("--step_px", default=24.0, type=float)
    parser.add_argument("--max_images", default=10, type=int)
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--model_cfg", default="tiny", choices=["tiny", "small"],
                        help="Must match the architecture used for training.")
    parser.add_argument("--top_k", default=512, type=int,
                        help="Maximum NMS control points before radius-pair construction.")
    args = parser.parse_args()

    # Auto-resolve paths if running from within 'unet_sam_combine'
    if not osp.exists(args.data_dir) and osp.exists(osp.join("..", args.data_dir)):
        args.data_dir = osp.join("..", args.data_dir)
    if not osp.exists(args.checkpoint) and osp.exists(osp.join("..", args.checkpoint)):
        args.checkpoint = osp.join("..", args.checkpoint)

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    print(f"[infer_splines] Using device: {device}")

    model = load_inference_model(args.checkpoint, device, args.model_cfg, args.top_k)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.image:
        image_paths = [args.image]
    else:
        folder = "train" if args.split in ["valid", "train"] else "test"
        all_imgs = sorted(glob.glob(osp.join(args.data_dir, folder, "*_sat.jpg")))
        if args.split == "valid":
            # 20% validation split
            import random
            rng = random.Random(42)
            indices = list(range(len(all_imgs)))
            rng.shuffle(indices)
            val_idx = indices[int(len(indices) * 0.8):]
            image_paths = [all_imgs[i] for i in val_idx]
        else:
            image_paths = all_imgs

        if args.max_images > 0:
            image_paths = image_paths[:args.max_images]

    print(f"[infer_splines] Processing {len(image_paths)} image(s)...")

    for idx, img_path in enumerate(image_paths):
        stem = osp.basename(img_path).replace("_sat.jpg", "")
        print(f"[{idx+1}/{len(image_paths)}] Inferring {stem}...")

        res = process_single_image(
            model=model,
            image_path=img_path,
            device=device,
            kp_threshold=args.kp_threshold,
            edge_threshold=args.edge_threshold,
            step_px=args.step_px,
        )

        # Export GeoJSON
        geojson_path = osp.join(args.out_dir, f"{stem}_splines.geojson")
        export_geojson(res["spline_curves"], geojson_path)

        # Export 4-panel visual comparison
        vis_path = osp.join(args.out_dir, f"{stem}_comparison.png")
        render_4panel_visualization(
            orig_img=res["orig_image"],
            pred_mask=res["pred_mask"],
            vertices=res["vertices"],
            edges=res["edges"],
            spline_curves=res["spline_curves"],
            save_path=vis_path,
        )

    print(f"\n✓ Spline inference complete! Outputs saved in: {osp.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()

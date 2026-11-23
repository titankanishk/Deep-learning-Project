"""
evaluate.py
===========
Comprehensive Evaluation Script for SAM 2 + UNet+++ + SAM-Road (TopoNet).
Outputs:
  1. Exact Pixel Segmentation Report (mIoU, Road IoU, Background IoU, Accuracy, Road Precision/Recall/F1)
  2. Graph & Topology Metrics (Keypoint Precision/Recall/F1, Edge Precision/Recall/F1, Topological Score)
  3. Optional visual prediction comparison tiles.

Usage:
    python evaluate.py --checkpoint runs/sam2_unet3plus_road/phase_1/best.pth
    python evaluate.py --checkpoint runs/sam2_unet3plus_road/phase_2/best.pth --save_samples 10
"""

import argparse
import os
import os.path as osp
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
from tqdm import tqdm

from dataset import build_road_dataloaders
from model import build_sam2_unet3plus_model
from metrics import StreamSegMetrics


def load_evaluation_model(checkpoint_path, device):
    if not osp.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    print(f"[evaluate] Loading checkpoint from: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("state_dict", ckpt)

    model = build_sam2_unet3plus_model(freeze_backbone=False).to(device)
    model.load_state_dict(state, strict=False)
    model.eval()
    print(f"✓ Model successfully loaded (epoch {ckpt.get('epoch', 'N/A')}) on {device}")
    return model


def evaluate_keypoint_metrics(pred_pts, gt_pts, threshold_px=15.0):
    """
    Computes bipartite keypoint precision, recall, and F1 within threshold_px.
    """
    if len(pred_pts) == 0 and len(gt_pts) == 0:
        return 1.0, 1.0, 1.0
    if len(pred_pts) == 0:
        return 0.0, 0.0, 0.0
    if len(gt_pts) == 0:
        return 0.0, 0.0, 0.0

    # Match predictions to ground truth
    gt_tree = cKDTree(gt_pts)
    dists_p2g, _ = gt_tree.query(pred_pts)
    matched_preds = (dists_p2g <= threshold_px).sum()
    precision = matched_preds / len(pred_pts)

    # Match ground truth to predictions
    pred_tree = cKDTree(pred_pts)
    dists_g2p, _ = pred_tree.query(gt_pts)
    matched_gts = (dists_g2p <= threshold_px).sum()
    recall = matched_gts / len(gt_pts)

    if (precision + recall) > 0:
        f1 = (2.0 * precision * recall) / (precision + recall)
    else:
        f1 = 0.0

    return precision, recall, f1


def save_visual_sample(image_tensor, gt_mask_tensor, pred_mask_np, pred_pts_np, pred_edges, save_path):
    """
    Saves a 4-panel visual validation comparison:
    [Satellite Image | Ground Truth Mask | Predicted Seg Mask | Predicted Road Graph Overlay]
    """
    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 1, 3)
    img_np = image_tensor.cpu().permute(1, 2, 0).numpy()
    img_np = np.clip((img_np * std + mean) * 255.0, 0, 255).astype(np.uint8)

    h, w, _ = img_np.shape
    gt_np = (gt_mask_tensor.squeeze().cpu().numpy() * 255).astype(np.uint8)
    pred_np = (pred_mask_np * 255).astype(np.uint8)

    canvas = np.zeros((h, w * 4, 3), dtype=np.uint8)
    canvas[:, :w, :] = img_np
    canvas[:, w:2*w, :] = np.stack([gt_np] * 3, axis=-1)
    canvas[:, 2*w:3*w, :] = np.stack([pred_np] * 3, axis=-1)

    # Panel 4: Graph Overlay on satellite image
    overlay = img_np.copy()
    import cv2
    # Draw edges
    if len(pred_edges) > 0 and len(pred_pts_np) > 0:
        for u, v in pred_edges:
            if u < len(pred_pts_np) and v < len(pred_pts_np):
                pt1 = (int(round(pred_pts_np[u][0])), int(round(pred_pts_np[u][1])))
                pt2 = (int(round(pred_pts_np[v][0])), int(round(pred_pts_np[v][1])))
                cv2.line(overlay, pt1, pt2, (0, 255, 255), 2)

    # Draw vertices
    if len(pred_pts_np) > 0:
        for vx, vy in pred_pts_np:
            cv2.circle(overlay, (int(round(vx)), int(round(vy))), 3, (255, 0, 0), -1)

    canvas[:, 3*w:4*w, :] = overlay
    Image.fromarray(canvas).save(save_path)


def evaluate(args):
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    print(f"[evaluate] Using evaluation device: {device}")

    model = load_evaluation_model(args.checkpoint, device)

    # DataLoaders
    train_loader, val_loader = build_road_dataloaders(
        data_root=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        split_ratio=0.8,
        seed=42,
        cache_dir=args.cache_dir,
        max_samples=args.max_samples,
    )

    eval_loader = val_loader if args.split == "valid" else train_loader
    print(f"[evaluate] Evaluating on '{args.split}' split ({len(eval_loader.dataset)} tiles)...")

    seg_metrics = StreamSegMetrics(n_classes=2)
    seg_metrics.reset()

    # Pixel confusion counters
    tp_pixel = 0
    fp_pixel = 0
    fn_pixel = 0

    # Keypoint & topology statistics
    kp_precisions = []
    kp_recalls = []
    kp_f1s = []

    edge_precisions = []
    edge_recalls = []
    edge_f1s = []

    if args.save_samples > 0:
        os.makedirs(args.out_dir, exist_ok=True)

    saved_count = 0

    with torch.no_grad():
        for batch in tqdm(eval_loader, desc=f"Evaluating {args.split}"):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            gt_verts = batch["vertices"]
            gt_edges = batch["edges"]

            dense_out = model.forward_dense(images)
            seg_probs = torch.sigmoid(dense_out["seg_logits"])
            pred_masks = (seg_probs > 0.5).long()

            kp_probs = torch.sigmoid(dense_out["keypoint_logits"])
            feat_1024 = dense_out["feat_1024"]

            B = images.shape[0]
            for b in range(B):
                pred_m_np = pred_masks[b, 0].cpu().numpy()
                gt_m_np = masks[b, 0].cpu().long().numpy()

                # Update pixel metrics
                seg_metrics.update(gt_m_np[None, ...], pred_m_np[None, ...])
                road_p = (pred_m_np == 1)
                road_t = (gt_m_np == 1)
                tp_pixel += int(np.logical_and(road_p, road_t).sum())
                fp_pixel += int(np.logical_and(road_p, ~road_t).sum())
                fn_pixel += int(np.logical_and(~road_p, road_t).sum())

                # Extract candidate control-points from keypoint heatmap
                cand_pts = model.topo_head.extract_control_points_nms(
                    kp_probs[b, 0],
                    threshold=args.kp_threshold,
                    min_dist=8,
                    max_points=400,
                )
                cand_pts_np = cand_pts.cpu().numpy()
                gt_pts_np = gt_verts[b].cpu().numpy()

                kp_p, kp_r, kp_f = evaluate_keypoint_metrics(cand_pts_np, gt_pts_np, threshold_px=15.0)
                kp_precisions.append(kp_p)
                kp_recalls.append(kp_r)
                kp_f1s.append(kp_f)

                # Predict topology edges if points are extracted
                pred_edges = []
                if len(cand_pts) >= 2:
                    tree = cKDTree(cand_pts_np)
                    pairs = tree.query_pairs(r=80.0, output_type="ndarray")
                    if len(pairs) > 0:
                        pairs_tensor = torch.from_numpy(pairs).long().to(device)
                        node_feats = model.topo_head.sample_node_features(feat_1024[b], cand_pts)
                        edge_logits = model.topo_head.forward_pairs(node_feats, cand_pts, pairs_tensor)
                        connected = (torch.sigmoid(edge_logits) > 0.5).cpu().numpy()
                        pred_edges = pairs[connected]

                # Compare with ground-truth edges
                gt_edges_np = gt_edges[b].cpu().numpy()
                if len(pred_edges) > 0 and len(gt_edges_np) > 0:
                    # Match edges by midpoint proximity
                    pred_mid = (cand_pts_np[pred_edges[:, 0]] + cand_pts_np[pred_edges[:, 1]]) / 2.0
                    gt_mid = (gt_pts_np[gt_edges_np[:, 0]] + gt_pts_np[gt_edges_np[:, 1]]) / 2.0
                    e_tree = cKDTree(gt_mid)
                    dists, _ = e_tree.query(pred_mid)
                    ep = (dists <= 20.0).sum() / len(pred_edges)
                    g_tree = cKDTree(pred_mid)
                    d_gt, _ = g_tree.query(gt_mid)
                    er = (d_gt <= 20.0).sum() / len(gt_edges_np)
                    ef = (2 * ep * er) / (ep + er) if (ep + er) > 0 else 0.0
                elif len(pred_edges) == 0 and len(gt_edges_np) == 0:
                    ep, er, ef = 1.0, 1.0, 1.0
                else:
                    ep, er, ef = 0.0, 0.0, 0.0

                edge_precisions.append(ep)
                edge_recalls.append(er)
                edge_f1s.append(ef)

                if args.save_samples > 0 and saved_count < args.save_samples:
                    out_path = osp.join(args.out_dir, f"val_sample_{saved_count+1:03d}.png")
                    save_visual_sample(images[b], masks[b], pred_m_np, cand_pts_np, pred_edges, out_path)
                    saved_count += 1

    # Compile Pixel & Graph Metrics
    pixel_res = seg_metrics.get_results()
    miou = pixel_res.get("Mean IoU", 0.0)
    class_iou = pixel_res.get("Class IoU", {})
    bg_iou = class_iou.get(0, 0.0)
    road_iou = class_iou.get(1, 0.0)
    overall_acc = pixel_res.get("Overall Acc", 0.0)

    road_prec = tp_pixel / (tp_pixel + fp_pixel) if (tp_pixel + fp_pixel) > 0 else 0.0
    road_rec = tp_pixel / (tp_pixel + fn_pixel) if (tp_pixel + fn_pixel) > 0 else 0.0
    road_f1 = (2 * road_prec * road_rec) / (road_prec + road_rec) if (road_prec + road_rec) > 0 else 0.0

    mean_kp_prec = np.mean(kp_precisions) if kp_precisions else 0.0
    mean_kp_rec = np.mean(kp_recalls) if kp_recalls else 0.0
    mean_kp_f1 = np.mean(kp_f1s) if kp_f1s else 0.0

    mean_edge_prec = np.mean(edge_precisions) if edge_precisions else 0.0
    mean_edge_rec = np.mean(edge_recalls) if edge_recalls else 0.0
    mean_edge_f1 = np.mean(edge_f1s) if edge_f1s else 0.0

    topo_score = (mean_kp_f1 + mean_edge_f1) / 2.0

    # Print Exact Formatted Report
    print("\n" + "=" * 55)
    print("         DEEPGLOBE ROAD EXTRACTION EVALUATION REPORT")
    print("=" * 55)
    print(f" Checkpoint           : {args.checkpoint}")
    print(f" Split Evaluated      : {args.split} ({len(eval_loader.dataset)} images)")
    print("-" * 55)
    print(f" Mean IoU (mIoU)      : {miou * 100:.2f}%")
    print(f" Road IoU (Class 1)   : {road_iou * 100:.2f}%")
    print(f" Background IoU (0)   : {bg_iou * 100:.2f}%")
    print(f" Overall Pixel Acc    : {overall_acc * 100:.2f}%")
    print("-" * 55)
    print(f" Road Precision       : {road_prec * 100:.2f}%")
    print(f" Road Recall          : {road_rec * 100:.2f}%")
    print(f" Road F1-Score (Dice) : {road_f1 * 100:.2f}%")
    print("-" * 55)
    print(f" Keypoint Precision   : {mean_kp_prec * 100:.2f}%")
    print(f" Keypoint Recall      : {mean_kp_rec * 100:.2f}%")
    print(f" Keypoint F1-Score    : {mean_kp_f1 * 100:.2f}%")
    print(f" Edge Precision       : {mean_edge_prec * 100:.2f}%")
    print(f" Edge Recall          : {mean_edge_rec * 100:.2f}%")
    print(f" Edge F1-Score        : {mean_edge_f1 * 100:.2f}%")
    print(f" Topological Score    : {topo_score * 100:.2f}%")
    print("=" * 55)

    if args.save_samples > 0:
        print(f"✓ Saved {saved_count} evaluation prediction panels to: {osp.abspath(args.out_dir)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SAM 2 + UNet+++ + SAM-Road Model")
    parser.add_argument("--checkpoint", required=True, type=str,
                        help="Path to .pth checkpoint")
    parser.add_argument("--data_dir", default="./deep_globe", type=str)
    parser.add_argument("--cache_dir", default="./deep_globe/cached_graphs", type=str)
    parser.add_argument("--split", default="valid", choices=["valid", "train"])
    parser.add_argument("--batch_size", default=2, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--kp_threshold", default=0.3, type=float)
    parser.add_argument("--max_samples", default=-1, type=int)
    parser.add_argument("--save_samples", default=10, type=int)
    parser.add_argument("--out_dir", default="./runs/sam2_unet3plus_road/eval_results", type=str)
    parser.add_argument("--device", default="cuda", type=str)

    args = parser.parse_args()

    # Auto-resolve paths if running from within 'unet_sam_combine'
    if not osp.exists(args.checkpoint) and osp.exists(osp.join("..", args.checkpoint)):
        args.checkpoint = osp.join("..", args.checkpoint)
    if not osp.exists(args.data_dir) and osp.exists(osp.join("..", args.data_dir)):
        args.data_dir = osp.join("..", args.data_dir)
    if not osp.exists(args.cache_dir) and osp.exists(osp.join("..", args.cache_dir)):
        args.cache_dir = osp.join("..", args.cache_dir)
    elif not osp.exists(osp.dirname(args.cache_dir)) and osp.exists(osp.join("..", osp.dirname(args.cache_dir))):
        args.cache_dir = osp.join("..", args.cache_dir)
    evaluate(args)

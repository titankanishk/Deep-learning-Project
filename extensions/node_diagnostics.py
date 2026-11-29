"""Validation diagnostics comparing sampled training nodes with mask NMS nodes."""

import numpy as np
from scipy.spatial.distance import cdist

import graph_extraction


def node_set_discrepancy(mask_scores, train_points, config, match_radius=4.0, point_counts=None):
    """Return symmetric Chamfer distance and match precision/recall/F1.

    Args:
        mask_scores: [B, H, W, 2] probabilities in keypoint, road channel order.
        train_points: [B, N, 2] sampled points in local (x, y) pixel coordinates.
    """
    chamfers, precisions, recalls = [], [], []
    masks = mask_scores.detach().float().cpu().numpy()
    points = train_points.detach().float().cpu().numpy()
    counts = point_counts.detach().cpu().numpy() if point_counts is not None else None
    patch_size = masks.shape[1]

    for image_idx, (pred_masks, sampled) in enumerate(zip(masks, points)):
        pred_nodes = graph_extraction.extract_graph_points(
            np.clip(pred_masks[..., 0] * 255.0, 0, 255).astype(np.uint8),
            np.clip(pred_masks[..., 1] * 255.0, 0, 255).astype(np.uint8),
            config,
        ).astype(np.float32)
        train_nodes = sampled[:int(counts[image_idx])] if counts is not None else sampled
        train_nodes = train_nodes[np.isfinite(train_nodes).all(axis=1)]

        if len(pred_nodes) == 0 and len(train_nodes) == 0:
            chamfers.append(0.0)
            precisions.append(1.0)
            recalls.append(1.0)
            continue
        if len(pred_nodes) == 0 or len(train_nodes) == 0:
            chamfers.append(float(patch_size))
            precisions.append(0.0)
            recalls.append(0.0)
            continue

        distances = cdist(train_nodes, pred_nodes)
        chamfers.append(float(distances.min(axis=1).mean() + distances.min(axis=0).mean()) / 2.0)
        matched_train = distances.min(axis=1) <= match_radius
        matched_pred = distances.min(axis=0) <= match_radius
        precisions.append(float(matched_pred.mean()))
        recalls.append(float(matched_train.mean()))

    precision = float(np.mean(precisions)) if precisions else 0.0
    recall = float(np.mean(recalls)) if recalls else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "node_chamfer": float(np.mean(chamfers)) if chamfers else 0.0,
        "node_match_precision": precision,
        "node_match_recall": recall,
        "node_match_f1": f1,
    }

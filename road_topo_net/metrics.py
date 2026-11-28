"""Segmentation, clDice, graph TOPO, and curvature/junction stratification metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from road_topo_net.graph_extractor import AdjGraph


def compute_pixel_metrics(
    pred_prob: np.ndarray,
    gt_mask: np.ndarray,
    thresh: float = 0.5,
) -> dict[str, float]:
    """Computes IoU, Precision, Recall, and F1 on binary road masks."""
    pred = pred_prob >= thresh
    gt = gt_mask > 0.5

    tp = float(np.logical_and(pred, gt).sum())
    fp = float(np.logical_and(pred, ~gt).sum())
    fn = float(np.logical_and(~pred, gt).sum())

    precision = tp / max(tp + fp, 1e-6)
    recall = tp / max(tp + fn, 1e-6)
    iou = tp / max(tp + fp + fn, 1e-6)
    f1 = (2.0 * precision * recall) / max(precision + recall, 1e-6)
    return {
        "iou": iou,
        "f1": f1,
        "precision": precision,
        "recall": recall,
    }


def compute_cldice(
    pred_prob: np.ndarray,
    gt_mask: np.ndarray,
    thresh: float = 0.5,
) -> dict[str, float]:
    """Computes hard-skeleton Centerline Dice (clDice) for connectivity evaluation."""
    pred = pred_prob >= thresh
    gt = gt_mask > 0.5

    if not np.any(pred) and not np.any(gt):
        return {"cldice": 1.0, "tprec": 1.0, "tsens": 1.0}
    if not np.any(pred) or not np.any(gt):
        return {"cldice": 0.0, "tprec": 0.0, "tsens": 0.0}

    skel_pred = skeletonize(pred)
    skel_gt = skeletonize(gt)

    tprec = float(np.logical_and(skel_pred, gt).sum()) / max(float(skel_pred.sum()), 1e-6)
    tsens = float(np.logical_and(skel_gt, pred).sum()) / max(float(skel_gt.sum()), 1e-6)
    cldice = (2.0 * tprec * tsens) / max(tprec + tsens, 1e-6)
    return {"cldice": cldice, "tprec": tprec, "tsens": tsens}


def _densify_graph_edges(graph: AdjGraph, step_px: float = 6.0) -> np.ndarray:
    """Samples evenly spaced `(y, x)` points along every undirected edge in `graph`."""
    pts: list[tuple[float, float]] = []
    seen = set()
    for u, nbrs in graph.items():
        for v in nbrs:
            ek = tuple(sorted((u, v)))
            if ek in seen:
                continue
            seen.add(ek)
            dist = math.hypot(v[0] - u[0], v[1] - u[1])
            n_steps = max(int(math.ceil(dist / step_px)) + 1, 2)
            for t in np.linspace(0.0, 1.0, n_steps):
                pts.append((u[0] + t * (v[0] - u[0]), u[1] + t * (v[1] - u[1])))
    if not pts:
        return np.zeros((0, 2), dtype=np.float32)
    return np.array(pts, dtype=np.float32)


def _match_point_sets(
    pred_pts: np.ndarray,
    gt_pts: np.ndarray,
    radius: float,
) -> tuple[float, float, float, int, int, int]:
    """Computes symmetric spatial precision, recall, F1 between two 2D point clouds."""
    if len(pred_pts) == 0 and len(gt_pts) == 0:
        return 1.0, 1.0, 1.0, 0, 0, 0
    if len(pred_pts) == 0:
        return 0.0, 0.0, 0.0, 0, 0, len(gt_pts)
    if len(gt_pts) == 0:
        return 0.0, 0.0, 0.0, 0, len(pred_pts), 0

    gt_tree = cKDTree(gt_pts)
    pred_tree = cKDTree(pred_pts)

    d_p2g, _ = gt_tree.query(pred_pts, k=1)
    d_g2p, _ = pred_tree.query(gt_pts, k=1)

    tp_p = int(np.sum(d_p2g <= radius))
    fp = int(len(pred_pts) - tp_p)
    tp_g = int(np.sum(d_g2p <= radius))
    fn = int(len(gt_pts) - tp_g)

    prec = tp_p / max(len(pred_pts), 1)
    rec = tp_g / max(len(gt_pts), 1)
    f1 = (2.0 * prec * rec) / max(prec + rec, 1e-6)
    return prec, rec, f1, tp_p, fp, fn


def compute_graph_topo_metrics(
    pred_graph: AdjGraph,
    gt_graph: AdjGraph,
    match_radius_px: float = 12.0,
    step_px: float = 6.0,
) -> dict[str, float]:
    """Computes TOPO-style edge centerline F1 and keypoint node F1."""
    pred_edge_pts = _densify_graph_edges(pred_graph, step_px=step_px)
    gt_edge_pts = _densify_graph_edges(gt_graph, step_px=step_px)
    t_prec, t_rec, t_f1, _, _, _ = _match_point_sets(pred_edge_pts, gt_edge_pts, match_radius_px)

    pred_kps = np.array([u for u, n in pred_graph.items() if len(n) != 2], dtype=np.float32)
    gt_kps = np.array([u for u, n in gt_graph.items() if len(n) != 2], dtype=np.float32)
    if pred_kps.ndim == 1:
        pred_kps = pred_kps.reshape(0, 2)
    if gt_kps.ndim == 1:
        gt_kps = gt_kps.reshape(0, 2)
    n_prec, n_rec, n_f1, _, _, _ = _match_point_sets(pred_kps, gt_kps, match_radius_px)

    return {
        "topo_precision": t_prec,
        "topo_recall": t_rec,
        "topo_f1": t_f1,
        "node_precision": n_prec,
        "node_recall": n_rec,
        "node_f1": n_f1,
    }


def stratify_errors(
    pred_graph: AdjGraph,
    gt_graph: AdjGraph,
    match_radius_px: float = 12.0,
) -> dict[str, Any]:
    """Stratifies recall across GT junction degree and polyline curvature bins."""
    pred_edge_pts = _densify_graph_edges(pred_graph, step_px=4.0)
    pred_tree = cKDTree(pred_edge_pts) if len(pred_edge_pts) > 0 else None

    pred_nodes = np.array(list(pred_graph.keys()), dtype=np.float32)
    if pred_nodes.ndim == 1:
        pred_nodes = pred_nodes.reshape(0, 2)
    pred_node_tree = cKDTree(pred_nodes) if len(pred_nodes) > 0 else None

    degree_bins: dict[str, list[bool]] = {
        "endpoint_deg1": [],
        "continuation_deg2": [],
        "junction_deg3plus": [],
    }
    curvature_bins: dict[str, list[bool]] = {
        "straight_lt15deg": [],
        "moderate_15_45deg": [],
        "sharp_ge45deg": [],
    }

    for u, nbrs in gt_graph.items():
        deg = len(nbrs)
        matched_node = False
        if pred_node_tree is not None:
            d, _ = pred_node_tree.query(np.array(u, dtype=np.float32), k=1)
            matched_node = bool(d <= match_radius_px)

        if deg == 1:
            degree_bins["endpoint_deg1"].append(matched_node)
        elif deg == 2:
            degree_bins["continuation_deg2"].append(matched_node)

            # Local turning angle at degree-2 vertex
            v1, v2 = nbrs[0], nbrs[1]
            vec1 = np.array([u[0] - v1[0], u[1] - v1[1]], dtype=np.float32)
            vec2 = np.array([v2[0] - u[0], v2[1] - u[1]], dtype=np.float32)
            n1, n2 = np.linalg.norm(vec1), np.linalg.norm(vec2)
            if n1 > 1e-4 and n2 > 1e-4:
                cos_ang = float(np.clip(np.dot(vec1, vec2) / (n1 * n2), -1.0, 1.0))
                turn_deg = math.degrees(math.acos(cos_ang))
                matched_edge = False
                if pred_tree is not None:
                    de, _ = pred_tree.query(np.array(u, dtype=np.float32), k=1)
                    matched_edge = bool(de <= match_radius_px)
                if turn_deg < 15.0:
                    curvature_bins["straight_lt15deg"].append(matched_edge)
                elif turn_deg < 45.0:
                    curvature_bins["moderate_15_45deg"].append(matched_edge)
                else:
                    curvature_bins["sharp_ge45deg"].append(matched_edge)
        elif deg >= 3:
            degree_bins["junction_deg3plus"].append(matched_node)

    def summarize(bins: dict[str, list[bool]]) -> dict[str, dict[str, float | int]]:
        out: dict[str, dict[str, float | int]] = {}
        for name, hits in bins.items():
            out[name] = {
                "count": len(hits),
                "recall": float(np.mean(hits)) if hits else 0.0,
            }
        return out

    return {
        "junction_degree": summarize(degree_bins),
        "curvature": summarize(curvature_bins),
    }

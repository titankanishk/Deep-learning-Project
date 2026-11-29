"""Curvature and junction error strata for post-test SpaceNet analysis."""

import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize


CURVATURE_BINS = {"straight": 0, "moderate": 1, "sharp": 2}
JUNCTION_BINS = {"endpoint": 1, "continuation": 2, "junction": 3}


def curvature_error_counts(gt_road, pred_road, junction_xy=(), neighborhood=6, dilation_radius=3):
    """Compare road masks near GT skeletons, binned by a local tangent-turn proxy."""
    gt = np.asarray(gt_road) > 0
    pred = np.asarray(pred_road) > 0
    skeleton = skeletonize(gt)
    junction_exclusion = np.zeros_like(gt, dtype=np.uint8)
    for x, y in junction_xy:
        cv2.circle(junction_exclusion, (int(round(x)), int(round(y))), 8, 1, -1)

    skeleton_yx = np.argwhere(skeleton)
    category_points = {name: [] for name in CURVATURE_BINS}
    # Sample every second centerline pixel to keep post-processing bounded.
    for y, x in skeleton_yx[::2]:
        if junction_exclusion[y, x]:
            continue
        y0, y1 = max(0, y - neighborhood), min(gt.shape[0], y + neighborhood + 1)
        x0, x1 = max(0, x - neighborhood), min(gt.shape[1], x + neighborhood + 1)
        local = np.argwhere(skeleton[y0:y1, x0:x1]) + np.asarray([y0, x0])
        if len(local) < 8:
            category_points["straight"].append((x, y))
            continue
        centered = local[:, ::-1].astype(np.float32) - np.asarray([x, y], dtype=np.float32)
        covariance = centered.T @ centered
        _, eigenvectors = np.linalg.eigh(covariance)
        axis = eigenvectors[:, -1]
        projection = centered @ axis
        before, after = centered[projection < -1], centered[projection > 1]
        if len(before) < 3 or len(after) < 3:
            turn = 0.0
        else:
            def major_axis(values):
                _, vecs = np.linalg.eigh(values.T @ values)
                return vecs[:, -1]
            va, vb = major_axis(before), major_axis(after)
            cosine = float(np.clip(abs(np.dot(va, vb)), 0.0, 1.0))
            turn = float(np.degrees(np.arccos(cosine)))
        name = "straight" if turn < 10 else "moderate" if turn < 30 else "sharp"
        category_points[name].append((x, y))

    result = {}
    for name, points in category_points.items():
        region = np.zeros_like(gt, dtype=np.uint8)
        for x, y in points:
            cv2.circle(region, (int(x), int(y)), dilation_radius, 1, -1)
        region = region.astype(bool)
        result[name] = {
            "tp": int(np.logical_and.reduce((pred, gt, region)).sum()),
            "fp": int(np.logical_and.reduce((pred, ~gt, region)).sum()),
            "fn": int(np.logical_and.reduce((~pred, gt, region)).sum()),
            "sampled_centerline_pixels": len(points),
        }
    return result


def junction_error_counts(gt_graph, pred_graph, tolerance=8.0):
    """Count node precision/recall by GT degree class in graph-file coordinates."""
    gt_nodes = np.asarray(list(gt_graph.keys()), dtype=np.float32).reshape(-1, 2)
    pred_nodes = np.asarray(list(pred_graph.keys()), dtype=np.float32).reshape(-1, 2)
    gt_degrees = np.asarray([len(neighbors) for neighbors in gt_graph.values()], dtype=np.int32)
    if not len(gt_nodes):
        return {name: {"tp": 0, "fp": int(len(pred_nodes)), "fn": 0} for name in JUNCTION_BINS}
    distances, nearest_gt = cKDTree(gt_nodes).query(pred_nodes) if len(pred_nodes) else (
        np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    )
    pred_class = np.where(gt_degrees[nearest_gt] >= 3, 3, gt_degrees[nearest_gt]) if len(pred_nodes) else np.zeros((0,), np.int32)
    gt_tree = cKDTree(pred_nodes) if len(pred_nodes) else None
    result = {}
    for name, degree in JUNCTION_BINS.items():
        if name == "junction":
            gt_mask = gt_degrees >= degree
            pred_mask = pred_class >= degree
        else:
            gt_mask = gt_degrees == degree
            pred_mask = pred_class == degree
        tp_pred = np.logical_and(pred_mask, distances <= tolerance)
        tp_gt = (gt_tree.query(gt_nodes[gt_mask], distance_upper_bound=tolerance)[0] <= tolerance
                 if np.any(gt_mask) and gt_tree is not None else np.zeros(int(gt_mask.sum()), dtype=bool))
        result[name] = {
            "tp": int(tp_pred.sum()),
            "fp": int(pred_mask.sum() - tp_pred.sum()),
            "fn": int(gt_mask.sum() - tp_gt.sum()),
            "gt_nodes": int(gt_mask.sum()),
            "pred_nodes_assigned": int(pred_mask.sum()),
        }
    return result


def summarize_counts(counts):
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {**counts, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}

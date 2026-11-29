"""Build topology supervision from inference-style NMS nodes and the GT graph."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

import graph_extraction


def build_on_policy_targets(mask_scores, gt_points, gt_edges, config):
    """Extract NMS nodes, snap to GT graph, and create unambiguous pair labels.

    `mask_scores` is [2,H,W] probabilities, and coordinates use local (x,y).
    Returns points [N,2], pairs [S,Q,2], labels [S,Q], valid [S,Q].
    """
    mask = np.asarray(mask_scores, dtype=np.float32)
    height, width = mask.shape[-2:]
    predicted = graph_extraction.extract_graph_points(
        np.clip(mask[0] * 255, 0, 255).astype(np.uint8),
        np.clip(mask[1] * 255, 0, 255).astype(np.uint8), config,
    ).astype(np.float32)

    edges = np.asarray(gt_edges, dtype=np.int64).reshape(-1, 2)
    edges = edges[(edges >= 0).all(axis=1)] if len(edges) else edges
    points = np.asarray(gt_points, dtype=np.float32).reshape(-1, 2)
    if len(edges):
        used = np.unique(edges.reshape(-1))
        remap = np.full(len(points), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        graph_points = points[used]
        graph_edges = remap[edges]
    else:
        graph_points = np.zeros((0, 2), np.float32)
        graph_edges = np.zeros((0, 2), np.int64)

    tau = float(config.get("SNAP_TAU", 8.0))
    source_count = int(config.get("TOPO_SAMPLE_NUM", 128))
    max_queries = int(config.get("MAX_NEIGHBOR_QUERIES", 16))
    neighbor_radius = float(config.get("NEIGHBOR_RADIUS", 64))
    ambiguity_px = float(config.get("AMBIGUITY_PX", 4.0))

    if len(predicted) and len(graph_points):
        snap_dist, snapped = cKDTree(graph_points).query(predicted, k=1)
        keep = snap_dist <= tau
        predicted, snapped = predicted[keep], snapped[keep].astype(np.int64)
        snap_dist = snap_dist[keep]
    else:
        predicted = np.zeros((0, 2), np.float32)
        snapped = np.zeros((0,), np.int64)
        snap_dist = np.zeros((0,), np.float32)

    # Keep the highest-confidence nodes if a noisy mask produces a very dense set.
    if len(predicted) > 512:
        confidence = mask[0, np.clip(np.rint(predicted[:, 1]).astype(int), 0, height - 1),
                          np.clip(np.rint(predicted[:, 0]).astype(int), 0, width - 1)]
        chosen = np.argsort(confidence)[-512:]
        predicted, snapped, snap_dist = predicted[chosen], snapped[chosen], snap_dist[chosen]

    if len(predicted) == 0:
        predicted = np.zeros((1, 2), dtype=np.float32)
    node_count = len(predicted)
    pairs = np.zeros((source_count, max_queries, 2), dtype=np.int64)
    labels = np.zeros((source_count, max_queries), dtype=bool)
    valid = np.zeros((source_count, max_queries), dtype=bool)
    pairs[..., 0] = np.arange(source_count)[:, None] % node_count
    pairs[..., 1] = pairs[..., 0]

    if len(snapped) < 2 or not len(graph_edges):
        return predicted, pairs, labels, valid

    edge_lengths = np.linalg.norm(graph_points[graph_edges[:, 0]] - graph_points[graph_edges[:, 1]], axis=1)
    rows = np.concatenate([graph_edges[:, 0], graph_edges[:, 1]])
    cols = np.concatenate([graph_edges[:, 1], graph_edges[:, 0]])
    weights = np.concatenate([edge_lengths, edge_lengths])
    adjacency = csr_matrix((weights, (rows, cols)), shape=(len(graph_points), len(graph_points)))
    unique_snapped, inverse = np.unique(snapped, return_inverse=True)
    distances = dijkstra(adjacency, directed=False, indices=unique_snapped)
    node_tree = cKDTree(predicted)
    source_ids = np.linspace(0, len(predicted) - 1, min(source_count, len(predicted)), dtype=int)

    for sample_id, source_id in enumerate(source_ids):
        candidates = node_tree.query_ball_point(predicted[source_id], neighbor_radius)
        candidates = [target for target in candidates if target != source_id]
        candidates.sort(key=lambda target: np.linalg.norm(predicted[target] - predicted[source_id]))
        for pair_slot, target_id in enumerate(candidates[:max_queries]):
            src_gt, tgt_gt = int(snapped[source_id]), int(snapped[target_id])
            graph_distance = float(distances[inverse[source_id], tgt_gt])
            euclidean = float(np.linalg.norm(predicted[target_id] - predicted[source_id]))
            threshold = 1.25 * euclidean + 2.0
            if np.isfinite(graph_distance) and abs(graph_distance - threshold) <= ambiguity_px:
                continue
            pairs[sample_id, pair_slot] = (source_id, target_id)
            valid[sample_id, pair_slot] = True
            labels[sample_id, pair_slot] = np.isfinite(graph_distance) and graph_distance <= threshold

    return predicted, pairs, labels, valid

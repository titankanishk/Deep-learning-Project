"""Orientation-aware road skeletonization, tangent-guided gap bridging, and graph extraction."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Dict, List, Tuple

import cv2
import networkx as nx
import numpy as np
from scipy.ndimage import maximum_filter
from skimage.morphology import skeletonize

Coord = Tuple[int, int]
AdjGraph = Dict[Coord, List[Coord]]

_NEIGHBOR_OFFSETS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
]


def _skeleton_neighbors(skel: np.ndarray, r: int, c: int) -> list[Coord]:
    h, w = skel.shape
    nbrs: list[Coord] = []
    for dr, dc in _NEIGHBOR_OFFSETS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w and skel[nr, nc]:
            nbrs.append((nr, nc))
    return nbrs


def _endpoint_outward_tangent(skel: np.ndarray, r: int, c: int, walk_steps: int = 5) -> np.ndarray:
    """Estimates unit outward tangent vector `(dy, dx)` pointing away from skeleton at endpoint."""
    curr = (r, c)
    prev = None
    path = [curr]
    for _ in range(walk_steps):
        nbrs = [n for n in _skeleton_neighbors(skel, curr[0], curr[1]) if n != prev]
        if not nbrs:
            break
        prev = curr
        curr = nbrs[0]
        path.append(curr)
    if len(path) < 2:
        return np.array([0.0, 0.0], dtype=np.float32)
    vec = np.array([path[0][0] - path[-1][0], path[0][1] - path[-1][1]], dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-6)


def bridge_gaps_by_orientation(
    skel: np.ndarray,
    orient_vec: np.ndarray,
    road_prob: np.ndarray | None = None,
    max_gap_px: int = 20,
    endpoint_cos_thresh: float = 0.72,
    field_cos_thresh: float = 0.25,
    min_bridge_prob: float = 0.05,
) -> np.ndarray:
    """Connects broken skeleton endpoints whose tangents and predicted orientation align.

    Args:
        skel: Boolean `(H, W)` road skeleton.
        orient_vec: `(2, H, W)` predicted `(cos 2theta, sin 2theta)` field.
        road_prob: Optional `(H, W)` road probability map.
        max_gap_px: Maximum gap distance (in pixels) to bridge.
        endpoint_cos_thresh: Minimum cosine alignment between endpoint outward tangent and gap vector.
        field_cos_thresh: Minimum average `cos(2 * (theta_pred - theta_gap))` along the bridge.
        min_bridge_prob: Minimum average `road_prob` along the candidate bridge.

    Returns:
        Updated boolean skeleton `(H, W)` after gap bridging.
    """
    skel_out = skel.astype(np.uint8).copy()
    ys, xs = np.where(skel_out > 0)
    if len(ys) == 0:
        return skel.astype(bool)

    endpoints: list[tuple[Coord, np.ndarray]] = []
    for r, c in zip(ys, xs):
        nbrs = _skeleton_neighbors(skel_out, int(r), int(c))
        if len(nbrs) == 1:
            tang = _endpoint_outward_tangent(skel_out, int(r), int(c))
            if np.linalg.norm(tang) > 0.5:
                endpoints.append(((int(r), int(c)), tang))

    if len(endpoints) < 2:
        return skel_out > 0

    used = set()
    candidates: list[tuple[float, Coord, Coord]] = []
    for i in range(len(endpoints)):
        p1, t1 = endpoints[i]
        for j in range(i + 1, len(endpoints)):
            p2, t2 = endpoints[j]
            dy = float(p2[0] - p1[0])
            dx = float(p2[1] - p1[1])
            dist = math.hypot(dy, dx)
            if dist < 2.0 or dist > max_gap_px:
                continue

            u_vec = np.array([dy / dist, dx / dist], dtype=np.float32)
            # Both endpoints should face toward each other
            align1 = float(np.dot(t1, u_vec))
            align2 = float(np.dot(t2, -u_vec))
            if align1 < endpoint_cos_thresh or align2 < endpoint_cos_thresh:
                continue

            # Check predicted orientation field along the bridge line
            gap_phi = math.atan2(dy, dx)
            gap_cos2 = math.cos(2.0 * gap_phi)
            gap_sin2 = math.sin(2.0 * gap_phi)

            steps = max(int(math.ceil(dist)), 3)
            ts = np.linspace(0.0, 1.0, steps)
            rr = np.clip(np.round(p1[0] + ts * dy).astype(int), 0, skel_out.shape[0] - 1)
            cc = np.clip(np.round(p1[1] + ts * dx).astype(int), 0, skel_out.shape[1] - 1)

            pred_c2 = orient_vec[0, rr, cc]
            pred_s2 = orient_vec[1, rr, cc]
            field_align = float(np.mean(pred_c2 * gap_cos2 + pred_s2 * gap_sin2))
            if field_align < field_cos_thresh:
                continue

            if road_prob is not None and float(np.mean(road_prob[rr, cc])) < min_bridge_prob:
                continue

            score = (align1 + align2) * 0.5 + field_align - 0.02 * dist
            candidates.append((score, p1, p2))

    # Greedily accept highest-scoring disjoint bridges
    candidates.sort(key=lambda item: item[0], reverse=True)
    for _, p1, p2 in candidates:
        if p1 in used or p2 in used:
            continue
        cv2.line(skel_out, (p1[1], p1[0]), (p2[1], p2[0]), 1, thickness=1)
        used.add(p1)
        used.add(p2)

    return skeletonize(skel_out > 0)


def _rdp_simplify(pts: np.ndarray, tol: float) -> np.ndarray:
    """Ramer-Douglas-Peucker polyline simplification for `(N, 2)` point arrays."""
    if len(pts) <= 2 or tol <= 0.0:
        return pts
    start, end = pts[0], pts[-1]
    seg = end - start
    seg_len = float(np.linalg.norm(seg))
    if seg_len < 1e-6:
        dists = np.linalg.norm(pts - start, axis=1)
    else:
        cross = np.abs(seg[0] * (pts[:, 1] - start[1]) - seg[1] * (pts[:, 0] - start[0]))
        dists = cross / seg_len
    idx = int(np.argmax(dists))
    if dists[idx] <= tol:
        return np.stack([start, end], axis=0)
    left = _rdp_simplify(pts[: idx + 1], tol)
    right = _rdp_simplify(pts[idx:], tol)
    return np.vstack([left[:-1], right])


def _trace_skeleton_chains(
    skel: np.ndarray,
    simplify_tol: float = 2.0,
    min_spur_len: int = 8,
) -> AdjGraph:
    """Converts a 1-px boolean skeleton into a simplified undirected adjacency graph."""
    ys, xs = np.where(skel)
    if len(ys) == 0:
        return {}

    pixel_set = {(int(r), int(c)) for r, c in zip(ys, xs)}
    deg_map: dict[Coord, list[Coord]] = {}
    for p in pixel_set:
        deg_map[p] = [
            (p[0] + dr, p[1] + dc)
            for dr, dc in _NEIGHBOR_OFFSETS
            if (p[0] + dr, p[1] + dc) in pixel_set
        ]

    # Key vertices are endpoints (deg == 1), junctions (deg >= 3), or isolated loops
    vertices = {p for p, nbrs in deg_map.items() if len(nbrs) != 2}
    if not vertices and pixel_set:
        # Pure closed loop: seed a vertex
        vertices.add(next(iter(pixel_set)))

    visited_edges: set[frozenset[Coord]] = set()
    nx_graph = nx.Graph()

    for start in sorted(vertices):
        for nxt in deg_map[start]:
            edge_key = frozenset((start, nxt))
            if edge_key in visited_edges:
                continue

            chain = [start, nxt]
            visited_edges.add(edge_key)
            prev, curr = start, nxt

            while curr not in vertices:
                candidates = [n for n in deg_map[curr] if n != prev]
                if not candidates:
                    break
                nxt2 = candidates[0]
                ek = frozenset((curr, nxt2))
                if ek in visited_edges:
                    chain.append(nxt2)
                    break
                visited_edges.add(ek)
                chain.append(nxt2)
                prev, curr = curr, nxt2

            # Prune short dead-end spurs
            is_spur = (len(deg_map[chain[0]]) == 1) ^ (len(deg_map[chain[-1]]) == 1)
            if is_spur and len(chain) < min_spur_len:
                continue

            pts = np.array(chain, dtype=np.float32)
            if len(pts) > 2 and simplify_tol > 0:
                pts = _rdp_simplify(pts, tol=simplify_tol)

            poly = [(int(round(p[0])), int(round(p[1]))) for p in pts]
            for a, b in zip(poly[:-1], poly[1:]):
                if a != b:
                    nx_graph.add_edge(a, b)

    # Prune residual isolated degree-1 spurs in graph space
    changed = True
    while changed:
        changed = False
        for node in list(nx_graph.nodes):
            if nx_graph.degree(node) == 1:
                nbr = next(nx_graph.neighbors(node))
                if nx_graph.degree(nbr) >= 3:
                    dist = math.hypot(node[0] - nbr[0], node[1] - nbr[1])
                    if dist < min_spur_len:
                        nx_graph.remove_node(node)
                        changed = True

    adj: AdjGraph = defaultdict(list)
    for u, v in nx_graph.edges():
        adj[u].append(v)
        adj[v].append(u)
    return dict(adj)


def extract_keypoint_peaks(
    keypoint_prob: np.ndarray,
    thresh: float = 0.35,
    nms_radius: int = 8,
) -> np.ndarray:
    """Extracts `(N, 2)` `(y, x)` local maxima from a keypoint probability heatmap."""
    size = 2 * nms_radius + 1
    local_max = maximum_filter(keypoint_prob, size=size, mode="constant")
    peaks = (keypoint_prob == local_max) & (keypoint_prob >= thresh)
    ys, xs = np.where(peaks)
    if len(ys) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    scores = keypoint_prob[ys, xs]
    order = np.argsort(-scores)
    return np.stack([ys[order], xs[order]], axis=1).astype(np.float32)


def extract_road_graph(
    road_prob: np.ndarray,
    orient_vec: np.ndarray | None = None,
    keypoint_prob: np.ndarray | None = None,
    road_thresh: float = 0.45,
    enable_gap_bridging: bool = True,
    max_gap_px: int = 20,
    simplify_tol: float = 2.0,
    min_spur_len: int = 8,
) -> AdjGraph:
    """Extracts a standard undirected road graph dict `{(r, c): [(nr, nc), ...]}`."""
    binary = road_prob >= road_thresh
    if keypoint_prob is not None:
        # Reinforce strong junction centers so intersections stay connected during skeletonization
        binary = binary | (keypoint_prob >= 0.65)

    if not np.any(binary):
        return {}

    # Morphological closing of 1-px pinholes before skeletonization
    binary_u8 = binary.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary_u8 = cv2.morphologyEx(binary_u8, cv2.MORPH_CLOSE, kernel)

    skel = skeletonize(binary_u8 > 0)
    if enable_gap_bridging and orient_vec is not None:
        skel = bridge_gaps_by_orientation(
            skel,
            orient_vec=orient_vec,
            road_prob=road_prob,
            max_gap_px=max_gap_px,
        )

    return _trace_skeleton_chains(skel, simplify_tol=simplify_tol, min_spur_len=min_spur_len)

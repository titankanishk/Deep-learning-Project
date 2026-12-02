"""Topology-conditioned Stage-4 bridge closure refiner (Model 1: BridgeClosureNet)."""

import math
import pickle
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
import torch
import torch.nn as nn


BRIDGE_FEATURE_DIM = 30


def sat2graph_to_xy(gt_dict, img_size=400):
    """Convert SpaceNet sat2graph dict into image (x, y) coordinates and undirected edges."""
    if not gt_dict:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.int64)
    nodes = list(gt_dict.keys())
    idx_map = {n: i for i, n in enumerate(nodes)}
    xy = np.array([[float(n[1]), float(img_size) - float(n[0])] for n in nodes], dtype=np.float32)
    edges = []
    seen = set()
    for u_key, nbrs in gt_dict.items():
        u = idx_map[u_key]
        for v_key in nbrs:
            v = idx_map.get(v_key)
            if v is None or u == v:
                continue
            key = (min(u, v), max(u, v))
            if key not in seen:
                seen.add(key)
                edges.append([key[0], key[1]])
    edge_arr = np.array(edges, dtype=np.int64) if edges else np.zeros((0, 2), dtype=np.int64)
    return xy, edge_arr


def xy_to_sat2graph(nodes_xy, edges, img_size=400):
    """Convert image (x, y) coordinates and edges back to SpaceNet sat2graph dict."""
    adj = {}
    if len(nodes_xy) == 0:
        return adj
    keys = [(int(round(img_size - float(y))), int(round(float(x)))) for x, y in nodes_xy]
    for k in keys:
        adj.setdefault(k, [])
    for e in edges:
        u, v = int(e[0]), int(e[1])
        if u == v:
            continue
        ku, kv = keys[u], keys[v]
        if kv not in adj[ku]:
            adj[ku].append(kv)
        if ku not in adj[kv]:
            adj[kv].append(ku)
    return adj


def _bilinear_sample_2d(field, pts_xy):
    """Sample [H, W] float32 image at [..., 2] (x, y) coordinates cleanly."""
    h, w = field.shape
    coords = np.stack([
        np.clip(pts_xy[..., 1], 0.0, h - 1.0),
        np.clip(pts_xy[..., 0], 0.0, w - 1.0),
    ], axis=0)
    return map_coordinates(field, coords, order=1, mode="nearest").astype(np.float32)


def extract_gated_bridge_candidates(
    nodes_xy,
    base_edges,
    road_mask,
    kp_mask,
    stage3_probs=None,
    max_radius=96.0,
    min_dist=6.0,
    detour_ratio=3.5,
):
    """Select disconnected or high-detour candidate bridge pairs (u, v) and compute 30-d features.

    Topological Gate (keeps dense deg>=2 city blocks untouched):
      1. deg(u) <= 1 OR deg(v) <= 1
      2. comp(u) != comp(v) OR weighted shortest path in G_0 exceeds detour_ratio * ||u - v||
    """
    n_nodes = len(nodes_xy)
    if n_nodes < 2:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0, BRIDGE_FEATURE_DIM), dtype=np.float32)

    nodes_xy = np.asarray(nodes_xy, dtype=np.float32)
    base_edges = np.asarray(base_edges, dtype=np.int64).reshape(-1, 2) if len(base_edges) else np.zeros((0, 2), dtype=np.int64)

    g0 = nx.Graph()
    g0.add_nodes_from(range(n_nodes))
    existing = set()
    for u, v in base_edges:
        iu, iv = int(u), int(v)
        if iu == iv:
            continue
        d = float(np.linalg.norm(nodes_xy[iu] - nodes_xy[iv]))
        g0.add_edge(iu, iv, weight=max(d, 1e-3))
        existing.add((min(iu, iv), max(iu, iv)))

    deg = np.array([g0.degree(i) for i in range(n_nodes)], dtype=np.int64)
    comp_id = np.empty(n_nodes, dtype=np.int64)
    for cid, comp in enumerate(nx.connected_components(g0)):
        for u in comp:
            comp_id[u] = cid

    # Outward tangent vectors at degree-1 dead-end endpoints.
    stub_dir = np.zeros((n_nodes, 2), dtype=np.float32)
    for u in range(n_nodes):
        if deg[u] == 1:
            nbr = next(iter(g0.neighbors(u)))
            vec = nodes_xy[u] - nodes_xy[nbr]
            norm = float(np.linalg.norm(vec))
            if norm > 1e-4:
                stub_dir[u] = vec / norm

    road_f = np.asarray(road_mask, dtype=np.float32)
    kp_f = np.asarray(kp_mask, dtype=np.float32)
    if road_f.max() > 1.5:
        road_f = road_f / 255.0
    if kp_f.max() > 1.5:
        kp_f = kp_f / 255.0

    tree = cKDTree(nodes_xy)
    raw_pairs = tree.query_pairs(r=float(max_radius), output_type="ndarray")
    if len(raw_pairs) == 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0, BRIDGE_FEATURE_DIM), dtype=np.float32)

    stage3_probs = stage3_probs or {}
    pairs = []
    feats = []
    t_chord = np.linspace(0.0, 1.0, 32, dtype=np.float32)[:, None]
    ext_s = np.linspace(1.0, 8.0, 8, dtype=np.float32)[:, None]
    angles_rad = [0.0, math.pi, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0, -math.pi / 2.0]

    for u_raw, v_raw in raw_pairs:
        u, v = (int(u_raw), int(v_raw)) if u_raw < v_raw else (int(v_raw), int(u_raw))
        if (u, v) in existing:
            continue
        if deg[u] > 1 and deg[v] > 1:
            continue

        diff = nodes_xy[v] - nodes_xy[u]
        d = float(np.linalg.norm(diff))
        if d < min_dist or d > max_radius:
            continue

        same_comp = comp_id[u] == comp_id[v]
        inv_detour = 0.0
        if same_comp:
            cutoff = float(detour_ratio) * d
            try:
                sp_len = nx.shortest_path_length(g0, source=u, target=v, weight="weight")
            except nx.NetworkXNoPath:
                sp_len = float("inf")
            if sp_len <= cutoff:
                continue
            inv_detour = d / max(float(sp_len), d)

        t_hat = diff / max(d, 1e-4)
        n_hat = np.array([-t_hat[1], t_hat[0]], dtype=np.float32)

        # Outward stub alignment into the candidate gap.
        dot_u = max(float(np.dot(stub_dir[u], t_hat)), 0.0) if deg[u] == 1 else 0.0
        dot_v = max(float(np.dot(stub_dir[v], -t_hat)), 0.0) if deg[v] == 1 else 0.0
        p3 = float(stage3_probs.get((u, v), 0.0))

        # Visual chord + pre/post extensions
        chord_pts = nodes_xy[u][None, :] + t_chord * diff[None, :]
        pre_pts = nodes_xy[u][None, :] - ext_s * t_hat[None, :]
        post_pts = nodes_xy[v][None, :] + ext_s * t_hat[None, :]

        road_chord = _bilinear_sample_2d(road_f, chord_pts)
        road_pre = _bilinear_sample_2d(road_f, pre_pts)
        road_post = _bilinear_sample_2d(road_f, post_pts)
        kp_chord = _bilinear_sample_2d(kp_f, chord_pts)
        kp_uv = _bilinear_sample_2d(kp_f, np.stack([nodes_xy[u], nodes_xy[v]], axis=0))

        # Endpoint polar stencil (r = 6 px, symmetric across u->v and v->u)
        stencil_offsets = np.array(
            [[6.0 * math.cos(a), 6.0 * math.sin(a)] for a in angles_rad], dtype=np.float32
        )
        pts_u = nodes_xy[u][None, :] + stencil_offsets[:, 0:1] * t_hat[None, :] + stencil_offsets[:, 1:2] * n_hat[None, :]
        pts_v = nodes_xy[v][None, :] + stencil_offsets[:, 0:1] * (-t_hat[None, :]) + stencil_offsets[:, 1:2] * (-n_hat[None, :])
        su = _bilinear_sample_2d(road_f, pts_u)
        sv = _bilinear_sample_2d(road_f, pts_v)

        d_min, d_max = min(deg[u], deg[v]), max(deg[u], deg[v])
        pre_m, post_m = float(road_pre.mean()), float(road_post.mean())
        feat = np.array([
            d / float(max_radius),
            float(d > 64.0),
            min(d_min, 4) / 4.0,
            min(d_max, 4) / 4.0,
            float(d_min == 0),
            float(d_max == 0),
            float(not same_comp),
            inv_detour,
            min(dot_u, dot_v),
            max(dot_u, dot_v),
            p3,
            float(p3 > 0.0),
            float(road_chord.mean()),
            float(road_chord.min()),
            float(np.percentile(road_chord, 15)),
            float(np.percentile(road_chord, 50)),
            float(road_chord.max()),
            min(pre_m, post_m),
            max(pre_m, post_m),
            float(kp_chord.max()),
            float(min(kp_uv[0], kp_uv[1])),
            float(max(kp_uv[0], kp_uv[1])),
            0.5 * float(su[0] + sv[0]),
            float(max(su[0], sv[0])),
            0.5 * float(su[1] + sv[1]),
            float(min(su[1], sv[1])),
            0.25 * float(su[2] + su[3] + sv[2] + sv[3]),
            0.25 * float(su[4] + su[5] + sv[4] + sv[5]),
            float(max(max(su[4], su[5]), max(sv[4], sv[5]))),
            float(road_chord.mean()) / max(0.5 * float(su[4] + su[5] + sv[4] + sv[5]) + 1e-3, 1e-3) * 0.25,
        ], dtype=np.float32)

        pairs.append([u, v])
        feats.append(feat)

    if not pairs:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0, BRIDGE_FEATURE_DIM), dtype=np.float32)
    return np.asarray(pairs, dtype=np.int64), np.stack(feats, axis=0)


def label_bridge_candidates(nodes_xy, cand_pairs, gt_dict, img_size=400, snap_radius=12.0):
    """Label bridge candidate pairs using GT graph connectivity and centerline corridor deviation."""
    if len(cand_pairs) == 0:
        return np.zeros((0,), dtype=np.float32)
    gt_xy, gt_edges = sat2graph_to_xy(gt_dict, img_size=img_size)
    if len(gt_xy) == 0 or len(gt_edges) == 0:
        return np.zeros((len(cand_pairs),), dtype=np.float32)

    # Subdivide GT edges densely (~4 px spacing) to align predicted nodes cleanly onto mid-segments.
    dense_pts = [gt_xy]
    g_gt = nx.Graph()
    for idx, pt in enumerate(gt_xy):
        g_gt.add_node(idx)
    next_id = len(gt_xy)
    for e_u, e_v in gt_edges:
        p0, p1 = gt_xy[e_u], gt_xy[e_v]
        seg_len = float(np.linalg.norm(p1 - p0))
        n_steps = max(2, int(math.ceil(seg_len / 4.0)) + 1)
        if n_steps <= 2:
            g_gt.add_edge(int(e_u), int(e_v), weight=max(seg_len, 1e-3))
            continue
        ts = np.linspace(0.0, 1.0, n_steps, dtype=np.float32)[1:-1, None]
        mids = p0[None, :] + ts * (p1 - p0)[None, :]
        dense_pts.append(mids)
        chain = [int(e_u)] + list(range(next_id, next_id + len(mids))) + [int(e_v)]
        next_id += len(mids)
        step_w = seg_len / (len(chain) - 1)
        for a, b in zip(chain[:-1], chain[1:]):
            g_gt.add_edge(a, b, weight=max(step_w, 1e-3))

    all_gt_pts = np.concatenate(dense_pts, axis=0)
    gt_tree = cKDTree(all_gt_pts)
    dists, nearest_gt = gt_tree.query(nodes_xy, distance_upper_bound=float(snap_radius))

    labels = np.zeros((len(cand_pairs),), dtype=np.float32)
    interior_t = np.linspace(0.15, 0.85, 8, dtype=np.float32)[:, None]

    for i, (u, v) in enumerate(cand_pairs):
        if dists[u] > snap_radius or dists[v] > snap_radius:
            continue
        su, sv = int(nearest_gt[u]), int(nearest_gt[v])
        if su == sv:
            continue
        euc = float(np.linalg.norm(nodes_xy[v] - nodes_xy[u]))
        max_gt_path = max(1.35 * euc + 10.0, 20.0)
        try:
            gt_path = nx.shortest_path_length(g_gt, source=su, target=sv, weight="weight")
        except nx.NetworkXNoPath:
            continue
        if gt_path > max_gt_path:
            continue

        # Ensure straight chord follows a real GT corridor (prevents diagonal shortcuts).
        samples = nodes_xy[u][None, :] + interior_t * (nodes_xy[v] - nodes_xy[u])[None, :]
        dev_dists, _ = gt_tree.query(samples)
        if float(np.max(dev_dists)) <= float(snap_radius):
            labels[i] = 1.0
    return labels


class BridgeClosureNet(nn.Module):
    """Lightweight topology-conditioned Stage-4 binary bridge classifier (~50K params)."""

    def __init__(self, in_dim=BRIDGE_FEATURE_DIM, hidden_dim=128, dropout=0.15):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.fc_in = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, features):
        h = self.fc_in(self.in_norm(features.float()))
        h = h + self.res_block(h)
        return self.head(h).squeeze(-1)


def apply_bridge_closures(base_edges, cand_pairs, bridge_probs, threshold=0.65):
    """Merge accepted Stage-4 candidate edges above threshold onto base edges cleanly."""
    base_edges = np.asarray(base_edges, dtype=np.int64).reshape(-1, 2) if len(base_edges) else np.zeros((0, 2), dtype=np.int64)
    if len(cand_pairs) == 0 or threshold > 1.0:
        return base_edges
    accepted = cand_pairs[np.asarray(bridge_probs) >= float(threshold)]
    if len(accepted) == 0:
        return base_edges
    merged = np.concatenate([base_edges, accepted], axis=0)
    # Deduplicate undirected pairs safely while preserving row shape [E, 2]
    seen = set()
    unique_rows = []
    for u, v in merged:
        key = (min(int(u), int(v)), max(int(u), int(v)))
        if key not in seen and key[0] != key[1]:
            seen.add(key)
            unique_rows.append([key[0], key[1]])
    return np.asarray(unique_rows, dtype=np.int64) if unique_rows else np.zeros((0, 2), dtype=np.int64)

"""
graph_utils.py
==============
Utilities for converting binary road masks into arc-length resampled
control-point graphs, generating Gaussian keypoint heatmaps, extracting candidate
edges within radius R, and fitting smooth cubic splines.
"""

import math
import numpy as np
from scipy import interpolate
from scipy.spatial import cKDTree
import networkx as nx
from skimage.morphology import skeletonize
import sknw


def binarize_mask(mask_arr, threshold=127):
    """
    Strictly binarize road mask at threshold.
    Handles RGB, RGBA, or Grayscale masks.
    Returns: binary uint8 array (H, W) with values in {0, 1}.
    """
    if mask_arr.ndim == 3:
        # Check first channel (or convert RGB to grayscale)
        gray = mask_arr[:, :, 0]
    else:
        gray = mask_arr
    return (gray > threshold).astype(np.uint8)


def resample_polyline_arclength(polyline, step_px=24.0):
    """
    Uniform arc-length resampling of a 2D polyline while strictly
    preserving the exact coordinates of the initial and final endpoints.

    Args:
        polyline: (N, 2) array of (x, y) coordinates.
        step_px: desired distance between consecutive control points.

    Returns:
        resampled: (M, 2) array of (x, y) coordinates with M >= 2.
    """
    polyline = np.asarray(polyline, dtype=np.float32)
    if len(polyline) < 2:
        return polyline

    # Compute segment lengths and cumulative arc length
    diffs = polyline[1:] - polyline[:-1]
    segment_lengths = np.sqrt((diffs ** 2).sum(axis=-1))
    
    # Remove duplicate consecutive points
    valid_mask = segment_lengths > 1e-4
    if not np.any(valid_mask):
        return np.array([polyline[0], polyline[-1]], dtype=np.float32)

    polyline_clean = np.vstack([polyline[0:1], polyline[1:][valid_mask]])
    diffs = polyline_clean[1:] - polyline_clean[:-1]
    segment_lengths = np.sqrt((diffs ** 2).sum(axis=-1))
    cum_length = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total_length = cum_length[-1]

    if total_length < step_px:
        return np.array([polyline[0], polyline[-1]], dtype=np.float32)

    # Generate target arc lengths
    num_intervals = max(1, int(round(total_length / step_px)))
    target_s = np.linspace(0.0, total_length, num_intervals + 1)

    # Linear interpolation along each coordinate
    resampled_x = np.interp(target_s, cum_length, polyline_clean[:, 0])
    resampled_y = np.interp(target_s, cum_length, polyline_clean[:, 1])

    resampled = np.stack([resampled_x, resampled_y], axis=-1).astype(np.float32)
    # Ensure exact endpoints
    resampled[0] = polyline[0]
    resampled[-1] = polyline[-1]
    return resampled


def extract_road_graph_from_mask(bin_mask, step_px=24.0, max_radius=80.0):
    """
    Skeletonizes binary road mask and extracts a topological graph with
    uniform arc-length resampled control points along each branch.

    Args:
        bin_mask: (H, W) binary array {0, 1}.
        step_px: spacing between control points along roads.
        max_radius: search radius R for candidate topology connection pairs.

    Returns:
        dict containing:
            - 'vertices': (N, 2) array of (x, y) coordinates.
            - 'edges': (E, 2) array of ground-truth directed or undirected edges.
            - 'candidate_pairs': (P, 2) array of vertex index pairs within max_radius.
            - 'pair_labels': (P,) float32 array (1.0 if connected, 0.0 otherwise).
            - 'skeleton': (H, W) uint8 skeleton image.
    """
    h, w = bin_mask.shape
    if bin_mask.sum() == 0:
        return {
            'vertices': np.zeros((0, 2), dtype=np.float32),
            'edges': np.zeros((0, 2), dtype=np.int64),
            'candidate_pairs': np.zeros((0, 2), dtype=np.int64),
            'pair_labels': np.zeros((0,), dtype=np.float32),
            'skeleton': np.zeros((h, w), dtype=np.uint8),
        }

    # 1. Skeletonize mask
    ske = skeletonize(bin_mask > 0).astype(np.uint16)
    if ske.sum() == 0:
        return {
            'vertices': np.zeros((0, 2), dtype=np.float32),
            'edges': np.zeros((0, 2), dtype=np.int64),
            'candidate_pairs': np.zeros((0, 2), dtype=np.int64),
            'pair_labels': np.zeros((0,), dtype=np.float32),
            'skeleton': np.zeros((h, w), dtype=np.uint8),
        }

    # 2. Extract topological graph using sknw
    graph = sknw.build_sknw(ske)

    # 3. Collect resampled vertices and edges
    # We will build a unified set of vertices with coordinate-to-index mapping
    coord_to_idx = {}
    vertex_list = []
    edges_set = set()

    def get_vertex_id(coord_xy, tol=1.0):
        # Quantize or round to merge coincident junction points
        key = (round(coord_xy[0] / tol) * tol, round(coord_xy[1] / tol) * tol)
        if key in coord_to_idx:
            return coord_to_idx[key]
        idx = len(vertex_list)
        coord_to_idx[key] = idx
        vertex_list.append(coord_xy)
        return idx

    # If the graph has only isolated nodes with no edges
    if graph.number_of_edges() == 0:
        for node in graph.nodes():
            rc = graph.nodes[node]['o']  # (row, col) = (y, x)
            xy = np.array([rc[1], rc[0]], dtype=np.float32)
            get_vertex_id(xy)
    else:
        for s, e in graph.edges():
            pts = graph[s][e]['pts']  # (K, 2) in (row, col)
            if len(pts) < 2:
                # Fallback to node centroids
                rc_s = graph.nodes[s]['o']
                rc_e = graph.nodes[e]['o']
                pts = np.array([rc_s, rc_e], dtype=np.float32)

            # Convert (row, col) -> (x, y)
            xy_polyline = np.stack([pts[:, 1], pts[:, 0]], axis=-1).astype(np.float32)

            # Arc-length resample
            resampled_xy = resample_polyline_arclength(xy_polyline, step_px=step_px)

            # Chain resampled vertices into edges
            prev_idx = get_vertex_id(resampled_xy[0])
            for pt in resampled_xy[1:]:
                curr_idx = get_vertex_id(pt)
                if prev_idx != curr_idx:
                    # Store undirected canonical edge
                    e_canon = (min(prev_idx, curr_idx), max(prev_idx, curr_idx))
                    edges_set.add(e_canon)
                prev_idx = curr_idx

    if len(vertex_list) == 0:
        vertices = np.zeros((0, 2), dtype=np.float32)
        edges = np.zeros((0, 2), dtype=np.int64)
    else:
        vertices = np.array(vertex_list, dtype=np.float32)
        edges = np.array(list(edges_set), dtype=np.int64) if len(edges_set) > 0 else np.zeros((0, 2), dtype=np.int64)

    # 4. Generate candidate pairs within radius max_radius
    if len(vertices) >= 2:
        tree = cKDTree(vertices)
        pairs_list = tree.query_pairs(r=max_radius, output_type='ndarray')
        if len(pairs_list) > 0:
            candidate_pairs = np.sort(pairs_list, axis=-1)
            # Create lookup set for existing edges
            edge_lookup = set((e[0], e[1]) for e in edges)
            pair_labels = np.array([1.0 if (p[0], p[1]) in edge_lookup else 0.0 for p in candidate_pairs], dtype=np.float32)
        else:
            candidate_pairs = np.zeros((0, 2), dtype=np.int64)
            pair_labels = np.zeros((0,), dtype=np.float32)
    else:
        candidate_pairs = np.zeros((0, 2), dtype=np.int64)
        pair_labels = np.zeros((0,), dtype=np.float32)

    return {
        'vertices': vertices,
        'edges': edges,
        'candidate_pairs': candidate_pairs,
        'pair_labels': pair_labels,
        'skeleton': (ske > 0).astype(np.uint8),
    }


def render_gaussian_heatmap(vertices, height=1024, width=1024, sigma=3.0):
    """
    Renders 2D Gaussian blobs (peak 1.0) centered at each vertex coordinate.

    Args:
        vertices: (N, 2) array of (x, y) coordinates.
        height: image height.
        width: image width.
        sigma: standard deviation of Gaussian blob in pixels.

    Returns:
        heatmap: (height, width) float32 array in [0.0, 1.0].
    """
    heatmap = np.zeros((height, width), dtype=np.float32)
    if len(vertices) == 0:
        return heatmap

    radius = int(math.ceil(3.0 * sigma))
    xs = np.arange(-radius, radius + 1)
    ys = np.arange(-radius, radius + 1)
    grid_x, grid_y = np.meshgrid(xs, ys)
    gaussian_kernel = np.exp(-(grid_x ** 2 + grid_y ** 2) / (2.0 * sigma ** 2)).astype(np.float32)

    for vx, vy in vertices:
        ix = int(round(vx))
        iy = int(round(vy))

        # Check bounds
        if ix < 0 or ix >= width or iy < 0 or iy >= height:
            continue

        x_min = max(0, ix - radius)
        x_max = min(width, ix + radius + 1)
        y_min = max(0, iy - radius)
        y_max = min(height, iy + radius + 1)

        kx_min = x_min - (ix - radius)
        kx_max = kx_min + (x_max - x_min)
        ky_min = y_min - (iy - radius)
        ky_max = ky_min + (y_max - y_min)

        patch = gaussian_kernel[ky_min:ky_max, kx_min:kx_max]
        heatmap[y_min:y_max, x_min:x_max] = np.maximum(
            heatmap[y_min:y_max, x_min:x_max],
            patch
        )

    return heatmap


def decompose_graph_into_branches(vertices, edges):
    """
    Decomposes a graph into simple paths/branches delimited by
    intersection or endpoint nodes (degree != 2).

    Args:
        vertices: (N, 2) array of (x, y) coordinates.
        edges: (E, 2) array of index pairs.

    Returns:
        branches: list of (K, 2) arrays of (x, y) coordinates.
    """
    if len(vertices) == 0 or len(edges) == 0:
        return []

    G = nx.Graph()
    for i, (x, y) in enumerate(vertices):
        G.add_node(i, pos=(x, y))
    for u, v in edges:
        if u != v:
            G.add_edge(int(u), int(v))

    visited_edges = set()
    branches = []

    # Identify junctions / endpoints (degree != 2)
    special_nodes = [n for n in G.nodes() if G.degree(n) != 2]

    # 1. Trace branches starting from special nodes
    for s in special_nodes:
        for neighbor in G.neighbors(s):
            edge_key = (min(s, neighbor), max(s, neighbor))
            if edge_key in visited_edges:
                continue

            path = [s, neighbor]
            visited_edges.add(edge_key)

            curr = neighbor
            prev = s
            # Walk until hitting another special node or a dead end
            while G.degree(curr) == 2 and curr not in special_nodes:
                nbrs = list(G.neighbors(curr))
                next_node = nbrs[0] if nbrs[1] == prev else nbrs[1]
                next_edge = (min(curr, next_node), max(curr, next_node))
                if next_edge in visited_edges:
                    break
                visited_edges.add(next_edge)
                path.append(next_node)
                prev = curr
                curr = next_node

            branch_pts = vertices[path]
            branches.append(branch_pts)

    # 2. Catch isolated cyclic components (where every node has degree == 2)
    for u, v in G.edges():
        edge_key = (min(u, v), max(u, v))
        if edge_key in visited_edges:
            continue

        path = [u, v]
        visited_edges.add(edge_key)
        prev = u
        curr = v
        while True:
            nbrs = list(G.neighbors(curr))
            next_candidates = [n for n in nbrs if n != prev]
            if not next_candidates:
                break
            next_node = next_candidates[0]
            next_edge = (min(curr, next_node), max(curr, next_node))
            if next_edge in visited_edges:
                path.append(next_node)
                break
            visited_edges.add(next_edge)
            path.append(next_node)
            prev = curr
            curr = next_node

        branch_pts = vertices[path]
        branches.append(branch_pts)

    return branches


def fit_cubic_spline(polyline, num_samples=100, smoothing=0.0):
    """
    Fits a smooth cubic B-spline curve to a polyline while strictly
    preserving the start and end coordinates.

    Args:
        polyline: (N, 2) array of (x, y) coordinates.
        num_samples: number of evaluated points along the spline curve.
        smoothing: smoothing factor (0.0 = interpolating spline).

    Returns:
        spline_curve: (num_samples, 2) array of smooth (x, y) coordinates.
    """
    polyline = np.asarray(polyline, dtype=np.float32)
    if len(polyline) < 2:
        return polyline
    if len(polyline) == 2:
        # Linear segment
        t = np.linspace(0.0, 1.0, num_samples)[:, None]
        return (1.0 - t) * polyline[0] + t * polyline[1]

    # Eliminate consecutive duplicates
    diffs = polyline[1:] - polyline[:-1]
    valid = np.concatenate([[True], (np.abs(diffs).sum(axis=-1) > 1e-3)])
    pts_clean = polyline[valid]

    if len(pts_clean) < 4:
        # If fewer than 4 points, use linear or quadratic spline
        k = min(len(pts_clean) - 1, 3)
    else:
        k = 3

    try:
        tck, u = interpolate.splprep([pts_clean[:, 0], pts_clean[:, 1]], k=k, s=smoothing)
        u_new = np.linspace(0.0, 1.0, num_samples)
        out_x, out_y = interpolate.splev(u_new, tck)
        spline_pts = np.stack([out_x, out_y], axis=-1).astype(np.float32)
        # Strictly clamp junction endpoints
        spline_pts[0] = polyline[0]
        spline_pts[-1] = polyline[-1]
        return spline_pts
    except Exception:
        # Fallback to linear interpolation
        diffs = pts_clean[1:] - pts_clean[:-1]
        dists = np.concatenate([[0.0], np.cumsum(np.sqrt((diffs ** 2).sum(axis=-1)))])
        u_targets = np.linspace(0.0, dists[-1], num_samples)
        x_interp = np.interp(u_targets, dists, pts_clean[:, 0])
        y_interp = np.interp(u_targets, dists, pts_clean[:, 1])
        res = np.stack([x_interp, y_interp], axis=-1).astype(np.float32)
        res[0] = polyline[0]
        res[-1] = polyline[-1]
        return res

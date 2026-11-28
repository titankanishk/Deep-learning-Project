"""Unit tests for orientation-guided graph extraction, metrics, and stratification."""

from __future__ import annotations

import networkx as nx
import numpy as np

from road_topo_net.graph_extractor import extract_road_graph
from road_topo_net.metrics import (
    compute_cldice,
    compute_graph_topo_metrics,
    compute_pixel_metrics,
    stratify_errors,
)


def test_orientation_gap_bridging_reconnects_occluded_road() -> None:
    h, w = 96, 96
    road_prob = np.zeros((h, w), dtype=np.float32)
    # Horizontal road broken by a 10-pixel occlusion gap in the middle (cols 43..53)
    road_prob[46:50, 10:43] = 0.95
    road_prob[46:50, 53:86] = 0.95

    # Predicted orientation field points horizontally: (cos 0, sin 0) = (1, 0)
    orient_vec = np.zeros((2, h, w), dtype=np.float32)
    orient_vec[0] = 1.0

    gt_graph = {(48, 10): [(48, 85)], (48, 85): [(48, 10)]}

    g_no_bridge = extract_road_graph(
        road_prob, orient_vec=orient_vec, road_thresh=0.5, enable_gap_bridging=False
    )
    g_bridged = extract_road_graph(
        road_prob, orient_vec=orient_vec, road_thresh=0.5, enable_gap_bridging=True, max_gap_px=20
    )

    # Without bridging, 4 degree-1 endpoints exist (2 broken segments)
    deg1_raw = sum(1 for nbrs in g_no_bridge.values() if len(nbrs) == 1)
    deg1_bridged = sum(1 for nbrs in g_bridged.values() if len(nbrs) == 1)
    assert deg1_raw == 4
    assert deg1_bridged == 2
    assert nx.number_connected_components(nx.Graph(g_no_bridge)) == 2
    assert nx.number_connected_components(nx.Graph(g_bridged)) == 1

    m_raw = compute_graph_topo_metrics(g_no_bridge, gt_graph, match_radius_px=3.0)
    m_bridged = compute_graph_topo_metrics(g_bridged, gt_graph, match_radius_px=3.0)
    assert m_bridged["topo_recall"] > m_raw["topo_recall"]


def test_metrics_and_stratification() -> None:
    gt_mask = np.zeros((64, 64), dtype=np.float32)
    gt_mask[30:34, 8:56] = 1.0
    pix = compute_pixel_metrics(gt_mask, gt_mask)
    cl = compute_cldice(gt_mask, gt_mask)
    assert pix["iou"] > 0.99
    assert cl["cldice"] > 0.99

    # T-junction + curved chain for stratification
    gt_graph = {
        (10, 10): [(10, 30)],
        (10, 30): [(10, 10), (10, 50), (30, 30)],
        (10, 50): [(10, 30)],
        (30, 30): [(10, 30), (45, 45)],
        (45, 45): [(30, 30)],
    }
    strat = stratify_errors(gt_graph, gt_graph, match_radius_px=4.0)
    assert strat["junction_degree"]["junction_deg3plus"]["count"] == 1
    assert strat["junction_degree"]["junction_deg3plus"]["recall"] == 1.0
    assert strat["junction_degree"]["endpoint_deg1"]["count"] == 3
    assert strat["curvature"]["sharp_ge45deg"]["count"] >= 1

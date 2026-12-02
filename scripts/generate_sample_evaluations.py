#!/usr/bin/env python3
"""Generate curated SpaceNet (all 4 cities incl. Khartoum) and DeepGlobe sample evaluations across all experiments."""

import argparse
import csv
import json
import os
import pickle
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rtree
import scipy.spatial
import torch
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

PROJECT = Path(__file__).resolve().parents[1]
SAM_ROAD = PROJECT / "sam_road"
EXTENSIONS = PROJECT / "extensions"
for _p in (SAM_ROAD, EXTENSIONS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import graph_extraction
import graph_utils
import triage
from dataset import get_patch_info_one_img, read_rgb_img, spacenet_data_partition
from model import SAMRoad
from utils import load_config


@dataclass(frozen=True)
class ExperimentSpec:
    slug: str
    label: str
    run_id: str
    config_rel: str
    ckpt_rel: str
    val_dir: str | None = None
    test_dir: str | None = None
    dg_dir: str | None = None
    road_thresh_override: float | None = None
    topo_thresh_override: float | None = None


EXPERIMENTS = [
    ExperimentSpec(
        slug="01_official_e10",
        label="Official E10",
        run_id="official_e10",
        config_rel="config/toponet_vitb_256_spacenet.yaml",
        ckpt_rel="../checkpoints/spacenet_vitb_256_e10.ckpt",
        test_dir="spacenet_official_baseline",
    ),
    ExperimentSpec(
        slug="02_roadplus_ref",
        label="SAM-Road++ 5ep Ref",
        run_id="roadplus_ref",
        config_rel="config/toponet_vitb_256_spacenet_roadplus.yaml",
        ckpt_rel="save/spacenet_roadplus_checkpoints/epoch=4-step=6615.ckpt",
        test_dir="spacenet_roadplus_eval",
    ),
    ExperimentSpec(
        slug="03_baseline_0f2622",
        label="Controlled Base (0f2622)",
        run_id="0f2622ec656b",
        config_rel="experiments/0f2622ec656b.yaml",
        ckpt_rel="save/experiments/spacenet_samroadpp_baseline_full/0f2622ec656b/epoch=4-step=6615.ckpt",
        val_dir="spacenet_val_0f2622ec656b",
        test_dir="spacenet_test_0f2622ec656b",
        dg_dir="deepglobe_0f2622ec656b",
    ),
    ExperimentSpec(
        slug="04_phase1_7ab6d3",
        label="Phase1 Curved (7ab6d3)",
        run_id="7ab6d33a10fb",
        config_rel="experiments/7ab6d33a10fb.yaml",
        ckpt_rel="save/experiments/full_best_1/7ab6d33a10fb/epoch=4-step=6615.ckpt",
        test_dir="spacenet_test_7ab6d33a10fb",
        dg_dir="deepglobe_7ab6d33a10fb",
    ),
    ExperimentSpec(
        slug="05_exp1_b5f7e7",
        label="Exp1 PairScale (b5f7e7)",
        run_id="b5f7e7fc7acd",
        config_rel="experiments/b5f7e7fc7acd.yaml",
        ckpt_rel="save/experiments/screen_ms_pair/b5f7e7fc7acd/epoch=4-step=6615.ckpt",
        val_dir="spacenet_val_b5f7e7fc7acd",
    ),
    ExperimentSpec(
        slug="06_exp2_05c11a",
        label="Exp2 +Corridor (05c11a)",
        run_id="05c11a79e59a",
        config_rel="experiments/05c11a79e59a.yaml",
        ckpt_rel="save/experiments/screen_ms_pair_corridor/05c11a79e59a/epoch=4-step=6615.ckpt",
        val_dir="spacenet_val_05c11a79e59a",
    ),
    ExperimentSpec(
        slug="07_exp3_0ddc3c",
        label="Exp3 +Radar (0ddc3c)",
        run_id="0ddc3c144c86",
        config_rel="experiments/0ddc3c144c86.yaml",
        ckpt_rel="save/experiments/screen_ms_pair_corridor_ctx/0ddc3c144c86/epoch=4-step=6615.ckpt",
        val_dir="spacenet_val_0ddc3c144c86",
    ),
    ExperimentSpec(
        slug="08_exp4_93aafa",
        label="Exp4 +ViTMid5 (93aafa)",
        run_id="93aafa0ec98e",
        config_rel="experiments/93aafa0ec98e.yaml",
        ckpt_rel="save/experiments/screen_ms_vit_mid/93aafa0ec98e/epoch=4-step=6615.ckpt",
        val_dir="spacenet_val_93aafa0ec98e",
        test_dir="spacenet_test_93aafa0ec98e",
        dg_dir="deepglobe_93aafa0ec98e",
    ),
    ExperimentSpec(
        slug="09_exp5_876a8a",
        label="Exp5 Stem+clDice (876a8a)",
        run_id="876a8a5e9f8d",
        config_rel="experiments/876a8a5e9f8d.yaml",
        ckpt_rel="save/experiments/screen_ms_hybrid_cldice/876a8a5e9f8d/epoch=1-step=2646.ckpt",
        val_dir="spacenet_val_876a8a5e9f8d",
    ),
    ExperimentSpec(
        slug="10_exp6_3f4db2",
        label="Exp6 Focal/Gap (3f4db2)",
        run_id="3f4db2e4e5ce",
        config_rel="experiments/3f4db2e4e5ce.yaml",
        ckpt_rel="save/experiments/screen_ms_exp6/3f4db2e4e5ce/latest-epoch=4-step=6615.ckpt",
        val_dir="spacenet_val_3f4db2e4e5ce",
        dg_dir="deepglobe_3f4db2e4e5ce",
    ),
    ExperimentSpec(
        slug="11_exp6_cal_3f4db2",
        label="Exp6 Calibrated (.55/.28)",
        run_id="3f4db2e4e5ce_cal",
        config_rel="experiments/3f4db2e4e5ce.yaml",
        ckpt_rel="save/experiments/screen_ms_exp6/3f4db2e4e5ce/latest-epoch=4-step=6615.ckpt",
        val_dir="spacenet_val_3f4db2e4e5ce_cal",
        road_thresh_override=0.28,
        topo_thresh_override=0.55,
    ),
    ExperimentSpec(
        slug="12_model2_b28b2d",
        label="Model2 Decoupled (b28b2d)",
        run_id="b28b2d36e4aa",
        config_rel="experiments/b28b2d36e4aa.yaml",
        ckpt_rel="save/experiments/model2_decoupled_head/b28b2d36e4aa/latest-epoch=4-step=6615.ckpt",
        val_dir="spacenet_val_b28b2d36e4aa",
        test_dir="spacenet_test_b28b2d36e4aa",
        dg_dir="deepglobe_b28b2d36e4aa",
    ),
]

SPACENET_SAMPLES = {
    "AOI_2_Vegas": [
        ("AOI_2_Vegas_1308", "validation"),
        ("AOI_2_Vegas_360", "test"),
        ("AOI_2_Vegas_133", "test"),
    ],
    "AOI_3_Paris": [
        ("AOI_3_Paris_24", "validation"),
        ("AOI_3_Paris_322", "validation"),
        ("AOI_3_Paris_406", "test"),
    ],
    "AOI_4_Shanghai": [
        ("AOI_4_Shanghai_485", "validation"),
        ("AOI_4_Shanghai_645", "validation"),
        ("AOI_4_Shanghai_879", "test"),
    ],
    "AOI_5_Khartoum": [
        ("AOI_5_Khartoum_386", "validation"),
        ("AOI_5_Khartoum_313", "validation"),
        ("AOI_5_Khartoum_49", "validation"),
        ("AOI_5_Khartoum_400", "test"),
    ],
}

DEEPGLOBE_SAMPLES = [
    "229907",
    "332524",
    "974250",
    "237186",
    "329892",
    "140314",
    "373548",
    "749627",
]


def _load_apls_lookup(save_subdir: str | None) -> dict[str, float]:
    if not save_subdir:
        return {}
    apls_path = SAM_ROAD / "save" / save_subdir / "results" / "apls.json"
    if not apls_path.is_file():
        return {}
    data = json.loads(apls_path.read_text())
    return {k.replace(".txt", ""): float(v) for k, v in data.get("apls", [])}


def _load_dg_lookup(save_subdir: str | None) -> dict[str, dict]:
    if not save_subdir:
        return {}
    p = SAM_ROAD / "save" / save_subdir / "deepglobe_metrics.json"
    if not p.is_file():
        return {}
    data = json.loads(p.read_text())
    return {item["image"].replace("_sat.jpg", ""): item for item in data.get("per_image", [])}


def _compute_binary_metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    pred = pred.astype(bool)
    truth = truth.astype(bool)
    inter = np.logical_and(pred, truth).sum()
    union = np.logical_or(pred, truth).sum()
    iou = float(inter / union) if union else 1.0
    pred_skel, truth_skel = skeletonize(pred), skeletonize(truth)
    pn, tn = int(pred_skel.sum()), int(truth_skel.sum())
    cl_p = float(np.logical_and(pred_skel, truth).sum() / pn) if pn else float(tn == 0)
    cl_r = float(np.logical_and(truth_skel, pred).sum() / tn) if tn else float(pn == 0)
    cldice = (2.0 * cl_p * cl_r / (cl_p + cl_r)) if (cl_p + cl_r) else 0.0
    return {"iou": iou, "cldice": float(cldice)}


def _graph_stats_from_pickle(graph_path: Path) -> tuple[int, int]:
    if not graph_path.is_file():
        return 0, 0
    with graph_path.open("rb") as f:
        g = pickle.load(f)
    nodes, edges = graph_utils.convert_from_sat2graph_format(g)
    return int(len(nodes)), int(len(edges))


def _load_model_for_spec(spec: ExperimentSpec, device: torch.device):
    cfg = load_config(str(SAM_ROAD / spec.config_rel))
    if spec.road_thresh_override is not None:
        cfg["ROAD_THRESHOLD"] = spec.road_thresh_override
    if spec.topo_thresh_override is not None:
        cfg["TOPO_THRESHOLD"] = spec.topo_thresh_override
    # Cap GPU inference batch size to stay well within 6GB VRAM without altering patch coverage.
    cfg["INFER_BATCH_SIZE"] = min(int(cfg.get("INFER_BATCH_SIZE", 16)), 16)

    is_road_plus = cfg.get("ROAD_PLUS", False) or cfg.get("TOPONET_VERSION", "") == "road_plus"
    if is_road_plus:
        from model_roadplus import SAMRoadplus
        net = SAMRoadplus(cfg)
    else:
        net = SAMRoad(cfg)

    ckpt_path = (SAM_ROAD / spec.ckpt_rel).resolve()
    checkpoint = torch.load(str(ckpt_path), map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    if is_road_plus and "topo_net.pair_proj.weight" in state_dict and state_dict["topo_net.pair_proj.weight"].shape[1] == 258:
        with torch.no_grad():
            surged_w = torch.randn((128, 408)) * 0.01
            surged_w[:, :256] = state_dict["topo_net.pair_proj.weight"][:, :256]
            surged_w[:, -2:] = state_dict["topo_net.pair_proj.weight"][:, -2:]
            state_dict["topo_net.pair_proj.weight"] = surged_w
    net.load_state_dict(state_dict, strict=True)
    net.eval().to(device)
    return net, cfg


def _infer_tile_graph_and_mask(
    net,
    img_rgb: np.ndarray,
    config,
    device: torch.device,
    patches_per_edge: int,
):
    """Run mask + TopoNet graph inference on an RGB image [H, H, 3]."""
    image_size = img_rgb.shape[0]
    is_road_plus = config.get("ROAD_PLUS", False) or config.get("TOPONET_VERSION", "") == "road_plus"
    batch_size = int(config.get("INFER_BATCH_SIZE", 16))
    all_patch_info = get_patch_info_one_img(
        0, image_size, int(config.get("SAMPLE_MARGIN", 0)), int(config["PATCH_SIZE"]), patches_per_edge
    )
    patch_num = len(all_patch_info)
    batch_num = (patch_num + batch_size - 1) // batch_size

    fused_kp = torch.zeros((image_size, image_size), dtype=torch.float32, device=device)
    fused_rd = torch.zeros((image_size, image_size), dtype=torch.float32, device=device)
    pixel_cnt = torch.zeros((image_size, image_size), dtype=torch.float32, device=device)
    img_features, img_masks, img_orientations = [], [], []

    for b_idx in range(batch_num):
        batch_info = all_patch_info[b_idx * batch_size : (b_idx + 1) * batch_size]
        patches = torch.stack(
            [torch.tensor(img_rgb[y0:y1, x0:x1, :], dtype=torch.float32) for _, (x0, y0), (x1, y1) in batch_info],
            dim=0,
        ).contiguous().to(device)
        with torch.inference_mode():
            if is_road_plus:
                scores, feats, orient = net.infer_masks_and_img_features(patches)
                img_orientations.append(orient)
            else:
                scores, feats = net.infer_masks_and_img_features(patches)
            img_features.append(feats)
            img_masks.append(scores.permute(0, 3, 1, 2))
        for p_i, (_, (x0, y0), (x1, y1)) in enumerate(batch_info):
            fused_kp[y0:y1, x0:x1] += scores[p_i, :, :, 0]
            fused_rd[y0:y1, x0:x1] += scores[p_i, :, :, 1]
            pixel_cnt[y0:y1, x0:x1] += 1.0

    fused_kp_u8 = ((fused_kp / pixel_cnt.clamp(min=1.0)) * 255).to(torch.uint8).cpu().numpy()
    fused_rd_u8 = ((fused_rd / pixel_cnt.clamp(min=1.0)) * 255).to(torch.uint8).cpu().numpy()

    graph_points = graph_extraction.extract_graph_points(fused_kp_u8, fused_rd_u8, config)
    if graph_points.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.int32), fused_kp_u8, fused_rd_u8

    graph_rtree = rtree.index.Index()
    for i, (x, y) in enumerate(graph_points):
        graph_rtree.insert(i, (x, y, x, y))

    edge_scores = defaultdict(float)
    edge_counts = defaultdict(float)
    max_nbr = int(config["MAX_NEIGHBOR_QUERIES"])
    nbr_rad = float(config["NEIGHBOR_RADIUS"])
    for b_idx in range(batch_num):
        batch_info = all_patch_info[b_idx * batch_size : (b_idx + 1) * batch_size]
        topo_data = {"points": [], "pairs": [], "valid": []}
        idx_maps = []
        for _, (x0, y0), (x1, y1) in batch_info:
            p_indices = list(graph_rtree.intersection((x0, y0, x1, y1)))
            idx_maps.append({pi: ai for pi, ai in enumerate(p_indices)})
            n_pts = len(p_indices)
            patch_pts = graph_points[p_indices, :] - np.array([[x0, y0]], dtype=graph_points.dtype)
            if n_pts == 0:
                topo_data["points"].append(np.zeros((0, 2), dtype=np.float32))
                topo_data["pairs"].append(np.zeros((0, max_nbr, 2), dtype=np.int64))
                topo_data["valid"].append(np.zeros((0, max_nbr), dtype=bool))
                continue
            kdtree = scipy.spatial.KDTree(patch_pts)
            _, knn_idx = kdtree.query(patch_pts, k=max_nbr + 1, distance_upper_bound=nbr_rad)
            knn_idx = knn_idx[:, 1:]
            src_idx = np.tile(np.arange(n_pts)[:, None], (1, max_nbr))
            valid = knn_idx < n_pts
            tgt_idx = np.where(valid, knn_idx, src_idx)
            topo_data["points"].append(patch_pts.astype(np.float32))
            topo_data["pairs"].append(np.stack([src_idx, tgt_idx], axis=-1))
            topo_data["valid"].append(valid)

        max_len = max(x.shape[0] for x in topo_data["points"])
        if max_len == 0:
            continue
        collated = {
            k: np.stack([np.pad(x, [(0, max_len - x.shape[0])] + [(0, 0)] * (x.ndim - 1)) for x in v], axis=0)
            for k, v in topo_data.items()
        }
        b_pts = torch.tensor(collated["points"], dtype=torch.float32, device=device)
        b_prs = torch.tensor(collated["pairs"], dtype=torch.long, device=device)
        b_val = torch.tensor(collated["valid"], dtype=torch.bool, device=device)
        with torch.inference_mode():
            if is_road_plus:
                scores = net.infer_toponet(img_features[b_idx], b_pts, b_prs, b_val, img_masks[b_idx], img_orientations[b_idx])
            else:
                scores = net.infer_toponet(img_features[b_idx], b_pts, b_prs, b_val)
        scores_np = torch.where(torch.isnan(scores), -100.0, scores).squeeze(-1).cpu().numpy()
        for bi in range(scores_np.shape[0]):
            for si in range(scores_np.shape[1]):
                for pi in range(scores_np.shape[2]):
                    if not collated["valid"][bi, si, pi]:
                        continue
                    sp, tp = collated["pairs"][bi, si, pi]
                    sa, ta = idx_maps[bi][sp], idx_maps[bi][tp]
                    edge_scores[(sa, ta)] += float(scores_np[bi, si, pi])
                    edge_counts[(sa, ta)] += 1.0

    pred_edges = [e for e, s in edge_scores.items() if (s / edge_counts[e]) > float(config["TOPO_THRESHOLD"])]
    pred_edges_arr = np.array(pred_edges, dtype=np.int32).reshape(-1, 2)
    pred_nodes_rc = graph_points[:, ::-1]
    return pred_nodes_rc, pred_edges_arr, fused_kp_u8, fused_rd_u8


def _draw_gt_graph_rgb(img_rgb: np.ndarray, gt_graph_path: Path) -> np.ndarray:
    """Draw SpaceNet GT graph in cyan/bright-green onto RGB image for crisp GT vs Pred comparison."""
    with gt_graph_path.open("rb") as f:
        gt_graph = pickle.load(f)
    gt_nodes, gt_edges = graph_utils.convert_from_sat2graph_format(gt_graph)
    out_bgr = cv2.cvtColor(img_rgb.copy(), cv2.COLOR_RGB2BGR)
    h = out_bgr.shape[0]
    if len(gt_nodes):
        # sat2graph stores (400 - r, c); convert to (x=c, y=r)
        rc = np.stack([h - gt_nodes[:, 0], gt_nodes[:, 1]], axis=1)
        for u, v in gt_edges:
            cv2.line(out_bgr, (int(rc[u, 1]), int(rc[u, 0])), (int(rc[v, 1]), int(rc[v, 0])), (0, 230, 118), 3)
        for r, c in rc:
            cv2.circle(out_bgr, (int(c), int(r)), 3, (255, 255, 0), -1)
    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)


def _draw_graph_overlay_rgb(img_rgb: np.ndarray, pred_nodes_rc: np.ndarray, pred_edges: np.ndarray) -> np.ndarray:
    """Render SAM-Road orange/yellow road graph overlay in RGB."""
    h = img_rgb.shape[0]
    bgr = triage.visualize_image_and_graph(img_rgb.copy(), pred_nodes_rc / float(h), pred_edges, h)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _draw_dg_error_overlay_rgb(img_rgb: np.ndarray, pred_bool: np.ndarray, truth_bool: np.ndarray) -> np.ndarray:
    """Render TP=green, FP=red, FN=cyan error overlay over subtly dimmed satellite imagery."""
    canvas = (img_rgb.astype(np.float32) * 0.55).astype(np.uint8)
    tp = np.logical_and(pred_bool, truth_bool)
    fp = np.logical_and(pred_bool, ~truth_bool)
    fn = np.logical_and(~pred_bool, truth_bool)
    canvas[fn] = [0, 210, 255]    # Cyan: Missed GT road
    canvas[fp] = [255, 65, 54]    # Red: False positive
    canvas[tp] = [46, 204, 64]    # Green: True positive
    return canvas


def _save_contact_sheet(panels: list[tuple[str, np.ndarray]], suptitle: str, out_path: Path, ncols: int = 4):
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.9, nrows * 4.35), facecolor="#F8FAFC")
    axes_flat = np.array(axes).reshape(-1)
    for ax in axes_flat:
        ax.axis("off")
    for idx, (title, img) in enumerate(panels):
        ax = axes_flat[idx]
        ax.imshow(img)
        ax.set_title(title, fontsize=9.2, fontweight="bold", color="#0F172A", pad=7)
    fig.suptitle(suptitle, fontsize=13, fontweight="bold", color="#0F172A", y=0.98)
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.015, top=0.92, wspace=0.06, hspace=0.24)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panels-only", action="store_true", help="Reuse cached pred_graph/pred_mask images in samples/ and rebuild panels only.")
    args = parser.parse_args()

    os.chdir(SAM_ROAD)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    samples_dir = PROJECT / "samples"
    spacenet_out = samples_dir / "spacenet"
    deepglobe_out = samples_dir / "deepglobe"
    docs_figures = PROJECT / "Docs" / "figures"
    docs_figures.mkdir(parents=True, exist_ok=True)

    # Pre-load saved APLS, DeepGlobe, and any cached node/edge counts from prior CSV
    existing_counts = {}
    csv_path = samples_dir / "summary_metrics_table.csv"
    if args.panels_only and csv_path.is_file():
        with csv_path.open(newline="") as f:
            for row in csv.DictReader(f):
                existing_counts[(row["tile_id"], row["exp_slug"])] = (int(row["nodes"]), int(row["edges"]))

    apls_cache = {}
    dg_cache = {}
    for spec in EXPERIMENTS:
        apls_cache[spec.slug] = {
            "validation": _load_apls_lookup(spec.val_dir),
            "test": _load_apls_lookup(spec.test_dir),
        }
        dg_cache[spec.slug] = _load_dg_lookup(spec.dg_dir)

    # Pre-load tile inputs for SpaceNet & DeepGlobe
    sn_tiles = []
    for city, items in SPACENET_SAMPLES.items():
        for tile_id, split in items:
            rgb_path = SAM_ROAD / "spacenet" / "RGB_1.0_meter" / f"{tile_id}__rgb.png"
            gt_mask_path = SAM_ROAD / "spacenet" / "processed" / f"road_mask_{tile_id}.png"
            gt_graph_path = SAM_ROAD / "spacenet" / "RGB_1.0_meter" / f"{tile_id}__gt_graph.p"
            img_rgb = read_rgb_img(str(rgb_path))
            gt_mask = cv2.imread(str(gt_mask_path), cv2.IMREAD_GRAYSCALE) > 0
            gt_graph_rgb = _draw_gt_graph_rgb(img_rgb, gt_graph_path)
            tdir = spacenet_out / city / tile_id
            tdir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(tdir / "raw_rgb.png"), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(tdir / "gt_mask.png"), gt_mask.astype(np.uint8) * 255)
            cv2.imwrite(str(tdir / "gt_graph.png"), cv2.cvtColor(gt_graph_rgb, cv2.COLOR_RGB2BGR))
            sn_tiles.append((city, tile_id, split, img_rgb, gt_mask, gt_graph_rgb, tdir))

    dg_root = PROJECT / "data" / "deepglobe_roads" / "datasetdg" / "ROAD" / "eval"
    dg_tiles = []
    for stem in DEEPGLOBE_SAMPLES:
        sat_bgr = cv2.imread(str(dg_root / "images" / f"{stem}_sat.jpg"))
        sat_rgb = cv2.cvtColor(sat_bgr, cv2.COLOR_BGR2RGB)
        sat_rgb = cv2.resize(sat_rgb, (sat_rgb.shape[1] // 2, sat_rgb.shape[0] // 2), interpolation=cv2.INTER_AREA)
        truth_u8 = cv2.imread(str(dg_root / "masks" / f"{stem}_mask.png"), cv2.IMREAD_GRAYSCALE)
        truth_u8 = cv2.resize(truth_u8, (sat_rgb.shape[1], sat_rgb.shape[0]), interpolation=cv2.INTER_AREA)
        truth_bool = truth_u8 >= 128
        # Green GT road overlay
        gt_overlay = sat_rgb.copy()
        gt_overlay[truth_bool] = (0.35 * gt_overlay[truth_bool] + 0.65 * np.array([0, 230, 118])).astype(np.uint8)
        tdir = deepglobe_out / stem
        tdir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tdir / "raw_sat.png"), cv2.cvtColor(sat_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(tdir / "gt_mask.png"), truth_bool.astype(np.uint8) * 255)
        cv2.imwrite(str(tdir / "gt_overlay.png"), cv2.cvtColor(gt_overlay, cv2.COLOR_RGB2BGR))
        dg_tiles.append((stem, sat_rgb, truth_bool, gt_overlay, tdir))

    # Track panels and metrics per tile
    sn_panels = {tile_id: [("Input RGB", img_rgb), ("GT Road Graph", gt_graph_rgb)]
                 for _, tile_id, _, img_rgb, _, gt_graph_rgb, _ in sn_tiles}
    dg_panels = {stem: [("Input Sat (512px)", sat_rgb), ("GT Road Mask", gt_overlay)]
                 for stem, sat_rgb, _, gt_overlay, _ in dg_tiles}
    sn_rendered = defaultdict(dict)  # (tile_id, slug) -> (viz_rgb, metrics_dict)
    dg_rendered = defaultdict(dict)  # (stem, slug) -> (graph_rgb, err_rgb, metrics_dict)
    csv_rows = []

    for spec in EXPERIMENTS:
        print(f"=== Running / Collecting {spec.slug} ({spec.label}) ===")
        cfg = load_config(str(SAM_ROAD / spec.config_rel))
        road_thresh = spec.road_thresh_override if spec.road_thresh_override is not None else float(cfg["ROAD_THRESHOLD"])

        # Lazy-load model on GPU only if at least one sample needs inference
        net = None
        net_cfg = None

        def ensure_model():
            nonlocal net, net_cfg
            if net is None:
                net, net_cfg = _load_model_for_spec(spec, device)
            return net, net_cfg

        # 1. SpaceNet samples
        for city, tile_id, split, img_rgb, gt_mask, _, tdir in sn_tiles:
            saved_dir = spec.val_dir if split == "validation" else spec.test_dir
            saved_root = (SAM_ROAD / "save" / saved_dir) if saved_dir else None
            viz_path = (saved_root / "viz" / f"{tile_id}.png") if saved_root else None
            mask_path = (saved_root / "mask" / f"{tile_id}_road.png") if saved_root else None
            graph_path = (saved_root / "graph" / f"{tile_id}.p") if saved_root else None
            cached_graph = tdir / f"pred_graph_{spec.slug}.png"
            cached_mask = tdir / f"pred_mask_{spec.slug}.png"

            if args.panels_only and cached_graph.is_file() and cached_mask.is_file():
                viz_rgb = cv2.cvtColor(cv2.imread(str(cached_graph)), cv2.COLOR_BGR2RGB)
                pred_bool = cv2.imread(str(cached_mask), cv2.IMREAD_GRAYSCALE) >= 128
                n_nodes, n_edges = existing_counts.get((tile_id, spec.slug), _graph_stats_from_pickle(graph_path) if graph_path else (0, 0))
            elif viz_path and viz_path.is_file() and mask_path and mask_path.is_file():
                viz_rgb = cv2.cvtColor(cv2.imread(str(viz_path)), cv2.COLOR_BGR2RGB)
                road_u8 = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                pred_bool = road_u8 >= int(255 * road_thresh)
                n_nodes, n_edges = _graph_stats_from_pickle(graph_path)
                cv2.imwrite(str(cached_graph), cv2.cvtColor(viz_rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(cached_mask), pred_bool.astype(np.uint8) * 255)
            else:
                model, mcfg = ensure_model()
                p_nodes, p_edges, _, road_u8 = _infer_tile_graph_and_mask(
                    model, img_rgb, mcfg, device, int(mcfg.get("INFER_PATCHES_PER_EDGE", 16))
                )
                viz_rgb = _draw_graph_overlay_rgb(img_rgb, p_nodes, p_edges)
                pred_bool = road_u8 >= int(255 * road_thresh)
                n_nodes, n_edges = int(len(p_nodes)), int(len(p_edges))
                cv2.imwrite(str(cached_graph), cv2.cvtColor(viz_rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(cached_mask), pred_bool.astype(np.uint8) * 255)

            bin_m = _compute_binary_metrics(pred_bool, gt_mask)
            apls_val = apls_cache[spec.slug][split].get(tile_id)

            apls_str = f"APLS={apls_val:.3f}" if apls_val is not None else "APLS=fresh"
            panel_title = f"{spec.label}\n{apls_str} | IoU={bin_m['iou']:.2f} cl={bin_m['cldice']:.2f}"
            sn_panels[tile_id].append((panel_title, viz_rgb))
            sn_rendered[tile_id][spec.slug] = (viz_rgb, {**bin_m, "apls": apls_val, "nodes": n_nodes, "edges": n_edges})
            csv_rows.append({
                "dataset": "spacenet", "group": city, "tile_id": tile_id, "split": split,
                "exp_slug": spec.slug, "exp_label": spec.label, "run_id": spec.run_id,
                "apls": f"{apls_val:.4f}" if apls_val is not None else "",
                "iou": f"{bin_m['iou']:.4f}", "cldice": f"{bin_m['cldice']:.4f}",
                "nodes": n_nodes, "edges": n_edges,
            })

        # 2. DeepGlobe samples (mask + full TopoNet graph overlay!)
        for stem, sat_rgb, truth_bool, _, tdir in dg_tiles:
            cached_mask = tdir / f"pred_mask_{spec.slug}.png"
            cached_graph = tdir / f"pred_graph_{spec.slug}.png"
            cached_err = tdir / f"pred_error_overlay_{spec.slug}.png"
            if args.panels_only and cached_mask.is_file() and cached_graph.is_file() and cached_err.is_file():
                pred_bool = cv2.imread(str(cached_mask), cv2.IMREAD_GRAYSCALE) >= 128
                graph_rgb = cv2.cvtColor(cv2.imread(str(cached_graph)), cv2.COLOR_BGR2RGB)
                err_rgb = cv2.cvtColor(cv2.imread(str(cached_err)), cv2.COLOR_BGR2RGB)
                p_nodes_cnt, p_edges_cnt = existing_counts.get((f"{stem}_sat", spec.slug), (0, 0))
            else:
                model, mcfg = ensure_model()
                p_nodes, p_edges, _, road_u8 = _infer_tile_graph_and_mask(model, sat_rgb, mcfg, device, patches_per_edge=4)
                saved_dg_pred = (SAM_ROAD / "save" / spec.dg_dir / f"{stem}_sat_pred.png") if spec.dg_dir else None
                if saved_dg_pred and saved_dg_pred.is_file():
                    pred_bool = cv2.imread(str(saved_dg_pred), cv2.IMREAD_GRAYSCALE) >= 128
                else:
                    pred_bool = road_u8 >= 128
                graph_rgb = _draw_graph_overlay_rgb(sat_rgb, p_nodes, p_edges)
                err_rgb = _draw_dg_error_overlay_rgb(sat_rgb, pred_bool, truth_bool)
                cv2.imwrite(str(cached_mask), pred_bool.astype(np.uint8) * 255)
                cv2.imwrite(str(cached_graph), cv2.cvtColor(graph_rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(cached_err), cv2.cvtColor(err_rgb, cv2.COLOR_RGB2BGR))
                p_nodes_cnt, p_edges_cnt = len(p_nodes), len(p_edges)

            dg_saved_item = dg_cache[spec.slug].get(stem)
            if dg_saved_item is not None:
                iou_v, cl_v = float(dg_saved_item["iou"]), float(dg_saved_item["cldice"])
            else:
                bm = _compute_binary_metrics(pred_bool, truth_bool)
                iou_v, cl_v = bm["iou"], bm["cldice"]

            dg_panels[stem].append((f"{spec.label}\nIoU={iou_v:.3f} | clDice={cl_v:.3f}", graph_rgb))
            dg_rendered[stem][spec.slug] = (graph_rgb, err_rgb, {"iou": iou_v, "cldice": cl_v, "nodes": p_nodes_cnt, "edges": p_edges_cnt})
            csv_rows.append({
                "dataset": "deepglobe", "group": "deepglobe_eval", "tile_id": f"{stem}_sat", "split": "eval_zero_shot",
                "exp_slug": spec.slug, "exp_label": spec.label, "run_id": spec.run_id,
                "apls": "", "iou": f"{iou_v:.4f}", "cldice": f"{cl_v:.4f}",
                "nodes": int(p_nodes_cnt), "edges": int(p_edges_cnt),
            })

        if net is not None:
            del net
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Save per-tile all-experiment contact sheets
    for city, tile_id, split, _, _, _, tdir in sn_tiles:
        _save_contact_sheet(
            sn_panels[tile_id],
            f"SpaceNet Qualitative & Topology Comparison — {tile_id} ({split})",
            tdir / "comparison_grid.png",
            ncols=4,
        )
    for stem, _, _, _, tdir in dg_tiles:
        _save_contact_sheet(
            dg_panels[stem],
            f"DeepGlobe Zero-Shot Graph Extraction Across Experiments — {stem}_sat (1 m/px)",
            tdir / "comparison_grid.png",
            ncols=4,
        )

    # Save publication-style Khartoum diagnostic panel matching viz_paris24 / viz_shanghai485 / viz_vegas1308
    kh_rows = [
        ("AOI_5_Khartoum_386", [
            ("Input RGB\n(AOI_5_Khartoum_386)", None),
            ("Controlled Baseline (0f2622)\nAPLS = 0.702", "03_baseline_0f2622"),
            ("Exp 6 Default (T=0.705)\nAPLS = 0.510", "10_exp6_3f4db2"),
            ("Exp 6 Calibrated (T=0.55, R=0.28)\nAPLS = 0.826 (+0.316)", "11_exp6_cal_3f4db2"),
        ]),
        ("AOI_5_Khartoum_313", [
            ("Input RGB\n(AOI_5_Khartoum_313)", None),
            ("Exp 1 PairScale (b5f7e7)\nAPLS = 0.417", "05_exp1_b5f7e7"),
            ("Controlled Baseline (0f2622)\nAPLS = 0.704", "03_baseline_0f2622"),
            ("Exp 3 +Endpoint Radar (0ddc3c)\nAPLS = 0.759 (+0.342)", "07_exp3_0ddc3c"),
        ]),
        ("AOI_5_Khartoum_49", [
            ("Input RGB\n(AOI_5_Khartoum_49)", None),
            ("Exp 2 +Corridor (05c11a)\nAPLS = 0.724", "06_exp2_05c11a"),
            ("Controlled Baseline (0f2622)\nAPLS = 0.935", "03_baseline_0f2622"),
            ("Exp 4 +ViT Mid 5 (93aafa)\nAPLS = 0.959 (+0.235)", "08_exp4_93aafa"),
        ]),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(16.0, 13.4), facecolor="#F8FAFC")
    tile_rgb_map = {t[1]: t[3] for t in sn_tiles}
    for r_i, (tid, cols) in enumerate(kh_rows):
        for c_i, (title, slug) in enumerate(cols):
            ax = axes[r_i, c_i]
            img = tile_rgb_map[tid] if slug is None else sn_rendered[tid][slug][0]
            ax.imshow(img)
            ax.set_title(title, fontsize=10, fontweight="bold", color="#0F172A", pad=7)
            ax.axis("off")
    fig.suptitle(
        "AOI_5_Khartoum Qualitative & Graph Diagnostics: Calibration, Endpoint Radar & ViT-Mid Recovery",
        fontsize=14, fontweight="bold", color="#0F172A", y=0.98,
    )
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.015, top=0.915, wspace=0.05, hspace=0.22)
    for out_p in [spacenet_out / "AOI_5_Khartoum" / "khartoum_summary_panel.png", docs_figures / "viz_khartoum_arid_diagnostics.png"]:
        fig.savefig(out_p, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Save publication-style DeepGlobe Zero-Shot comparison panel (Graph + TP/FP/FN overlay)
    dg_focus = ["229907", "140314", "237186"]
    fig, axes = plt.subplots(3, 7, figsize=(24.5, 11.8), facecolor="#F8FAFC")
    dg_map = {t[0]: (t[1], t[3]) for t in dg_tiles}
    dg_cols = [
        ("Input Sat", "raw"),
        ("GT Mask", "gt"),
        ("Official E10", "01_official_e10"),
        ("Baseline (0f2622)", "03_baseline_0f2622"),
        ("Exp 4 (93aafa)", "08_exp4_93aafa"),
        ("Exp 6 (3f4db2)", "10_exp6_3f4db2"),
        ("Model 2 (b28b2d)", "12_model2_b28b2d"),
    ]
    for r_i, stem in enumerate(dg_focus):
        raw_sat, gt_ov = dg_map[stem]
        for c_i, (cname, slug) in enumerate(dg_cols):
            ax = axes[r_i, c_i]
            if slug == "raw":
                ax.imshow(raw_sat)
                ax.set_title(f"{stem}_sat\nInput (512px)", fontsize=9.5, fontweight="bold", color="#0F172A", pad=7)
            elif slug == "gt":
                ax.imshow(gt_ov)
                ax.set_title(f"{stem}_mask\nGround Truth", fontsize=9.5, fontweight="bold", color="#0F172A", pad=7)
            else:
                g_rgb, _, m = dg_rendered[stem][slug]
                ax.imshow(g_rgb)
                ax.set_title(f"{cname}\nIoU={m['iou']:.3f} cl={m['cldice']:.3f}", fontsize=9.5, fontweight="bold", color="#0F172A", pad=7)
            ax.axis("off")
    fig.suptitle(
        "DeepGlobe Zero-Shot Road Mask & TopoNet Graph Extraction Across Experiments (SpaceNet -> DeepGlobe, 1 m/px)",
        fontsize=14, fontweight="bold", color="#0F172A", y=0.98,
    )
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.015, top=0.905, wspace=0.05, hspace=0.24)
    for out_p in [deepglobe_out / "deepglobe_summary_panel.png", docs_figures / "viz_deepglobe_zeroshot_comparison.png"]:
        fig.savefig(out_p, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Write CSV summary + README
    csv_path = samples_dir / "summary_metrics_table.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    readme_lines = [
        "# Sample Evaluations Gallery: SpaceNet (All 4 Cities) & DeepGlobe",
        "",
        "This folder contains curated sample tiles, ground-truth masks/graphs, and evaluated predictions across **all 12 completed model configurations** (`Official E10`, `SAM-Road++ 5ep Ref`, `Controlled Baseline`, `Phase 1 Curved`, `Exp 1` – `Exp 6`, `Exp 6 Calibrated`, and `Model 2 Decoupled Head`).",
        "",
        "## Folder Structure",
        "- `spacenet/` — 13 tiles across all 4 SpaceNet cities (`AOI_2_Vegas`, `AOI_3_Paris`, `AOI_4_Shanghai`, **`AOI_5_Khartoum`**), covering both `validation` and held-out `test` splits.",
        "- `spacenet/AOI_5_Khartoum/khartoum_summary_panel.png` — Side-by-side Khartoum diagnostic sheet (also in `Docs/figures/viz_khartoum_arid_diagnostics.png`).",
        "- `deepglobe/` — 8 diverse DeepGlobe evaluation tiles (`1024x1024` downsampled `0.5x` to `512x512` at `1 m/px`) with full predicted masks, TP/FP/FN error maps (`pred_error_overlay_*.png`), and **extracted TopoNet road graphs** (`pred_graph_*.png`).",
        "- `deepglobe/deepglobe_summary_panel.png` — DeepGlobe zero-shot cross-experiment showcase (also in `Docs/figures/viz_deepglobe_zeroshot_comparison.png`).",
        "- `summary_metrics_table.csv` — Exact per-tile metrics (`APLS` where pre-evaluated + `IoU`, `clDice`, `nodes`, `edges`) for every experiment.",
        "",
        "## Selected Tiles",
        "### SpaceNet (All 4 Cities)",
    ]
    for city, items in SPACENET_SAMPLES.items():
        readme_lines.append(f"- **{city}**: " + ", ".join(f"`{t}` ({s})" for t, s in items))
    readme_lines += [
        "",
        "### DeepGlobe Zero-Shot",
        "- **Eval tiles (`512x512`)**: " + ", ".join(f"`{s}_sat`" for s in DEEPGLOBE_SAMPLES),
        "",
        "To regenerate all sample images from checkpoints/saved predictions:",
        "```bash",
        "python3 scripts/generate_sample_evaluations.py",
        "```",
    ]
    (samples_dir / "README.md").write_text("\n".join(readme_lines) + "\n")
    print(f"Done! Wrote {len(csv_rows)} metric rows to {csv_path} and sample panels to {samples_dir}")


if __name__ == "__main__":
    main()

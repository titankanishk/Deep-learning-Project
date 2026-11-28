"""Datasets for SpaceNet 3, DeepGlobe, and Synthetic Road-Graph Stress Benchmark."""

from __future__ import annotations

import json
import math
import os
import os.path as osp
import pickle
import random
from typing import Any

import cv2
import numpy as np
import torch
from skimage.morphology import skeletonize
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _normalize_image(img_rgb: np.ndarray) -> torch.Tensor:
    arr = img_rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1)).float()


def _orientation_from_mask(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Derives pi-periodic road tangent `(cos 2theta, sin 2theta)` from a binary road mask."""
    fmask = cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 1.0)
    gx = cv2.Sobel(fmask, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(fmask, cv2.CV_32F, 0, 1, ksize=3)
    # Structure tensor smooths gradient perpendicular to road; tangent is orthogonal to gradient
    jxx = cv2.GaussianBlur(gx * gx, (7, 7), 1.5)
    jyy = cv2.GaussianBlur(gy * gy, (7, 7), 1.5)
    jxy = cv2.GaussianBlur(gx * gy, (7, 7), 1.5)

    # Principal eigenvector of structure tensor points across road; add pi/2 for tangent along road
    grad_2theta = np.arctan2(2.0 * jxy, jxx - jyy)
    tang_2theta = grad_2theta + math.pi  # cos(2*(theta + pi/2)) = -cos(2theta)
    orient = np.stack([np.cos(tang_2theta), np.sin(tang_2theta)], axis=0).astype(np.float32)
    valid = (mask > 0.5).astype(np.float32)[None, ...]
    return orient * valid, valid


def _rasterize_graph_targets(
    gt_graph: dict[tuple[int, int], list[tuple[int, int]]],
    hw: tuple[int, int],
    road_width: int = 5,
    kp_sigma: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterizes road mask, keypoint heatmap, and edge-tangent orientation from a graph dict."""
    h, w = hw
    road_mask = np.zeros((h, w), dtype=np.float32)
    orient_c2 = np.zeros((h, w), dtype=np.float32)
    orient_s2 = np.zeros((h, w), dtype=np.float32)
    orient_cnt = np.zeros((h, w), dtype=np.float32)

    seen_edges = set()
    for u, nbrs in gt_graph.items():
        for v in nbrs:
            ek = tuple(sorted((u, v)))
            if ek in seen_edges:
                continue
            seen_edges.add(ek)
            dy = float(v[0] - u[0])
            dx = float(v[1] - u[1])
            if abs(dy) + abs(dx) < 1e-6:
                continue
            phi = math.atan2(dy, dx)
            c2, s2 = math.cos(2.0 * phi), math.sin(2.0 * phi)

            edge_canvas = np.zeros((h, w), dtype=np.uint8)
            cv2.line(edge_canvas, (int(u[1]), int(u[0])), (int(v[1]), int(v[0])), 1, thickness=road_width)
            m = edge_canvas > 0
            road_mask[m] = 1.0
            orient_c2[m] += c2
            orient_s2[m] += s2
            orient_cnt[m] += 1.0

    valid = orient_cnt > 0
    orient_vec = np.zeros((2, h, w), dtype=np.float32)
    if np.any(valid):
        c2_avg = orient_c2[valid] / orient_cnt[valid]
        s2_avg = orient_s2[valid] / orient_cnt[valid]
        mag = np.maximum(np.hypot(c2_avg, s2_avg), 1e-6)
        orient_vec[0, valid] = c2_avg / mag
        orient_vec[1, valid] = s2_avg / mag

    # Keypoint heatmap at degree-1 endpoints and degree >= 3 intersections
    kp_pts = [node for node, nbrs in gt_graph.items() if len(nbrs) != 2]
    kp_heatmap = _points_to_heatmap(kp_pts, hw, sigma=kp_sigma)
    return road_mask[None, ...], kp_heatmap[None, ...], orient_vec, valid.astype(np.float32)[None, ...]


def _points_to_heatmap(
    pts: list[tuple[int, int]],
    hw: tuple[int, int],
    sigma: float = 3.0,
) -> np.ndarray:
    h, w = hw
    heatmap = np.zeros((h, w), dtype=np.float32)
    if not pts:
        return heatmap
    radius = int(math.ceil(3.0 * sigma))
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    gaussian = np.exp(-(yy ** 2 + xx ** 2) / (2.0 * sigma ** 2)).astype(np.float32)

    for r, c in pts:
        r_i, c_i = int(round(r)), int(round(c))
        if not (0 <= r_i < h and 0 <= c_i < w):
            continue
        r0, r1 = max(0, r_i - radius), min(h, r_i + radius + 1)
        c0, c1 = max(0, c_i - radius), min(w, c_i + radius + 1)
        gr0, gr1 = r0 - (r_i - radius), r1 - (r_i - radius)
        gc0, gc1 = c0 - (c_i - radius), c1 - (c_i - radius)
        heatmap[r0:r1, c0:c1] = np.maximum(heatmap[r0:r1, c0:c1], gaussian[gr0:gr1, gc0:gc1])
    return heatmap


def _sample_candidate_pairs(
    gt_graph: dict[tuple[int, int], list[tuple[int, int]]],
    hw: tuple[int, int],
    max_pairs: int = 64,
    neighbor_radius: float = 64.0,
    rng: random.Random | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Samples balanced positive/negative node pairs `(src_yx, dst_yx, edge_labels, edge_valid)`."""
    rng = rng or random.Random(42)
    nodes = list(gt_graph.keys())
    src_yx = np.zeros((max_pairs, 2), dtype=np.float32)
    dst_yx = np.zeros((max_pairs, 2), dtype=np.float32)
    labels = np.zeros((max_pairs,), dtype=np.float32)
    valid = np.zeros((max_pairs,), dtype=np.float32)

    if len(nodes) < 2:
        return src_yx, dst_yx, labels, valid

    pos_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    neg_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    adj_sets = {u: set(nbrs) for u, nbrs in gt_graph.items()}

    for u in nodes:
        for v in gt_graph[u]:
            if u < v:
                pos_pairs.append((u, v))

    # Sample nearby non-connected nodes as hard negatives
    n_nodes = len(nodes)
    for _ in range(min(max_pairs * 4, n_nodes * 4)):
        u = nodes[rng.randrange(n_nodes)]
        v = nodes[rng.randrange(n_nodes)]
        if u == v or v in adj_sets[u]:
            continue
        dist = math.hypot(u[0] - v[0], u[1] - v[1])
        if 4.0 <= dist <= neighbor_radius:
            neg_pairs.append((u, v))

    rng.shuffle(pos_pairs)
    rng.shuffle(neg_pairs)
    half = max_pairs // 2
    chosen_pos = pos_pairs[:half]
    chosen_neg = neg_pairs[: max_pairs - len(chosen_pos)]
    chosen = [(u, v, 1.0) for u, v in chosen_pos] + [(u, v, 0.0) for u, v in chosen_neg]
    rng.shuffle(chosen)

    for idx, (u, v, lbl) in enumerate(chosen[:max_pairs]):
        src_yx[idx] = [float(u[0]), float(u[1])]
        dst_yx[idx] = [float(v[0]), float(v[1])]
        labels[idx] = lbl
        valid[idx] = 1.0

    return src_yx, dst_yx, labels, valid


def _keypoints_from_mask(road_mask: np.ndarray) -> list[tuple[int, int]]:
    skel = skeletonize(road_mask > 0.5)
    ys, xs = np.where(skel)
    pset = {(int(r), int(c)) for r, c in zip(ys, xs)}
    pts = []
    for r, c in pset:
        deg = sum(
            1
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if (dr != 0 or dc != 0) and (r + dr, c + dc) in pset
        )
        if deg != 2:
            pts.append((r, c))
    return pts


class SyntheticRoadTopoDataset(Dataset):
    """Deterministic synthetic curved-road + occlusion dataset for testing & MPS smoke runs."""

    def __init__(
        self,
        num_samples: int = 32,
        image_size: int = 256,
        max_pairs: int = 64,
        seed: int = 42,
        occlusion_prob: float = 0.65,
    ) -> None:
        self.num_samples = num_samples
        self.image_size = image_size
        self.max_pairs = max_pairs
        self.seed = seed
        self.occlusion_prob = occlusion_prob

    def __len__(self) -> int:
        return self.num_samples

    def _generate_sample(self, idx: int) -> tuple[np.ndarray, dict[tuple[int, int], list[tuple[int, int]]]]:
        rng = np.random.default_rng(self.seed + idx * 9973)
        h = w = self.image_size

        # Textured satellite-like terrain (greens/browns/urban grays)
        base = rng.uniform(55, 115, size=(3,)).astype(np.float32)
        noise = rng.normal(0, 12, size=(h, w, 3)).astype(np.float32)
        bg = np.clip(base[None, None, :] + noise, 0, 255).astype(np.uint8)
        bg = cv2.GaussianBlur(bg, (5, 5), 1.2)

        graph: dict[tuple[int, int], list[tuple[int, int]]] = {}
        n_roads = int(rng.integers(3, 6))
        margin = 16

        def add_polyline_to_graph(pts: list[tuple[int, int]]) -> None:
            for a, b in zip(pts[:-1], pts[1:]):
                if a == b:
                    continue
                graph.setdefault(a, []).append(b)
                graph.setdefault(b, []).append(a)

        # Build curved roads via quadratic Bezier curves
        road_pixels = np.zeros((h, w), dtype=np.uint8)
        for _ in range(n_roads):
            if rng.random() < 0.5:
                p0 = np.array([rng.integers(margin, h - margin), margin], dtype=np.float32)
                p2 = np.array([rng.integers(margin, h - margin), w - margin], dtype=np.float32)
            else:
                p0 = np.array([margin, rng.integers(margin, w - margin)], dtype=np.float32)
                p2 = np.array([h - margin, rng.integers(margin, w - margin)], dtype=np.float32)

            mid = 0.5 * (p0 + p2) + rng.uniform(-h * 0.28, h * 0.28, size=2)
            mid = np.clip(mid, margin, h - margin)

            ts = np.linspace(0.0, 1.0, 9)
            curve = [
                (
                    int(round(((1 - t) ** 2) * p0[0] + 2 * (1 - t) * t * mid[0] + (t ** 2) * p2[0])),
                    int(round(((1 - t) ** 2) * p0[1] + 2 * (1 - t) * t * mid[1] + (t ** 2) * p2[1])),
                )
                for t in ts
            ]
            add_polyline_to_graph(curve)
            for a, b in zip(curve[:-1], curve[1:]):
                cv2.line(road_pixels, (a[1], a[0]), (b[1], b[0]), 1, thickness=5)

        # Paint asphalt road surface onto RGB
        asphalt = np.array([155, 155, 162], dtype=np.float32) + rng.normal(0, 8, size=(h, w, 3))
        asphalt = np.clip(asphalt, 0, 255).astype(np.uint8)
        mask_3 = road_pixels[..., None] > 0
        img = np.where(mask_3, asphalt, bg)

        # Optional synthetic tree/shadow occlusion over part of a road
        if rng.random() < self.occlusion_prob:
            ys, xs = np.where(road_pixels > 0)
            if len(ys) > 0:
                pick = int(rng.integers(0, len(ys)))
                cy, cx = int(ys[pick]), int(xs[pick])
                rad = int(rng.integers(7, 13))
                cv2.circle(img, (cx, cy), rad, (36, 78, 34), thickness=-1)

        return img, graph

    def __getitem__(self, idx: int) -> dict[str, Any]:
        img_rgb, gt_graph = self._generate_sample(idx)
        hw = (self.image_size, self.image_size)
        road_mask, kp_heatmap, orient_vec, orient_mask = _rasterize_graph_targets(gt_graph, hw)
        src_yx, dst_yx, edge_labels, edge_valid = _sample_candidate_pairs(
            gt_graph, hw, max_pairs=self.max_pairs, rng=random.Random(self.seed + idx)
        )
        return {
            "image": _normalize_image(img_rgb),
            "image_rgb": img_rgb,
            "road_mask": torch.from_numpy(road_mask),
            "keypoint_heatmap": torch.from_numpy(kp_heatmap),
            "orientation_vec": torch.from_numpy(orient_vec),
            "orientation_mask": torch.from_numpy(orient_mask),
            "src_yx": torch.from_numpy(src_yx),
            "dst_yx": torch.from_numpy(dst_yx),
            "edge_labels": torch.from_numpy(edge_labels),
            "edge_valid": torch.from_numpy(edge_valid),
            "tile_id": f"synth_{idx:04d}",
            "gt_graph": gt_graph,
        }


class SpaceNetRoadTopoDataset(Dataset):
    """Loader for standardized SpaceNet 3 tiles (`RGB_1.0_meter` + `*_gt_graph.p` + `data_split.json`)."""

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        crop_size: int = 256,
        max_pairs: int = 64,
    ) -> None:
        self.root_dir = root_dir
        self.split = split
        self.crop_size = crop_size
        self.max_pairs = max_pairs

        split_path = osp.join(root_dir, "data_split.json")
        with open(split_path, "r", encoding="utf-8") as f:
            splits = json.load(f)
        self.indices: list[str] = splits[split]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        tile_id = str(self.indices[idx])
        rgb_dir = osp.join(self.root_dir, "RGB_1.0_meter")
        img_path = osp.join(rgb_dir, f"{tile_id}__rgb.png")
        if not osp.exists(img_path):
            img_path = osp.join(rgb_dir, f"{tile_id}.png")
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            raise FileNotFoundError(f"SpaceNet image not found: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        graph_path = osp.join(rgb_dir, f"{tile_id}__gt_graph.p")
        if not osp.exists(graph_path):
            graph_path = osp.join(rgb_dir, f"{tile_id}_gt_graph.p")
        with open(graph_path, "rb") as f:
            gt_graph = pickle.load(f)

        h, w = img_rgb.shape[:2]
        if h != self.crop_size or w != self.crop_size:
            scale_y, scale_x = self.crop_size / h, self.crop_size / w
            img_rgb = cv2.resize(img_rgb, (self.crop_size, self.crop_size), interpolation=cv2.INTER_LINEAR)
            scaled_graph: dict[tuple[int, int], list[tuple[int, int]]] = {}
            for u, nbrs in gt_graph.items():
                su = (int(round(u[0] * scale_y)), int(round(u[1] * scale_x)))
                scaled_graph[su] = [(int(round(v[0] * scale_y)), int(round(v[1] * scale_x))) for v in nbrs]
            gt_graph = scaled_graph

        hw = (self.crop_size, self.crop_size)
        road_mask, kp_heatmap, orient_vec, orient_mask = _rasterize_graph_targets(gt_graph, hw)
        src_yx, dst_yx, edge_labels, edge_valid = _sample_candidate_pairs(
            gt_graph, hw, max_pairs=self.max_pairs, rng=random.Random(idx)
        )
        return {
            "image": _normalize_image(img_rgb),
            "image_rgb": img_rgb,
            "road_mask": torch.from_numpy(road_mask),
            "keypoint_heatmap": torch.from_numpy(kp_heatmap),
            "orientation_vec": torch.from_numpy(orient_vec),
            "orientation_mask": torch.from_numpy(orient_mask),
            "src_yx": torch.from_numpy(src_yx),
            "dst_yx": torch.from_numpy(dst_yx),
            "edge_labels": torch.from_numpy(edge_labels),
            "edge_valid": torch.from_numpy(edge_valid),
            "tile_id": tile_id,
            "gt_graph": gt_graph,
        }


class DeepGlobeRoadTopoDataset(Dataset):
    """Loader for DeepGlobe `<id>_sat.*` + `<id>_mask.*` (or optional preprocessed `_gt_graph.p`)."""

    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        graphs_dir: str | None = None,
        crop_size: int = 256,
        max_pairs: int = 64,
    ) -> None:
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.graphs_dir = graphs_dir
        self.crop_size = crop_size
        self.max_pairs = max_pairs

        self.samples: list[tuple[str, str, str]] = []
        for fname in sorted(os.listdir(images_dir)):
            if "_sat." not in fname:
                continue
            tile_id = fname.split("_sat.")[0]
            mask_path = osp.join(masks_dir, f"{tile_id}_mask.png")
            if not osp.exists(mask_path):
                mask_path = osp.join(masks_dir, f"{tile_id}.png")
            if osp.exists(mask_path):
                self.samples.append((tile_id, osp.join(images_dir, fname), mask_path))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        tile_id, img_path, mask_path = self.samples[idx]
        img_rgb = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        mask_gray = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        img_rgb = cv2.resize(img_rgb, (self.crop_size, self.crop_size), interpolation=cv2.INTER_LINEAR)
        mask_bin = (cv2.resize(mask_gray, (self.crop_size, self.crop_size), interpolation=cv2.INTER_NEAREST) > 127).astype(np.float32)

        hw = (self.crop_size, self.crop_size)
        gt_graph: dict[tuple[int, int], list[tuple[int, int]]] = {}
        if self.graphs_dir and osp.exists(osp.join(self.graphs_dir, f"{tile_id}_gt_graph.p")):
            with open(osp.join(self.graphs_dir, f"{tile_id}_gt_graph.p"), "rb") as f:
                gt_graph = pickle.load(f)
            road_mask, kp_heatmap, orient_vec, orient_mask = _rasterize_graph_targets(gt_graph, hw)
        else:
            road_mask = mask_bin[None, ...]
            orient_vec, orient_mask = _orientation_from_mask(mask_bin)
            kp_pts = _keypoints_from_mask(mask_bin)
            kp_heatmap = _points_to_heatmap(kp_pts, hw)[None, ...]

        src_yx, dst_yx, edge_labels, edge_valid = _sample_candidate_pairs(
            gt_graph, hw, max_pairs=self.max_pairs, rng=random.Random(idx)
        )
        return {
            "image": _normalize_image(img_rgb),
            "image_rgb": img_rgb,
            "road_mask": torch.from_numpy(road_mask),
            "keypoint_heatmap": torch.from_numpy(kp_heatmap),
            "orientation_vec": torch.from_numpy(orient_vec),
            "orientation_mask": torch.from_numpy(orient_mask),
            "src_yx": torch.from_numpy(src_yx),
            "dst_yx": torch.from_numpy(dst_yx),
            "edge_labels": torch.from_numpy(edge_labels),
            "edge_valid": torch.from_numpy(edge_valid),
            "tile_id": tile_id,
            "gt_graph": gt_graph,
        }


def collate_road_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collates tensors while keeping variable-size metadata (`tile_id`, `gt_graph`, `image_rgb`)."""
    tensor_keys = [
        "image",
        "road_mask",
        "keypoint_heatmap",
        "orientation_vec",
        "orientation_mask",
        "src_yx",
        "dst_yx",
        "edge_labels",
        "edge_valid",
    ]
    out: dict[str, Any] = {k: torch.stack([item[k] for item in batch], dim=0) for k in tensor_keys}
    out["tile_id"] = [item["tile_id"] for item in batch]
    out["gt_graph"] = [item["gt_graph"] for item in batch]
    out["image_rgb"] = [item["image_rgb"] for item in batch]
    return out


def build_dataloaders(cfg: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    """Builds `(train_loader, val_loader)` according to YAML `dataset` config."""
    ds_cfg = cfg["dataset"]
    kind = ds_cfg["type"]
    batch_size = int(cfg["train"].get("batch_size", 4))
    num_workers = int(cfg["train"].get("num_workers", 0))
    max_pairs = int(ds_cfg.get("max_pairs", 64))
    image_size = int(ds_cfg.get("image_size", 256))

    if kind == "synthetic":
        train_ds = SyntheticRoadTopoDataset(
            num_samples=int(ds_cfg.get("train_samples", 32)),
            image_size=image_size,
            max_pairs=max_pairs,
            seed=int(cfg.get("seed", 42)),
        )
        val_ds = SyntheticRoadTopoDataset(
            num_samples=int(ds_cfg.get("val_samples", 8)),
            image_size=image_size,
            max_pairs=max_pairs,
            seed=int(cfg.get("seed", 42)) + 10000,
        )
    elif kind == "spacenet":
        train_ds = SpaceNetRoadTopoDataset(
            root_dir=ds_cfg["root_dir"],
            split="train",
            crop_size=image_size,
            max_pairs=max_pairs,
        )
        val_ds = SpaceNetRoadTopoDataset(
            root_dir=ds_cfg["root_dir"],
            split=ds_cfg.get("val_split", "validation"),
            crop_size=image_size,
            max_pairs=max_pairs,
        )
    elif kind == "deepglobe":
        full_ds = DeepGlobeRoadTopoDataset(
            images_dir=ds_cfg["images_dir"],
            masks_dir=ds_cfg["masks_dir"],
            graphs_dir=ds_cfg.get("graphs_dir"),
            crop_size=image_size,
            max_pairs=max_pairs,
        )
        val_count = max(1, int(0.15 * len(full_ds)))
        train_count = len(full_ds) - val_count
        train_ds, val_ds = torch.utils.data.random_split(
            full_ds,
            [train_count, val_count],
            generator=torch.Generator().manual_seed(int(cfg.get("seed", 42))),
        )
    else:
        raise ValueError(f"Unsupported dataset type: {kind}")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_road_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_road_batch,
    )
    return train_loader, val_loader

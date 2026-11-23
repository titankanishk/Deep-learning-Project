"""
dataset.py
==========
Dataset and DataLoader for DeepGlobe Road Extraction with Continuous Road Graph Targets.
Supports deterministic 80/20 train/valid split, strict mask binarization (> 127),
dihedral data augmentation (flips and 90-degree rotations), cached and on-the-fly graph loading,
and Gaussian control-point heatmap generation.
"""

import glob
import os
import os.path as osp
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF

from graph_utils import (
    binarize_mask,
    extract_road_graph_from_mask,
    render_gaussian_heatmap,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def resolve_path(p):
    """Auto-resolves path between ./deep_globe and ../deep_globe."""
    if p and not osp.exists(p):
        alt = osp.join("..", p)
        if osp.exists(alt):
            return alt
    return p


class DeepGlobeRoadGraphDataset(Dataset):
    """
    Dataset for paired Satellite Images, Binary Road Masks, and Topological Road Graphs.
    """

    def __init__(
        self,
        data_root="./deep_globe",
        split="train",
        split_ratio=0.8,
        seed=42,
        augment=True,
        cache_dir="./deep_globe/cached_graphs",
        step_px=24.0,
        max_radius=80.0,
        heatmap_sigma=3.0,
        max_samples=-1,
    ):
        super().__init__()
        data_root = resolve_path(data_root)
        cache_dir = resolve_path(cache_dir)
        self.data_root = data_root
        self.split = split
        self.augment = augment and (split == "train")
        self.cache_dir = cache_dir
        self.step_px = step_px
        self.max_radius = max_radius
        self.heatmap_sigma = heatmap_sigma

        # Look in data_root/train for the paired dataset
        train_img_dir = osp.join(data_root, "train")
        all_sat_files = sorted(glob.glob(osp.join(train_img_dir, "*_sat.jpg")))

        if len(all_sat_files) == 0:
            raise FileNotFoundError(f"No *_sat.jpg found in {train_img_dir}")

        # Deterministic 80/20 train/valid split matching existing UNet+++ code
        rng = random.Random(seed)
        indices = list(range(len(all_sat_files)))
        rng.shuffle(indices)

        split_idx = int(len(indices) * split_ratio)
        if split == "train":
            selected_indices = indices[:split_idx]
        elif split in ["val", "valid"]:
            selected_indices = indices[split_idx:]
        elif split == "all":
            selected_indices = indices
        elif split == "test":
            # Unlabeled test set from data_root/test
            test_img_dir = osp.join(data_root, "test")
            all_sat_files = sorted(glob.glob(osp.join(test_img_dir, "*_sat.jpg")))
            selected_indices = list(range(len(all_sat_files)))
        else:
            raise ValueError(f"Unknown split: {split}")

        self.sat_files = [all_sat_files[i] for i in selected_indices]
        if max_samples > 0:
            self.sat_files = self.sat_files[:max_samples]

        self.has_masks = (split != "test")
        print(f"[DeepGlobeRoadGraphDataset] Split '{split}': {len(self.sat_files)} tiles (augment={self.augment})")

    def __len__(self):
        return len(self.sat_files)

    def _apply_dihedral_transforms(self, image_np, mask_np, vertices, width=1024, height=1024):
        """
        Applies consistent random dihedral augmentations:
        horizontal flip, vertical flip, and 90-degree rotations
        to image, mask, and vertex coordinates.
        """
        # 1. Random Horizontal Flip
        if random.random() > 0.5:
            image_np = np.fliplr(image_np).copy()
            if mask_np is not None:
                mask_np = np.fliplr(mask_np).copy()
            if len(vertices) > 0:
                vertices[:, 0] = (width - 1.0) - vertices[:, 0]

        # 2. Random Vertical Flip
        if random.random() > 0.5:
            image_np = np.flipud(image_np).copy()
            if mask_np is not None:
                mask_np = np.flipud(mask_np).copy()
            if len(vertices) > 0:
                vertices[:, 1] = (height - 1.0) - vertices[:, 1]

        # 3. Random 90-degree Rotations (k * 90 degrees counter-clockwise)
        k = random.choice([0, 1, 2, 3])
        if k > 0:
            image_np = np.rot90(image_np, k).copy()
            if mask_np is not None:
                mask_np = np.rot90(mask_np, k).copy()
            if len(vertices) > 0:
                for _ in range(k):
                    # Counter-clockwise: (x, y) -> (y, width - 1 - x)
                    old_x = vertices[:, 0].copy()
                    old_y = vertices[:, 1].copy()
                    vertices[:, 0] = old_y
                    vertices[:, 1] = (width - 1.0) - old_x

        return image_np, mask_np, vertices

    def __getitem__(self, idx):
        sat_path = self.sat_files[idx]
        stem = osp.basename(sat_path).replace("_sat.jpg", "")

        # 1. Load satellite image
        image_pil = Image.open(sat_path).convert("RGB")
        image_np = np.array(image_pil, dtype=np.uint8)
        h, w = image_np.shape[:2]

        if not self.has_masks:
            # Inference only (no masks or graphs)
            img_tensor = TF.to_tensor(image_pil)
            img_tensor = TF.normalize(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)
            return {
                "image": img_tensor,
                "image_id": stem,
                "path": sat_path,
                "height": h,
                "width": w,
            }

        # 2. Load mask and graph
        mask_path = sat_path.replace("_sat.jpg", "_mask.png")
        mask_pil = Image.open(mask_path).convert("RGB")
        bin_mask = binarize_mask(np.array(mask_pil), threshold=127)

        cached_npz = osp.join(self.cache_dir, f"{stem}_graph.npz") if self.cache_dir else None
        if cached_npz and osp.exists(cached_npz):
            with np.load(cached_npz) as data:
                vertices = data["vertices"].copy()
                edges = data["edges"].copy()
                candidate_pairs = data["candidate_pairs"].copy()
                pair_labels = data["pair_labels"].copy()
        else:
            graph_data = extract_road_graph_from_mask(
                bin_mask=bin_mask,
                step_px=self.step_px,
                max_radius=self.max_radius,
            )
            vertices = graph_data["vertices"].copy()
            edges = graph_data["edges"].copy()
            candidate_pairs = graph_data["candidate_pairs"].copy()
            pair_labels = graph_data["pair_labels"].copy()

        # 3. Apply Dihedral Augmentations
        if self.augment:
            image_np, bin_mask, vertices = self._apply_dihedral_transforms(
                image_np, bin_mask, vertices, width=w, height=h
            )

        # 4. Generate Gaussian keypoint heatmap from augmented vertices
        keypoint_heatmap = render_gaussian_heatmap(
            vertices=vertices,
            height=h,
            width=w,
            sigma=self.heatmap_sigma,
        )

        # 5. Convert Image to Normalized FloatTensor
        img_tensor = torch.from_numpy(image_np.transpose(2, 0, 1)).float() / 255.0
        img_tensor = TF.normalize(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        # 6. Convert Targets to Tensors
        mask_tensor = torch.from_numpy(bin_mask).unsqueeze(0).float()
        heatmap_tensor = torch.from_numpy(keypoint_heatmap).unsqueeze(0).float()
        vertices_tensor = torch.from_numpy(vertices).float()
        edges_tensor = torch.from_numpy(edges).long()
        candidate_pairs_tensor = torch.from_numpy(candidate_pairs).long()
        pair_labels_tensor = torch.from_numpy(pair_labels).float()

        return {
            "image": img_tensor,
            "mask": mask_tensor,
            "keypoint_heatmap": heatmap_tensor,
            "vertices": vertices_tensor,
            "edges": edges_tensor,
            "candidate_pairs": candidate_pairs_tensor,
            "pair_labels": pair_labels_tensor,
            "image_id": stem,
            "height": h,
            "width": w,
        }


def collate_road_graph_batch(batch):
    """
    Custom collate function for batches with variable-sized graph vertices and edges.
    """
    images = torch.stack([b["image"] for b in batch], dim=0)
    image_ids = [b["image_id"] for b in batch]

    if "mask" not in batch[0]:
        return {
            "image": images,
            "image_id": image_ids,
            "path": [b.get("path", "") for b in batch],
            "height": [b["height"] for b in batch],
            "width": [b["width"] for b in batch],
        }

    masks = torch.stack([b["mask"] for b in batch], dim=0)
    keypoint_heatmaps = torch.stack([b["keypoint_heatmap"] for b in batch], dim=0)
    vertices = [b["vertices"] for b in batch]
    edges = [b["edges"] for b in batch]
    candidate_pairs = [b["candidate_pairs"] for b in batch]
    pair_labels = [b["pair_labels"] for b in batch]

    return {
        "image": images,
        "mask": masks,
        "keypoint_heatmap": keypoint_heatmaps,
        "vertices": vertices,
        "edges": edges,
        "candidate_pairs": candidate_pairs,
        "pair_labels": pair_labels,
        "image_id": image_ids,
        "height": [b["height"] for b in batch],
        "width": [b["width"] for b in batch],
    }


def build_road_dataloaders(
    data_root="./deep_globe",
    batch_size=4,
    num_workers=4,
    split_ratio=0.8,
    seed=42,
    cache_dir="./deep_globe/cached_graphs",
    step_px=24.0,
    max_radius=80.0,
    max_samples=-1,
):
    """
    Builds (train_loader, val_loader) for DeepGlobe Road Graph Extraction.
    """
    train_dataset = DeepGlobeRoadGraphDataset(
        data_root=data_root,
        split="train",
        split_ratio=split_ratio,
        seed=seed,
        augment=True,
        cache_dir=cache_dir,
        step_px=step_px,
        max_radius=max_radius,
        max_samples=max_samples,
    )

    val_dataset = DeepGlobeRoadGraphDataset(
        data_root=data_root,
        split="valid",
        split_ratio=split_ratio,
        seed=seed,
        augment=False,
        cache_dir=cache_dir,
        step_px=step_px,
        max_radius=max_radius,
        max_samples=max_samples,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_road_graph_batch,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_road_graph_batch,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader

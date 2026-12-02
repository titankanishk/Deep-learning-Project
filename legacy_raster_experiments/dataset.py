#!/usr/bin/env python3
"""
Road Extraction Dataset Loaders
Supports DeepGlobe Road Dataset and SpaceNet 3.
"""

import os
from PIL import Image
import numpy as np

class DeepGlobeRoadDataset:
    """
    Dataset loader for DeepGlobe Road Extraction Challenge.
    Returns:
        image: (H, W, 3) numpy array or PIL Image (RGB satellite image)
        mask:  (H, W) numpy array with values 0 (background) and 1 (road)
    """
    def __init__(self, root_dir, split="training", transform=None):
        self.split_dir = os.path.join(root_dir, "datasetdg", "ROAD", split)
        self.img_dir = os.path.join(self.split_dir, "images")
        self.mask_dir = os.path.join(self.split_dir, "masks")
        self.transform = transform

        if not os.path.exists(self.img_dir):
            raise FileNotFoundError(f"Directory not found: {self.img_dir}")

        # List all image files
        self.filenames = sorted([
            f.replace("_sat.jpg", "")
            for f in os.listdir(self.img_dir)
            if f.endswith("_sat.jpg")
        ])

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        file_id = self.filenames[idx]
        img_path = os.path.join(self.img_dir, f"{file_id}_sat.jpg")
        mask_path = os.path.join(self.mask_dir, f"{file_id}_mask.png")

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L") # Greyscale

        # Convert mask to binary {0, 1}
        mask_np = (np.array(mask) > 128).astype(np.uint8)

        if self.transform:
            image, mask_np = self.transform(image, mask_np)

        return np.array(image), mask_np

if __name__ == "__main__":
    data_root = os.path.join(os.path.dirname(__file__), "data", "deepglobe_roads")
    print(f"Loading DeepGlobe dataset from {data_root}...")
    dataset = DeepGlobeRoadDataset(data_root, split="training")
    print(f"Total training samples: {len(dataset)}")

    img, mask = dataset[0]
    print(f"Sample 0 -> Image shape: {img.shape}, dtype: {img.dtype}")
    print(f"Sample 0 -> Mask shape:  {mask.shape}, unique values: {np.unique(mask)}")
    print(f"Road pixel percentage: {(mask.sum() / mask.size) * 100:.2f}%")


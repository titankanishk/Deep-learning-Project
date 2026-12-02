import os
import glob
import random
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, ConcatDataset

class BaseRoadDataset(Dataset):
    def __init__(self, samples, img_size=512, is_train=True):
        """
        samples: list of (image_path, mask_path)
        """
        self.samples = samples
        self.img_size = img_size
        self.is_train = is_train

        # ImageNet normalization parameters
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self):
        return len(self.samples)

    def _apply_transforms(self, img, mask):
        # Data Augmentations for Training
        if self.is_train:
            # Random Crop if image is larger than target size
            w, h = img.size
            if w > self.img_size and h > self.img_size:
                x = random.randint(0, w - self.img_size)
                y = random.randint(0, h - self.img_size)
                img = img.crop((x, y, x + self.img_size, y + self.img_size))
                mask = mask.crop((x, y, x + self.img_size, y + self.img_size))
            else:
                img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
                mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)

            # Random Horizontal Flip
            if random.random() > 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

            # Random Vertical Flip
            if random.random() > 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
        else:
            # Deterministic Resize for Evaluation
            img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
            mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)

        # Convert to numpy and normalize
        img_np = np.array(img, dtype=np.float32) / 255.0
        img_np = (img_np - self.mean) / self.std
        img_tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).float()

        mask_np = (np.array(mask) > 128).astype(np.float32)
        mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).float()

        return img_tensor, mask_tensor

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        return self._apply_transforms(img, mask)

class DeepGlobeDataset(BaseRoadDataset):
    def __init__(self, data_root, split="training", img_size=512, is_train=True, max_samples=None):
        road_dir = os.path.join(data_root, "deepglobe_roads", "datasetdg", "ROAD", split)
        img_dir = os.path.join(road_dir, "images")
        mask_dir = os.path.join(road_dir, "masks")

        if not os.path.exists(img_dir):
            raise FileNotFoundError(f"DeepGlobe image directory not found: {img_dir}")

        filenames = sorted([
            f.replace("_sat.jpg", "")
            for f in os.listdir(img_dir)
            if f.endswith("_sat.jpg")
        ])

        if max_samples:
            filenames = filenames[:max_samples]

        samples = [
            (os.path.join(img_dir, f"{fid}_sat.jpg"), os.path.join(mask_dir, f"{fid}_mask.png"))
            for fid in filenames
        ]
        super().__init__(samples, img_size=img_size, is_train=is_train)

class SpaceNet3Dataset(BaseRoadDataset):
    def __init__(self, data_root, img_size=512, is_train=True, val_split=0.2):
        sn_dir = os.path.join(data_root, "SpaceNet_Roads_Sample")
        aois = sorted(glob.glob(os.path.join(sn_dir, "AOI_*_Roads_Sample")))

        all_samples = []
        for aoi in aois:
            rgb_dir = os.path.join(aoi, "RGB-PanSharpen")
            mask_dir = os.path.join(aoi, "masks")
            if not os.path.exists(mask_dir):
                continue
            for mask_path in sorted(glob.glob(os.path.join(mask_dir, "*_mask.png"))):
                chip_id = os.path.basename(mask_path).replace("_mask.png", "")
                img_path = os.path.join(rgb_dir, f"RGB-PanSharpen_{chip_id}.tif")
                if os.path.exists(img_path):
                    all_samples.append((img_path, mask_path))

        # Deterministic split
        random.seed(42)
        random.shuffle(all_samples)
        split_idx = int(len(all_samples) * (1.0 - val_split))

        if is_train:
            samples = all_samples[:split_idx]
        else:
            samples = all_samples[split_idx:]

        super().__init__(samples, img_size=img_size, is_train=is_train)

def get_road_dataset(dataset_name, data_root, img_size=512, is_train=True, max_samples=None):
    """
    Factory function for datasets.
    dataset_name: 'deepglobe', 'spacenet', or 'both'
    """
    if dataset_name.lower() == "deepglobe":
        split = "training" if is_train else "eval"
        return DeepGlobeDataset(data_root, split=split, img_size=img_size, is_train=is_train, max_samples=max_samples)
    elif dataset_name.lower() == "spacenet":
        return SpaceNet3Dataset(data_root, img_size=img_size, is_train=is_train)
    elif dataset_name.lower() == "both":
        dg = DeepGlobeDataset(data_root, split="training" if is_train else "eval",
                               img_size=img_size, is_train=is_train, max_samples=max_samples)
        sn = SpaceNet3Dataset(data_root, img_size=img_size, is_train=is_train)
        return ConcatDataset([dg, sn])
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}. Choose from ['deepglobe', 'spacenet', 'both']")


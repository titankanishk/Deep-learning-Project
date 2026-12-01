"""
DeepGlobe Road Extraction Dataset loader for UNet3Plus.

Dataset structure expected:
    deep_globe/
        train/
            <id>_sat.jpg   (RGB satellite image, 1024x1024)
            <id>_mask.png  (Binary mask: 255=road, 0=background, RGB)
        valid/
            <id>_sat.jpg
        test/
            <id>_sat.jpg

The mask PNGs are stored as RGB images where white (255,255,255) = road.
We convert them to single-channel binary labels: 0=background, 1=road.
"""

import os
import glob
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
import torchvision.transforms as T
import random


# ImageNet stats for normalisation (same as VOC loader)
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]


class DeepGlobeDataset(Dataset):
    """
    Binary road segmentation dataset.
    Returns:
        image  : FloatTensor (3, H, W) normalised
        mask   : LongTensor  (H, W)    values 0 or 1
    """

    def __init__(self, root, split='train', crop_size=512, augment=True):
        """
        Args:
            root      : path to deep_globe folder
            split     : 'train' | 'valid' | 'test'
            crop_size : square crop applied during training
            augment   : apply random flip / rotation augmentation
        """
        self.root      = root
        self.split     = split
        self.crop_size = crop_size
        self.augment   = augment and split == 'train'

        img_dir = os.path.join(root, split)
        self.images = sorted(glob.glob(os.path.join(img_dir, '*_sat.jpg')))

        if split in ['train']:
            # masks live beside the images for training
            self.masks = [p.replace('_sat.jpg', '_mask.png') for p in self.images]
            # sanity check
            missing = [m for m in self.masks if not os.path.exists(m)]
            if missing:
                raise FileNotFoundError(f"Missing masks: {missing[:5]}")
        elif split in ['valid']:
            # validation may or may not have masks – if missing, operate without them
            possible_masks = [p.replace('_sat.jpg', '_mask.png') for p in self.images]
            missing = [m for m in possible_masks if not os.path.exists(m)]
            if missing:
                print(f"[DeepGlobe] Warning: Validation masks missing for {len(missing)} images – validation will run without mask loss.")
                self.masks = None
            else:
                self.masks = possible_masks
        else:
            self.masks = None
        if len(self.images) == 0:
            raise FileNotFoundError(f"No *_sat.jpg found in {img_dir}")

        print(f"[DeepGlobe] {split}: {len(self.images)} images")

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.images)

    # ------------------------------------------------------------------
    def _load_mask(self, path):
        """Load RGB mask and convert to binary long tensor (0/1)."""
        mask = np.array(Image.open(path).convert('RGB'))
        # road pixels are white (255,255,255)
        binary = (mask[:, :, 0] > 127).astype(np.int64)
        return binary   # H x W

    # ------------------------------------------------------------------
    def __getitem__(self, idx):
        image = Image.open(self.images[idx]).convert('RGB')

        if self.masks is not None:
            mask_np = self._load_mask(self.masks[idx])
            mask = Image.fromarray(mask_np.astype(np.uint8))   # PIL for joint transforms
        else:
            mask = None

        # ---- Joint transforms ----------------------------------------
        if self.augment:
            # Random crop
            i, j, h, w = T.RandomCrop.get_params(image, (self.crop_size, self.crop_size))
            image = TF.crop(image, i, j, h, w)
            mask  = TF.crop(mask,  i, j, h, w)

            # Random horizontal flip
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask  = TF.hflip(mask)

            # Random vertical flip
            if random.random() > 0.5:
                image = TF.vflip(image)
                mask  = TF.vflip(mask)

            # Random 90° rotation
            angle = random.choice([0, 90, 180, 270])
            if angle != 0:
                image = TF.rotate(image, angle)
                mask  = TF.rotate(mask,  angle)

        else:
            # Validation / test: centre crop to crop_size
            image = TF.center_crop(image, self.crop_size)
            if mask is not None:
                mask = TF.center_crop(mask, self.crop_size)

        # ---- To tensor + normalise -----------------------------------
        image = TF.to_tensor(image)                           # (3,H,W) float [0,1]
        image = TF.normalize(image, mean=MEAN, std=STD)       # normalise

        if mask is not None:
            mask_t = torch.from_numpy(np.array(mask)).long()  # (H,W) int64
            return image, mask_t
        else:
            return image, self.images[idx]   # return filename for inference


# ---------------------------------------------------------------------------

def build_deepglobe_loaders(data_root, crop_size=512, batch_size=8,
                            num_workers=4, max_samples=-1, split_ratio=0.8, seed=42):
    """
    Load the DeepGlobe dataset from *data_root/train* and split it deterministically
    into training and validation subsets (default 80% train / 20% val).
    Train split has augmentation enabled; validation split has augmentation disabled.
    Returns (train_loader, val_loader).
    """
    full_dataset = DeepGlobeDataset(data_root, split='train',
                                    crop_size=crop_size, augment=False)
    all_images = full_dataset.images
    all_masks  = full_dataset.masks

    if max_samples > 0:
        all_images = all_images[:max_samples]
        all_masks  = all_masks[:max_samples]

    indices = list(range(len(all_images)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    total = len(indices)
    train_len = int(total * split_ratio)
    train_idx = indices[:train_len]
    val_idx   = indices[train_len:]

    train_ds = DeepGlobeDataset(data_root, split='train',
                                crop_size=crop_size, augment=True)
    train_ds.images = [all_images[i] for i in train_idx]
    train_ds.masks  = [all_masks[i] for i in train_idx]

    val_ds = DeepGlobeDataset(data_root, split='train',
                              crop_size=crop_size, augment=False)
    val_ds.images = [all_images[i] for i in val_idx]
    val_ds.masks  = [all_masks[i] for i in val_idx]

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers,
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else '../deep_globe'
    ds = DeepGlobeDataset(root, split='train', crop_size=512)
    img, msk = ds[0]
    print('image shape:', img.shape, '  mask shape:', msk.shape)
    print('mask unique values:', msk.unique())

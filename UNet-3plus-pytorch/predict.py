"""
predict.py
==========
Run inference with a trained UNet3Plus checkpoint on DeepGlobe satellite images.
Outputs side-by-side visualisations: original | road-overlay | binary mask.

Usage:
    # Predict on the validation split (uses checkpoint from training)
    python predict.py --checkpoint runs/u3p_deepglobe_road/best.pth \
                      --data_dir ../deep_globe \
                      --split valid \
                      --out_dir predictions

    # Predict on the test split
    python predict.py --checkpoint runs/u3p_deepglobe_road/best.pth \
                      --data_dir ../deep_globe \
                      --split test \
                      --out_dir predictions_test

    # Predict on a single image
    python predict.py --checkpoint runs/u3p_deepglobe_road/best.pth \
                      --image /path/to/sat.jpg \
                      --out_dir predictions
"""

import argparse
import os
import os.path as osp
import glob
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
import torchvision.transforms.functional as TF

# ------------------------------------------------------------------
# Make sure repo root is on path when running from UNet-3plus-pytorch/
# ------------------------------------------------------------------
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from model import build_unet3plus

# ImageNet stats (must match training)
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# Road overlay colour (semi-transparent red)
ROAD_COLOR = (255, 80, 80)
ROAD_ALPHA = 0.45          # blend factor for overlay


# ──────────────────────────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, device: str) -> torch.nn.Module:
    """Load UNet3Plus from a saved checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get('state_dict', ckpt)       # handle both formats

    # Infer num_classes from final conv weight shape
    final_key = [k for k in state if 'head.weight' in k]
    if final_key:
        num_classes = state[final_key[0]].shape[0]
    else:
        num_classes = 2  # default: binary road

    model = build_unet3plus(
        num_classes = num_classes,
        encoder     = 'resnet34',   # must match the training config
        skip_ch     = 64,
        aux_losses  = 2,
        use_cgm     = False,
        pretrained  = False,        # won't download backbone during inference
        dropout     = 0.3,
    )
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    print(f"Loaded checkpoint: {checkpoint_path}  (classes={num_classes})")
    return model


# ──────────────────────────────────────────────────────────────────────────────

def preprocess(image_path: str, crop_size: int | None = None):
    """
    Open a satellite image, optionally centre-crop, and return
    (tensor [1,3,H,W], original PIL image before crop).
    """
    img = Image.open(image_path).convert('RGB')
    orig = img.copy()

    if crop_size is not None:
        img = TF.center_crop(img, crop_size)

    t = TF.to_tensor(img)
    t = TF.normalize(t, mean=MEAN, std=STD)
    return t.unsqueeze(0), img   # (1,3,H,W), PIL


# ──────────────────────────────────────────────────────────────────────────────

def predict_single(model, image_path, device, crop_size=None):
    """
    Run model on one image.
    Returns:
        sat_img  : PIL Image (possibly cropped)
        road_mask: np.ndarray bool H×W  (True = road)
    """
    tensor, sat_img = preprocess(image_path, crop_size)
    tensor = tensor.to(device)

    with torch.no_grad():
        out = model(tensor)

    # out may be a dict (training mode) or tensor (eval mode)
    if isinstance(out, dict):
        logits = out['final_pred']
    else:
        logits = out

    # Upsample if output is smaller than input
    _, _, h, w = tensor.shape
    if logits.shape[-2:] != (h, w):
        logits = F.interpolate(logits, size=(h, w), mode='bilinear', align_corners=True)

    pred = logits.argmax(dim=1).squeeze(0).cpu().numpy()   # H×W  int64
    road_mask = pred.astype(bool)
    return sat_img, road_mask


# ──────────────────────────────────────────────────────────────────────────────

def build_overlay(sat_img: Image.Image, road_mask: np.ndarray) -> Image.Image:
    """Return the satellite image with roads highlighted in red."""
    sat_np = np.array(sat_img).copy()
    overlay = sat_np.copy()
    overlay[road_mask] = ROAD_COLOR
    blended = (sat_np * (1 - ROAD_ALPHA) + overlay * ROAD_ALPHA).astype(np.uint8)
    return Image.fromarray(blended)


def build_mask_img(road_mask: np.ndarray) -> Image.Image:
    """Return a black-and-white binary mask image."""
    bw = (road_mask * 255).astype(np.uint8)
    return Image.fromarray(bw)


def build_comparison(sat_img, overlay_img, mask_img, label='') -> Image.Image:
    """Side-by-side: Original | Overlay | Mask."""
    w, h = sat_img.size
    canvas = Image.new('RGB', (w * 3, h), (20, 20, 20))
    canvas.paste(sat_img,     (0,     0))
    canvas.paste(overlay_img, (w,     0))
    canvas.paste(mask_img.convert('RGB'), (w * 2, 0))

    # Simple text labels (optional – skip if PIL doesn't have a default font)
    try:
        from PIL import ImageFont
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        for x, txt in [(5, 'Original'), (w + 5, 'Road Overlay'), (w*2 + 5, 'Binary Mask')]:
            draw.text((x, 5), txt, fill=(255, 255, 0), font=font)
        if label:
            draw.text((5, h - 15), label, fill=(200, 200, 200), font=font)
    except Exception:
        pass

    return canvas


# ──────────────────────────────────────────────────────────────────────────────

def run_on_split(model, data_dir, split, out_dir, device, crop_size, max_images):
    img_paths = sorted(glob.glob(osp.join(data_dir, split, '*_sat.jpg')))
    if max_images > 0:
        img_paths = img_paths[:max_images]
    if not img_paths:
        print(f"No images found in {osp.join(data_dir, split)}")
        return

    os.makedirs(out_dir, exist_ok=True)
    print(f"Running inference on {len(img_paths)} images from '{split}' split ...")

    for img_path in img_paths:
        stem = osp.splitext(osp.basename(img_path))[0]   # e.g. 100034_sat
        sat_img, road_mask = predict_single(model, img_path, device, crop_size)
        overlay = build_overlay(sat_img, road_mask)
        mask_i  = build_mask_img(road_mask)
        comp    = build_comparison(sat_img, overlay, mask_i, label=stem)

        # Save individual outputs
        overlay.save(osp.join(out_dir, f'{stem}_overlay.png'))
        mask_i.save(osp.join(out_dir,  f'{stem}_mask.png'))
        comp.save(osp.join(out_dir,    f'{stem}_compare.png'))

    print(f"✓ Results saved to: {osp.abspath(out_dir)}")


def run_on_image(model, image_path, out_dir, device, crop_size):
    os.makedirs(out_dir, exist_ok=True)
    stem = osp.splitext(osp.basename(image_path))[0]
    sat_img, road_mask = predict_single(model, image_path, device, crop_size)
    overlay = build_overlay(sat_img, road_mask)
    mask_i  = build_mask_img(road_mask)
    comp    = build_comparison(sat_img, overlay, mask_i, label=stem)

    overlay.save(osp.join(out_dir, f'{stem}_overlay.png'))
    mask_i.save(osp.join(out_dir,  f'{stem}_mask.png'))
    comp.save(osp.join(out_dir,    f'{stem}_compare.png'))
    print(f"✓ Results saved to: {osp.abspath(out_dir)}")


# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='UNet3Plus – Road segmentation inference')
    parser.add_argument('--checkpoint', required=True,
                        help='Path to trained .pth checkpoint')
    parser.add_argument('--data_dir',   default='../deep_globe',
                        help='Root of the deep_globe dataset')
    parser.add_argument('--split',      default='valid',
                        choices=['train', 'valid', 'test'],
                        help='Dataset split to run on')
    parser.add_argument('--image',      default=None,
                        help='Single image path (overrides --split)')
    parser.add_argument('--out_dir',    default='predictions')
    parser.add_argument('--crop_size',  default=512, type=int,
                        help='Centre-crop size applied before inference (0=no crop)')
    parser.add_argument('--max_images', default=20, type=int,
                        help='Max images to process (-1 for all)')
    parser.add_argument('--device',     default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    crop = args.crop_size if args.crop_size > 0 else None
    model = load_model(args.checkpoint, args.device)

    if args.image:
        run_on_image(model, args.image, args.out_dir, args.device, crop)
    else:
        run_on_split(model, args.data_dir, args.split,
                     args.out_dir, args.device, crop, args.max_images)


if __name__ == '__main__':
    main()

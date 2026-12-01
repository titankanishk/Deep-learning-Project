"""
inference.py
============
Run trained UNet3Plus on DeepGlobe satellite images and save
side-by-side visualisations with roads highlighted in red.

Usage (from inside UNet-3plus-pytorch/):
    # On the validation split (or test split):
    python inference.py --checkpoint runs/u3p_deepglobe_road/best.pth \
                        --data_dir ../deep_globe \
                        --split valid \
                        --out_dir ../outputs/road_predictions

    # On a single image file:
    python inference.py --checkpoint runs/u3p_deepglobe_road/best.pth \
                        --image /path/to/123456_sat.jpg \
                        --out_dir ../outputs/road_predictions

Options:
    --checkpoint   Path to saved .pth checkpoint  (required)
    --data_dir     Root of deep_globe folder       (for --split mode)
    --split        'valid' | 'train' | 'test'      (default: valid)
    --image        Path to a single satellite .jpg  (overrides --split)
    --out_dir      Where to save output PNGs        (default: ./predictions)
    --crop_size    Tile size fed to the model       (default: 512)
    --stride       Sliding-window stride            (default: 384)
    --device       cuda | cpu                       (default: auto)
    --alpha        Road overlay opacity 0-1         (default: 0.45)
    --max_images   Cap number of images to process  (default: all)
    --encoder      Backbone used at training time   (default: resnet34)
"""

import argparse
import glob
import os
import os.path as osp
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF

sys.path.insert(0, osp.dirname(__file__))
from model import build_unet3plus


# ── ImageNet stats (must match training) ─────────────────────────────────────
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

ROAD_COLOR  = np.array([255, 50,  50],  dtype=np.uint8)   # red highlight
BG_COLOR    = np.array([0,   0,   0],   dtype=np.uint8)   # transparent (blended)


# ── helpers ───────────────────────────────────────────────────────────────────

def preprocess(pil_img):
    """PIL RGB → normalised FloatTensor (1, 3, H, W)."""
    t = TF.to_tensor(pil_img)           # (3, H, W) float32 [0,1]
    t = (t - MEAN) / STD
    return t.unsqueeze(0)               # (1, 3, H, W)


def sliding_window_predict(model, img_tensor, crop_size=512, stride=384, device='cuda'):
    """
    Run model on overlapping tiles and stitch logits by averaging.
    Returns a (H, W) numpy uint8 binary mask (1=road, 0=background).
    """
    _, _, H, W = img_tensor.shape
    logit_sum  = torch.zeros(1, 2, H, W)   # accumulate softmax logits on CPU
    count_map  = torch.zeros(1, 1, H, W)

    ys = list(range(0, H - crop_size + 1, stride))
    xs = list(range(0, W - crop_size + 1, stride))
    # make sure we cover the bottom/right edge
    if H > crop_size and ys[-1] + crop_size < H:
        ys.append(H - crop_size)
    if W > crop_size and xs[-1] + crop_size < W:
        xs.append(W - crop_size)

    model.eval()
    with torch.no_grad():
        for y in ys:
            for x in xs:
                tile = img_tensor[:, :, y:y+crop_size, x:x+crop_size].to(device)
                out  = model(tile)
                if isinstance(out, dict):
                    out = out['final_pred']
                out  = F.softmax(out.float(), dim=1).cpu()
                logit_sum[:, :, y:y+crop_size, x:x+crop_size] += out
                count_map[:, :, y:y+crop_size, x:x+crop_size] += 1

    # average and argmax
    avg   = logit_sum / count_map.clamp(min=1)
    pred  = avg.argmax(dim=1).squeeze(0).numpy().astype(np.uint8)   # (H, W)
    return pred


def overlay_roads(sat_pil, mask_np, alpha=0.45):
    """
    Blend a red road overlay on top of the satellite image.
    Returns a PIL RGB image with roads highlighted.
    """
    sat   = np.array(sat_pil.convert('RGB'), dtype=np.uint8)
    road  = mask_np.astype(bool)

    overlay          = sat.copy()
    overlay[road]    = (alpha * ROAD_COLOR + (1 - alpha) * sat[road]).astype(np.uint8)

    return Image.fromarray(overlay)


def make_comparison(sat_pil, pred_mask, gt_mask=None, alpha=0.45):
    """
    Build a side-by-side comparison image:
        [satellite | prediction] or [satellite | prediction | ground truth]
    """
    sat_rgb  = sat_pil.convert('RGB')
    pred_vis = overlay_roads(sat_rgb, pred_mask, alpha)

    panels = [sat_rgb, pred_vis]
    if gt_mask is not None:
        gt_vis = overlay_roads(sat_rgb, gt_mask, alpha)
        panels.append(gt_vis)

    W, H  = sat_rgb.size
    total_w = W * len(panels)
    canvas  = Image.new('RGB', (total_w, H))
    for i, panel in enumerate(panels):
        canvas.paste(panel, (i * W, 0))
    return canvas


def load_model(checkpoint_path, encoder='resnet34', num_classes=2, device='cuda'):
    model = build_unet3plus(
        num_classes = num_classes,
        encoder     = encoder,
        skip_ch     = 64,
        aux_losses  = 2,
        use_cgm     = False,
        pretrained  = False,   # weights come from checkpoint
        dropout     = 0.3,
    )
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get('state_dict', ckpt)
    model.load_state_dict(state)
    model.to(device).eval()
    print(f'Loaded checkpoint: {checkpoint_path}')
    return model


# ── main ──────────────────────────────────────────────────────────────────────

def process_image(model, img_path, mask_path=None,
                  crop_size=512, stride=384, device='cuda', alpha=0.45):
    """
    Run inference on one image, return the comparison PIL image and binary mask.
    """
    sat_pil    = Image.open(img_path).convert('RGB')
    img_tensor = preprocess(sat_pil)

    # For images smaller than crop_size, just pad/resize
    W, H = sat_pil.size
    if W < crop_size or H < crop_size:
        sat_pil_r  = sat_pil.resize((max(W, crop_size), max(H, crop_size)),
                                     Image.BILINEAR)
        img_tensor = preprocess(sat_pil_r)
        pred_mask  = sliding_window_predict(model, img_tensor, crop_size, stride, device)
        # resize back to original
        pred_pil   = Image.fromarray(pred_mask * 255)
        pred_pil   = pred_pil.resize((W, H), Image.NEAREST)
        pred_mask  = (np.array(pred_pil) > 128).astype(np.uint8)
    else:
        pred_mask  = sliding_window_predict(model, img_tensor, crop_size, stride, device)

    gt_mask = None
    if mask_path and osp.exists(mask_path):
        gt_rgb  = np.array(Image.open(mask_path).convert('RGB'))
        gt_mask = (gt_rgb[:, :, 0] > 127).astype(np.uint8)

    comp = make_comparison(sat_pil, pred_mask, gt_mask, alpha)
    return comp, pred_mask


def main(args):
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')

    model = load_model(args.checkpoint, encoder=args.encoder, device=device)

    os.makedirs(args.out_dir, exist_ok=True)

    # Collect image paths
    if args.image:
        img_paths  = [args.image]
        mask_paths = [None]
    else:
        split_dir  = osp.join(args.data_dir, args.split)
        img_paths  = sorted(glob.glob(osp.join(split_dir, '*_sat.jpg')))
        mask_paths = [p.replace('_sat.jpg', '_mask.png') for p in img_paths]
        if args.max_images > 0:
            img_paths  = img_paths[:args.max_images]
            mask_paths = mask_paths[:args.max_images]

    print(f'Processing {len(img_paths)} image(s)…')

    for idx, (img_path, mask_path) in enumerate(zip(img_paths, mask_paths)):
        stem = osp.splitext(osp.basename(img_path))[0]   # e.g. "100034_sat"
        out_path = osp.join(args.out_dir, f'{stem}_result.png')

        try:
            comp, pred = process_image(
                model, img_path, mask_path,
                crop_size=args.crop_size, stride=args.stride,
                device=device, alpha=args.alpha)
            comp.save(out_path)

            road_pct = pred.mean() * 100
            print(f'  [{idx+1:4d}/{len(img_paths)}]  {stem}  '
                  f'road={road_pct:.1f}%  → {out_path}')
        except Exception as e:
            print(f'  [ERROR] {stem}: {e}')

    print(f'\nDone. Results in: {args.out_dir}')
    print('Each output image is:  [satellite | prediction (roads=red)]')
    print('If ground-truth masks were found, a third panel is added.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Road segmentation inference on DeepGlobe')
    p.add_argument('--checkpoint', required=True,
                   help='Path to trained .pth checkpoint')
    p.add_argument('--data_dir',   default='../deep_globe',
                   help='Root directory of deep_globe dataset')
    p.add_argument('--split',      default='valid',
                   choices=['train', 'valid', 'test'],
                   help='Dataset split to run on')
    p.add_argument('--image',      default=None,
                   help='Path to a single satellite image (overrides --split)')
    p.add_argument('--out_dir',    default='../outputs/road_predictions',
                   help='Output directory for result images')
    p.add_argument('--crop_size',  type=int, default=512,
                   help='Sliding-window tile size (must match training crop_size)')
    p.add_argument('--stride',     type=int, default=384,
                   help='Sliding-window stride (smaller = slower but smoother edges)')
    p.add_argument('--device',     default='auto',
                   choices=['auto', 'cuda', 'cpu'])
    p.add_argument('--alpha',      type=float, default=0.45,
                   help='Road highlight opacity (0=invisible, 1=solid red)')
    p.add_argument('--max_images', type=int, default=-1,
                   help='Max images to process (-1 = all)')
    p.add_argument('--encoder',    default='resnet34',
                   choices=['resnet18', 'resnet34', 'resnet50', 'default'],
                   help='Backbone used when training (must match checkpoint)')
    args = p.parse_args()
    main(args)

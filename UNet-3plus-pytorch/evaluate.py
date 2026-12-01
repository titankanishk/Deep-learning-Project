"""
evaluate.py
===========
Evaluation script for UNet3Plus on the DeepGlobe Road Extraction dataset.

Evaluates a trained checkpoint (e.g., runs/u3p_deepglobe_road/last.pth)
on the held-out validation set (20% split) or full training set, and computes:
  - Road IoU / Background IoU
  - Mean IoU (mIoU)
  - Overall Pixel Accuracy
  - Road Precision, Recall, and F1-Score (Dice)
  - Optional visual prediction outputs

Usage:
    python evaluate.py
    python evaluate.py --checkpoint runs/u3p_deepglobe_road/last.pth --batch_size 4
    python evaluate.py --save_samples 10 --out_dir eval_results
"""

import argparse
import os
import os.path as osp
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from model import build_unet3plus
from datasets.deepglobe import build_deepglobe_loaders
from utils.metrics import StreamSegMetrics


def load_model(checkpoint_path: str, device: str) -> torch.nn.Module:
    """Load UNet3Plus from a saved checkpoint."""
    if not osp.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    print(f"Loading checkpoint from: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get('state_dict', ckpt)

    # Check number of classes from head weights
    final_key = [k for k in state if 'head.weight' in k]
    num_classes = state[final_key[0]].shape[0] if final_key else 2

    model = build_unet3plus(
        num_classes=num_classes,
        encoder='resnet34',
        skip_ch=64,
        aux_losses=2,
        use_cgm=False,
        pretrained=False,
        dropout=0.3,
    )
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    epoch_info = ckpt.get('epoch', 'N/A')
    print(f"✓ Model successfully loaded (trained up to epoch {epoch_info}) on device: {device}")
    return model


def save_visual_sample(img_tensor, gt_mask, pred_mask, save_path):
    """
    Saves a 3-panel comparison:
    Original Satellite Image | Ground Truth Mask | Predicted Road Mask
    """
    # Unnormalize image tensor: (3, H, W) -> (H, W, 3)
    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 1, 3)
    img_np = img_tensor.cpu().permute(1, 2, 0).numpy()
    img_np = np.clip((img_np * std + mean) * 255.0, 0, 255).astype(np.uint8)

    h, w, _ = img_np.shape
    gt_np = (gt_mask.cpu().numpy() * 255).astype(np.uint8)
    pred_np = (pred_mask * 255).astype(np.uint8)

    # Create side-by-side canvas: [Image | Ground Truth | Prediction]
    canvas = np.zeros((h, w * 3, 3), dtype=np.uint8)
    canvas[:, :w, :] = img_np
    canvas[:, w:2*w, :] = np.stack([gt_np]*3, axis=-1)
    canvas[:, 2*w:, :] = np.stack([pred_np]*3, axis=-1)

    # Also highlight predicted roads on the image in Red
    overlay = img_np.copy()
    overlay[pred_mask == 1] = [255, 50, 50]
    canvas_blended = (0.5 * img_np + 0.5 * overlay).astype(np.uint8)
    canvas[:, 2*w:, :] = canvas_blended

    Image.fromarray(canvas).save(save_path)


def evaluate(args):
    device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    print(f"Using evaluation device: {device}")

    # 1. Load model
    model = load_model(args.checkpoint, str(device))

    # 2. Build data loaders (80-20 deterministic split)
    print("Preparing validation dataset...")
    train_loader, val_loader = build_deepglobe_loaders(
        data_root=args.data_dir,
        crop_size=args.crop_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_samples=args.max_samples,
        split_ratio=0.8,
        seed=args.seed,
    )

    eval_loader = val_loader if args.split == 'valid' else train_loader
    print(f"Evaluating split '{args.split}' with {len(eval_loader.dataset)} samples...")

    # 3. Setup metrics
    metrics = StreamSegMetrics(n_classes=2)
    metrics.reset()

    # Tracking precision/recall counters for class 1 (road)
    tp = 0
    fp = 0
    fn = 0
    tn = 0

    if args.save_samples > 0:
        os.makedirs(args.out_dir, exist_ok=True)
        print(f"Sample predictions will be saved to: {args.out_dir}")

    saved_count = 0

    # 4. Evaluation loop
    with torch.no_grad():
        pbar = tqdm(eval_loader, desc=f"Evaluating {args.split}")
        for batch_idx, batch in enumerate(pbar):
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                imgs, masks = batch[0], batch[1]
                have_masks = isinstance(masks, torch.Tensor)
            else:
                imgs, masks = batch, None
                have_masks = False

            imgs = imgs.to(device)
            if have_masks:
                masks = masks.to(device, dtype=torch.long)

            out = model(imgs)
            logits = out['final_pred'] if isinstance(out, dict) else out

            # Resize if output doesn't match input
            if logits.shape[-2:] != imgs.shape[-2:]:
                logits = F.interpolate(logits, size=imgs.shape[-2:], mode='bilinear', align_corners=True)

            preds = logits.detach().max(dim=1)[1]  # (B, H, W)

            if have_masks:
                preds_np = preds.cpu().numpy()
                masks_np = masks.cpu().numpy()
                metrics.update(masks_np, preds_np)

                # Road binary metrics (1 = Road)
                road_pred = (preds_np == 1)
                road_true = (masks_np == 1)

                tp += int(np.logical_and(road_pred, road_true).sum())
                fp += int(np.logical_and(road_pred, ~road_true).sum())
                fn += int(np.logical_and(~road_pred, road_true).sum())
                tn += int(np.logical_and(~road_pred, ~road_true).sum())

                # Save sample visual comparisons
                if args.save_samples > 0 and saved_count < args.save_samples:
                    for i in range(imgs.size(0)):
                        if saved_count >= args.save_samples:
                            break
                        out_path = osp.join(args.out_dir, f"val_sample_{saved_count+1:03d}.png")
                        save_visual_sample(imgs[i], masks[i], preds_np[i], out_path)
                        saved_count += 1

    # 5. Compute and print final results
    results = metrics.get_results()
    class_iou = results.get("Class IoU", {})
    bg_iou = class_iou.get(0, 0.0)
    road_iou = class_iou.get(1, 0.0)
    miou = results.get("Mean IoU", 0.0)
    overall_acc = results.get("Overall Acc", 0.0)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_dice = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    print("\n" + "=" * 55)
    print("         DEEPGLOBE ROAD EXTRACTION EVALUATION REPORT")
    print("=" * 55)
    print(f" Checkpoint           : {args.checkpoint}")
    print(f" Split Evaluated      : {args.split} ({len(eval_loader.dataset)} images)")
    print("-" * 55)
    print(f" Mean IoU (mIoU)      : {miou * 100:.2f}%")
    print(f" Road IoU (Class 1)   : {road_iou * 100:.2f}%")
    print(f" Background IoU (0)   : {bg_iou * 100:.2f}%")
    print(f" Overall Pixel Acc    : {overall_acc * 100:.2f}%")
    print("-" * 55)
    print(f" Road Precision       : {precision * 100:.2f}%")
    print(f" Road Recall          : {recall * 100:.2f}%")
    print(f" Road F1-Score (Dice) : {f1_dice * 100:.2f}%")
    print("=" * 55)

    if args.save_samples > 0:
        print(f"✓ {saved_count} visual prediction comparison images saved to: {osp.abspath(args.out_dir)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate trained UNet3Plus model on DeepGlobe')
    parser.add_argument('--checkpoint', default='runs/u3p_deepglobe_road/last.pth', type=str,
                        help='Path to checkpoint file')
    parser.add_argument('--data_dir', default='../deep_globe', type=str,
                        help='Path to deep_globe dataset folder')
    parser.add_argument('--split', default='valid', choices=['valid', 'train'],
                        help='Dataset split to evaluate')
    parser.add_argument('--batch_size', default=4, type=int,
                        help='Batch size for evaluation')
    parser.add_argument('--crop_size', default=512, type=int,
                        help='Crop size for evaluation (matches training crop)')
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--max_samples', default=-1, type=int,
                        help='Evaluate on a subset of images (-1 for all)')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--device', default='cuda', type=str, choices=['cuda', 'cpu'])
    parser.add_argument('--save_samples', default=10, type=int,
                        help='Number of prediction visualization images to save (0 to disable)')
    parser.add_argument('--out_dir', default='eval_results', type=str,
                        help='Directory to save visualization images')

    args = parser.parse_args()
    evaluate(args)

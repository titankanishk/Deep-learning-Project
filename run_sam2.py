"""
SAM 2 Runner for DeepGlobe Road Extraction Dataset
=================================================
Supports:
  1. Point-prompted road segmentation (simulating interactive annotation with road/background points)
  2. Automatic segmentation (segment-everything / zero-shot candidate extraction)
  3. Quantitative evaluation (IoU / Jaccard, Dice / F1, Precision, Recall) against ground truth masks
  4. Rich side-by-side diagnostic visualizations saved to disk

Usage:
  # Quick test on 5 images with tiny SAM 2 model on CPU:
  python run_sam2.py --num_samples 5 --model sam2_t.pt --device cpu

  # Run on a specific image ID:
  python run_sam2.py --image_id 100034 --model sam2_t.pt

  # Run automatic segmentation mode:
  python run_sam2.py --mode auto --num_samples 3
"""

import os
import sys
import argparse
import random
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")  # Headless backend for saving plots
import matplotlib.pyplot as plt
import cv2


def parse_args():
    parser = argparse.ArgumentParser(description="Run SAM 2 on DeepGlobe Road Extraction Dataset")
    parser.add_argument("--model", type=str, default="sam2_t.pt",
                        choices=["sam2_t.pt", "sam2_s.pt", "sam2_b.pt", "sam2_l.pt"],
                        help="SAM 2 model checkpoint (default: sam2_t.pt for fast CPU execution)")
    parser.add_argument("--mode", type=str, default="prompt", choices=["prompt", "auto"],
                        help="'prompt': sample road points from ground truth; 'auto': segment everything")
    parser.add_argument("--num_samples", type=int, default=5,
                        help="Number of images to process (default: 5)")
    parser.add_argument("--num_pos_points", type=int, default=8,
                        help="Number of positive prompt points along the road (default: 8)")
    parser.add_argument("--num_neg_points", type=int, default=3,
                        help="Number of negative prompt points on background (default: 3)")
    parser.add_argument("--image_id", type=str, default=None,
                        help="Specific image ID to evaluate (e.g. '100034')")
    parser.add_argument("--split", type=str, default="train",
                        help="Dataset split to evaluate on (default: 'train', which has masks)")
    parser.add_argument("--device", type=str, default=None,
                        help="'cpu', 'cuda', or leave empty for auto-detection")
    parser.add_argument("--output_dir", type=str, default="outputs",
                        help="Directory to save visual overlays and metrics CSV")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    return parser.parse_args()


def get_device(requested_device):
    import torch
    if requested_device:
        return requested_device
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_dataset_metadata(split="train"):
    metadata_file = "metadata.csv"
    if not os.path.exists(metadata_file):
        raise FileNotFoundError(f"'{metadata_file}' not found in current directory.")

    df = pd.read_csv(metadata_file)
    split_df = df[df["split"] == split].copy()
    # Filter rows that have valid sat_image_path and mask_path
    split_df = split_df[split_df["sat_image_path"].apply(os.path.exists)]
    if "mask_path" in split_df.columns:
        split_df = split_df[split_df["mask_path"].apply(lambda p: isinstance(p, str) and os.path.exists(p))]
    return split_df


def sample_prompt_points(gt_mask_binary, num_pos=8, num_neg=3):
    """
    Sample positive points from the road network and negative points from the background.
    Returns:
        points: list of [x, y] coordinates
        labels: list of int (1 for positive, 0 for negative)
    """
    road_coords = np.argwhere(gt_mask_binary == 1)      # (y, x)
    bg_coords = np.argwhere(gt_mask_binary == 0)        # (y, x)

    points = []
    labels = []

    # Sample positive points along roads
    if len(road_coords) > 0 and num_pos > 0:
        # Step sampling across road coordinates for better spatial distribution
        step = max(1, len(road_coords) // num_pos)
        sampled_road = road_coords[::step][:num_pos]
        for y, x in sampled_road:
            points.append([int(x), int(y)])
            labels.append(1)

    # Sample negative points from background
    if len(bg_coords) > 0 and num_neg > 0:
        indices = np.random.choice(len(bg_coords), size=min(num_neg, len(bg_coords)), replace=False)
        sampled_bg = bg_coords[indices]
        for y, x in sampled_bg:
            points.append([int(x), int(y)])
            labels.append(0)

    return points, labels


def compute_metrics(pred_mask, gt_mask):
    """Compute standard semantic segmentation metrics: IoU, Dice, Precision, Recall."""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)

    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()

    iou = float(intersection) / float(union) if union > 0 else 1.0 if not pred.any() and not gt.any() else 0.0
    dice = (2.0 * float(intersection)) / float(pred.sum() + gt.sum()) if (pred.sum() + gt.sum()) > 0 else 1.0
    precision = float(intersection) / float(pred.sum()) if pred.sum() > 0 else 0.0
    recall = float(intersection) / float(gt.sum()) if gt.sum() > 0 else 0.0

    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall
    }


def create_diagnostic_plot(image_rgb, gt_mask, pred_mask, points, labels, metrics, image_id, save_path):
    """
    Create a 4-panel diagnostic figure:
      Panel 1: Satellite Image with prompt points
      Panel 2: Ground Truth Road Mask
      Panel 3: SAM 2 Predicted Road Mask
      Panel 4: Confusion Overlay (Green=TP, Blue=FP, Red=FN)
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # Panel 1: Original Image + Prompts
    axes[0].imshow(image_rgb)
    axes[0].set_title(f"Image {image_id} + Prompts", fontsize=12, fontweight="bold")
    if points and labels:
        pos_pts = [p for p, l in zip(points, labels) if l == 1]
        neg_pts = [p for p, l in zip(points, labels) if l == 0]
        if pos_pts:
            pos_x, pos_y = zip(*pos_pts)
            axes[0].scatter(pos_x, pos_y, c="lime", edgecolors="black", s=60, marker="o", label="Road Point (+)")
        if neg_pts:
            neg_x, neg_y = zip(*neg_pts)
            axes[0].scatter(neg_x, neg_y, c="red", edgecolors="white", s=70, marker="X", label="Background (-)")
        axes[0].legend(loc="upper right", fontsize=8)
    axes[0].axis("off")

    # Panel 2: Ground Truth Mask
    axes[1].imshow(gt_mask, cmap="gray")
    axes[1].set_title("Ground Truth Mask", fontsize=12, fontweight="bold")
    axes[1].axis("off")

    # Panel 3: SAM 2 Prediction
    axes[2].imshow(pred_mask, cmap="magma")
    axes[2].set_title(f"SAM 2 Prediction\nIoU: {metrics['iou']:.3f} | Dice: {metrics['dice']:.3f}",
                      fontsize=12, fontweight="bold")
    axes[2].axis("off")

    # Panel 4: Error Overlay
    # Green = True Positive, Red = False Negative (Missed Road), Blue = False Positive (False Road)
    H, W = gt_mask.shape
    overlay = np.zeros((H, W, 3), dtype=np.uint8)
    tp = np.logical_and(pred_mask, gt_mask)
    fp = np.logical_and(pred_mask, ~gt_mask)
    fn = np.logical_and(~pred_mask, gt_mask)

    overlay[tp] = [0, 255, 0]    # Green: Correct Road
    overlay[fp] = [0, 150, 255]  # Blue/Cyan: False Alarm
    overlay[fn] = [255, 50, 50]  # Red: Missed Road

    axes[3].imshow(overlay)
    axes[3].set_title("Overlap Diagnostic\nGreen=TP, Blue=FP, Red=FN", fontsize=12, fontweight="bold")
    axes[3].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    args = parse_args()
    np.random.seed(args.seed)
    random.seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    device = get_device(args.device)

    print("=" * 65)
    print("         SAM 2 - DeepGlobe Road Extraction Pipeline")
    print("=" * 65)
    print(f"Model Checkpoint : {args.model}")
    print(f"Device           : {device.upper()}")
    print(f"Mode             : {args.mode}")
    print(f"Output Directory : {os.path.abspath(args.output_dir)}")
    print("-" * 65)

    # 1. Load SAM 2 model via Ultralytics
    try:
        from ultralytics import SAM
    except ImportError:
        print("\n[ERROR] 'ultralytics' is not installed in the active environment.")
        print("Please install requirements using:")
        print("    pip install -r requirements.txt")
        sys.exit(1)

    print(f"Loading SAM 2 model '{args.model}'...")
    try:
        model = SAM(args.model)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"[ERROR] Failed to load SAM 2 model: {e}")
        sys.exit(1)

    # 2. Load dataset
    print(f"Loading dataset metadata for split='{args.split}'...")
    df = load_dataset_metadata(split=args.split)
    print(f"Found {len(df)} samples with ground-truth masks.")

    if args.image_id is not None:
        matched = df[df["image_id"].astype(str) == str(args.image_id)]
        if matched.empty:
            print(f"[ERROR] image_id '{args.image_id}' not found in '{args.split}' split.")
            sys.exit(1)
        samples = matched
    else:
        samples = df.sample(n=min(args.num_samples, len(df)), random_state=args.seed)

    print(f"Evaluating on {len(samples)} image sample(s)...\n")

    results_table = []

    for idx, (_, row) in enumerate(samples.iterrows(), 1):
        image_id = str(row["image_id"])
        sat_path = row["sat_image_path"]
        mask_path = row["mask_path"]

        print(f"[{idx}/{len(samples)}] Processing Image ID: {image_id} ({sat_path})")

        # Load image & ground truth mask
        sat_img = Image.open(sat_path).convert("RGB")
        sat_arr = np.array(sat_img)
        H, W = sat_arr.shape[:2]

        gt_img = Image.open(mask_path).convert("RGB")
        gt_arr = np.array(gt_img)
        # DeepGlobe masks have road=(255,255,255) and background=(0,0,0)
        gt_binary = (gt_arr[:, :, 0] > 128).astype(np.uint8)

        # 3. Perform Inference based on mode
        points = None
        labels = None

        if args.mode == "prompt":
            points, labels = sample_prompt_points(
                gt_binary,
                num_pos=args.num_pos_points,
                num_neg=args.num_neg_points
            )

            if len(points) == 0:
                print(f"  Warning: No points could be sampled for image {image_id}. Falling back to center.")
                points = [[W // 2, H // 2]]
                labels = [1]

            # In ultralytics SAM: pass points as list of [x, y] coordinates and labels as list of ints
            preds = model(sat_path, points=points, labels=labels, device=device, verbose=False)

        else:  # Automatic mask generation
            preds = model(sat_path, device=device, verbose=False)

        # 4. Extract Predicted Mask
        pred_mask = np.zeros((H, W), dtype=bool)

        if preds and len(preds) > 0 and preds[0].masks is not None:
            mask_data = preds[0].masks.data.cpu().numpy()  # Shape: (N, H_out, W_out)
            if mask_data.ndim == 3 and len(mask_data) > 0:
                # Merge masks (union across predicted segments)
                merged = np.any(mask_data > 0.5, axis=0)
                if merged.shape != (H, W):
                    merged = cv2.resize(merged.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
                pred_mask = merged

        # 5. Compute Quantitative Metrics
        metrics = compute_metrics(pred_mask, gt_binary)
        metrics["image_id"] = image_id
        metrics["sat_image_path"] = sat_path
        results_table.append(metrics)

        print(f"  -> IoU: {metrics['iou']:.4f} | Dice: {metrics['dice']:.4f} | Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f}")

        # 6. Save Diagnostic Visualization
        save_plot_path = os.path.join(args.output_dir, f"sample_{image_id}_sam2_result.png")
        create_diagnostic_plot(
            sat_arr, gt_binary, pred_mask, points, labels, metrics, image_id, save_plot_path
        )
        print(f"  -> Diagnostic plot saved: {save_plot_path}")

    # 7. Summary & Export
    results_df = pd.DataFrame(results_table)
    summary_csv = os.path.join(args.output_dir, "sam2_evaluation_summary.csv")
    results_df.to_csv(summary_csv, index=False)

    print("\n" + "=" * 65)
    print("                    EVALUATION SUMMARY")
    print("=" * 65)
    print(results_df[["image_id", "iou", "dice", "precision", "recall"]].to_string(index=False))
    print("-" * 65)
    print(f"Mean IoU       : {results_df['iou'].mean():.4f}")
    print(f"Mean Dice (F1) : {results_df['dice'].mean():.4f}")
    print(f"Mean Precision : {results_df['precision'].mean():.4f}")
    print(f"Mean Recall    : {results_df['recall'].mean():.4f}")
    print(f"Results CSV    : {os.path.abspath(summary_csv)}")
    print("=" * 65)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
SAM 1 & SAM 2 Road Segmentation Inference & Visualization Script
Generates binary road masks, high-visibility visual overlays, and detailed evaluation metrics.
"""

import os
import argparse
from PIL import Image
import numpy as np
import torch
import matplotlib.pyplot as plt

def load_model(weights_path, model_type="sam1", device="cuda"):
    print(f"Loading {model_type.upper()} Road Model with weights from {weights_path}...")
    ckpt = torch.load(weights_path, map_location=device)

    opt_thresh = 0.50
    if isinstance(ckpt, dict) and "decoder_state_dict" in ckpt:
        state_dict = ckpt["decoder_state_dict"]
        opt_thresh = ckpt.get("best_thresh", 0.50)
        print(f"Loaded checkpoint metadata -> Optimal Threshold: {opt_thresh:.2f}, Best Val IoU: {ckpt.get('best_iou', 0.0):.4f}")
    else:
        state_dict = ckpt

    if model_type.lower() == "sam1":
        from models.sam1_road import SAM1RoadModel
        model = SAM1RoadModel(freeze_backbone=True, device=device)
        model.decoder.load_state_dict(state_dict)
    else:
        from models.sam2_road import SAM2RoadModel
        model = SAM2RoadModel(freeze_backbone=True, device=device)
        model.decoder.load_state_dict(state_dict)

    model.to(device)
    model.eval()
    return model, opt_thresh

def predict_single(model, image_path, device="cuda", img_size=1024, threshold=0.5):
    raw_img = Image.open(image_path).convert("RGB")
    orig_w, orig_h = raw_img.size

    # Resize to model input size (1024 for SAM 1)
    img_resized = raw_img.resize((img_size, img_size), Image.BILINEAR)

    # ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_np = (np.array(img_resized, dtype=np.float32) / 255.0 - mean) / std
    tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).unsqueeze(0).float().to(device)

    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(tensor)
        probs = torch.sigmoid(logits)[0, 0].float().cpu().numpy()

    # Resize probability map back to original image size
    prob_img = Image.fromarray((probs * 255).astype(np.uint8)).resize((orig_w, orig_h), Image.BILINEAR)
    prob_orig = np.array(prob_img, dtype=np.float32) / 255.0
    pred_mask = (prob_orig > threshold).astype(np.uint8) * 255

    return raw_img, pred_mask, prob_orig

def create_overlay(image_pil, mask_np, color=(0, 255, 60), alpha=0.55):
    """
    Overlays binary mask in high-visibility fluorescent color onto satellite image.
    """
    img_arr = np.array(image_pil).astype(np.float32)
    mask_bool = mask_np > 128

    overlay = img_arr.copy()
    for c in range(3):
        overlay[mask_bool, c] = img_arr[mask_bool, c] * (1 - alpha) + color[c] * alpha

    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))

def compute_sample_metrics(pred_mask_np, gt_mask_np):
    pred = (pred_mask_np > 128).astype(np.uint8)
    target = (gt_mask_np > 128).astype(np.uint8)

    intersection = np.logical_and(pred, target).sum()
    total_pred = pred.sum()
    total_target = target.sum()
    union = total_pred + total_target - intersection

    iou = (intersection + 1e-6) / (union + 1e-6)
    dice = (2.0 * intersection + 1e-6) / (total_pred + total_target + 1e-6)
    prec = (intersection + 1e-6) / (total_pred + 1e-6)
    rec = (intersection + 1e-6) / (total_target + 1e-6)

    return {"iou": iou, "dice": dice, "precision": prec, "recall": rec}

def main():
    parser = argparse.ArgumentParser(description="SAM Road Segmentation Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to input satellite image")
    parser.add_argument("--mask", type=str, default=None, help="Optional ground truth mask for comparison")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained model checkpoint (.pt)")
    parser.add_argument("--model-type", type=str, choices=["sam1", "sam2"], default="sam1",
                        help="Model architecture (sam1 or sam2)")
    parser.add_argument("--out-dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Probability threshold (default: auto-detected from checkpoint or 0.35)")
    parser.add_argument("--img-size", type=int, default=1024, help="Model input size (1024 for SAM 1)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, auto_thresh = load_model(args.weights, model_type=args.model_type, device=device)
    threshold = args.threshold if args.threshold is not None else auto_thresh
    print(f"Using Decision Threshold: {threshold:.2f}")

    raw_img, pred_mask, probs = predict_single(
        model, args.image, device=device, img_size=args.img_size, threshold=threshold
    )

    base_name = os.path.splitext(os.path.basename(args.image))[0]
    mask_out = os.path.join(args.out_dir, f"{base_name}_pred_mask.png")
    Image.fromarray(pred_mask).save(mask_out)

    overlay_img = create_overlay(raw_img, pred_mask, color=(0, 255, 60), alpha=0.55)
    overlay_out = os.path.join(args.out_dir, f"{base_name}_overlay.png")
    overlay_img.save(overlay_out)

    metrics_str = ""
    if args.mask and os.path.exists(args.mask):
        gt_img = Image.open(args.mask).convert("L").resize(raw_img.size, Image.NEAREST)
        gt_np = np.array(gt_img)
        m = compute_sample_metrics(pred_mask, gt_np)
        metrics_str = f"Sample IoU: {m['iou']:.3f} | Dice: {m['dice']:.3f} | Prec: {m['precision']:.3f} | Rec: {m['recall']:.3f}"
        print(f"\nEvaluation on this tile:")
        print(f"  --> IoU:       {m['iou']:.4f}")
        print(f"  --> Dice (F1): {m['dice']:.4f}")
        print(f"  --> Precision: {m['precision']:.4f}")
        print(f"  --> Recall:    {m['recall']:.4f}")

        # 4-Panel Detailed Diagnostic Comparison
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(raw_img)
        axes[0].set_title("Input Satellite Image", fontsize=12, fontweight="bold")
        axes[0].axis("off")

        axes[1].imshow(gt_np, cmap="gray")
        axes[1].set_title("Ground Truth Roads", fontsize=12, fontweight="bold")
        axes[1].axis("off")

        im_prob = axes[2].imshow(probs, cmap="inferno", vmin=0, vmax=1)
        axes[2].set_title("SAM 1 Confidence Heatmap", fontsize=12, fontweight="bold")
        axes[2].axis("off")
        plt.colorbar(im_prob, ax=axes[2], fraction=0.046, pad=0.04)

        axes[3].imshow(overlay_img)
        axes[3].set_title(f"Overlay (Thresh={threshold:.2f})\n{metrics_str}", fontsize=11, fontweight="bold")
        axes[3].axis("off")

        comp_out = os.path.join(args.out_dir, f"{base_name}_comparison.png")
        plt.tight_layout()
        plt.savefig(comp_out, dpi=180)
        plt.close()
        print(f"Saved 4-panel comparison to {comp_out}")

    print(f"Saved binary mask to {mask_out}")
    print(f"Saved overlay to {overlay_out}")

if __name__ == "__main__":
    main()

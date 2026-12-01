"""
train.py
========
Two-Phase Training Script for SAM 2 + UNet+++ + SAM-Road (TopoNet):
  - Phase 1: Train Encoder Adapters + UNet+++ Decoder + Dense Heads (Segmentation + Keypoints).
  - Phase 2: Jointly fine-tune TopoNetHead + full network for graph edge connectivity.

Features:
  - Mixed precision (torch.amp.autocast bfloat16 / float16)
  - Gradient accumulation for effective batch size 8-16 on RTX 4050
  - Deep supervision loss weights [1.0, 0.5, 0.25, 0.125]
  - Saves best.pth and last.pth under ./runs/sam2_unet3plus_road/
"""

import argparse
import math
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import os.path as osp
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from dataset import build_road_dataloaders
from model import build_sam2_unet3plus_model
from metrics import StreamSegMetrics


# ──────────────────────────────────────────────────────────────────────────────
# Loss Functions
# ──────────────────────────────────────────────────────────────────────────────

class SoftDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)

        intersection = (probs_flat * targets_flat).sum()
        cardinality = probs_flat.sum() + targets_flat.sum()
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice


class MultiTaskRoadLoss(nn.Module):
    """
    Combines:
      - Road Segmentation: BCEWithLogits + Soft Dice with UNet+++ deep supervision
      - Keypoint Heatmap: MSELoss / Focal MSE
      - Topology Edge: BCEWithLogits on candidate pairs
    """
    def __init__(self, aux_weights=[1.0, 0.5, 0.25, 0.125], keypoint_weight=10.0, topo_weight=2.0):
        super().__init__()
        self.aux_weights = aux_weights
        self.keypoint_weight = keypoint_weight
        self.topo_weight = topo_weight

        self.bce = nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss()
        self.mse = nn.MSELoss()

    def forward(self, out_dict, masks, heatmaps, pair_labels_list=None, phase=1):
        # 1. Main Segmentation Loss
        seg_logits = out_dict["seg_logits"]
        loss_seg = self.bce(seg_logits, masks) + self.dice(seg_logits, masks)

        # 2. UNet+++ Deep Supervision Losses (evaluated at native aux resolution to save ~1.5 GB VRAM)
        mask_d2 = F.interpolate(masks, size=out_dict["aux_d2"].shape[-2:], mode="nearest")
        mask_d3 = F.interpolate(masks, size=out_dict["aux_d3"].shape[-2:], mode="nearest")
        mask_d4 = F.interpolate(masks, size=out_dict["aux_d4"].shape[-2:], mode="nearest")

        loss_d2 = self.bce(out_dict["aux_d2"], mask_d2) + self.dice(out_dict["aux_d2"], mask_d2)
        loss_d3 = self.bce(out_dict["aux_d3"], mask_d3) + self.dice(out_dict["aux_d3"], mask_d3)
        loss_d4 = self.bce(out_dict["aux_d4"], mask_d4) + self.dice(out_dict["aux_d4"], mask_d4)

        total_seg_loss = (
            self.aux_weights[0] * loss_seg
            + self.aux_weights[1] * loss_d2
            + self.aux_weights[2] * loss_d3
            + self.aux_weights[3] * loss_d4
        )

        # 3. Keypoint Gaussian Heatmap Loss
        kp_logits = out_dict["keypoint_logits"]
        kp_probs = torch.sigmoid(kp_logits)
        loss_kp = self.mse(kp_probs, heatmaps)

        total_loss = total_seg_loss + self.keypoint_weight * loss_kp

        # 4. Topology Edge Loss (for Phase 2)
        loss_topo = torch.tensor(0.0, device=masks.device)
        if phase == 2 and pair_labels_list is not None and "edge_logits_list" in out_dict:
            edge_logits_list = out_dict["edge_logits_list"]
            sel_indices = out_dict.get("selected_pairs_idx_list", [None] * len(edge_logits_list))
            all_preds = []
            all_targets = []
            for e_logits, targets, idxs in zip(edge_logits_list, pair_labels_list, sel_indices):
                if len(e_logits) > 0 and len(targets) > 0:
                    all_preds.append(e_logits)
                    t_dev = targets.to(e_logits.device)
                    if idxs is not None and len(idxs) == len(e_logits):
                        all_targets.append(t_dev[idxs])
                    else:
                        all_targets.append(t_dev)

            if len(all_preds) > 0:
                cat_preds = torch.cat(all_preds)
                cat_targets = torch.cat(all_targets)
                # Weighted BCE to counter negative-pair imbalance
                pos_weight = torch.tensor([3.0], device=masks.device)
                bce_topo = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
                loss_topo = bce_topo(cat_preds, cat_targets)
                total_loss = total_loss + self.topo_weight * loss_topo

        return total_loss, {
            "seg_loss": total_seg_loss.item(),
            "kp_loss": loss_kp.item(),
            "topo_loss": loss_topo.item() if isinstance(loss_topo, torch.Tensor) else 0.0,
            "total_loss": total_loss.item(),
        }


# ──────────────────────────────────────────────────────────────────────────────
# Training & Validation Loops
# ──────────────────────────────────────────────────────────────────────────────

def validate_epoch(model, val_loader, criterion, device, amp_dtype, phase=1):
    model.eval()
    metrics = StreamSegMetrics(n_classes=2)
    metrics.reset()

    val_losses = []
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validating", leave=False):
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            heatmaps = batch["keypoint_heatmap"].to(device, non_blocking=True)

            verts_dev = [v.to(device) for v in batch["vertices"]]
            pairs_dev = [p.to(device) for p in batch["candidate_pairs"]]
            labels_dev = [l.to(device) for l in batch["pair_labels"]]

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                out_dict = model(images, verts_dev if phase == 2 else None, pairs_dev if phase == 2 else None)
                loss, loss_details = criterion(out_dict, masks, heatmaps, labels_dev, phase=phase)

            val_losses.append(loss.item())

            # Segmentation metrics
            pred_mask = (torch.sigmoid(out_dict["seg_logits"]) > 0.5).long().cpu().numpy()
            gt_mask = masks.long().cpu().numpy()
            metrics.update(gt_mask, pred_mask)

    results = metrics.get_results()
    results["Val_Loss"] = np.mean(val_losses)
    return results


def configure_training_phase(model, phase):
    """Set trainability and keep every frozen BatchNorm module in eval mode."""
    if phase == 1:
        model.freeze_encoder_backbone()  # adapters remain trainable in phase 1
        for module in (model.decoder, model.seg_head, model.keypoint_head):
            module.requires_grad_(True)
        model.topo_head.requires_grad_(False)
        return

    # Phase 2 learns topology only.  The frozen dense network remains a fixed
    # feature extractor, including its adapters and BatchNorm running stats.
    for module in (model.encoder, model.decoder, model.seg_head, model.keypoint_head):
        module.requires_grad_(False)
        module.eval()
    model.topo_head.requires_grad_(True)


def lock_frozen_modules_to_eval(model, phase):
    """Call after model.train(), which recursively resets child module modes."""
    if phase == 2:
        for module in (model.encoder, model.decoder, model.seg_head, model.keypoint_head):
            module.eval()


def train_pipeline(args):
    # Guard: Require CUDA if requested
    if args.device == "cuda" and not torch.cuda.is_available():
        print("❌ Error: CUDA was requested but no CUDA-enabled GPU was detected.")
        sys.exit(1)

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    print(f"[train] Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    save_dir = osp.join(args.save_dir, f"phase_{args.phase}")
    os.makedirs(save_dir, exist_ok=True)

    # 1. Build Model
    model = build_sam2_unet3plus_model(
        checkpoint_sam2=args.checkpoint,
        freeze_backbone=True,
        model_cfg=args.model_cfg,
        topo_top_k=args.top_k,
    ).to(device)

    # If resuming or transitioning to Phase 2
    if args.resume and osp.exists(args.resume):
        print(f"[train] Resuming weights from {args.resume}...")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)

    configure_training_phase(model, args.phase)

    # 2. Build DataLoaders
    train_loader, val_loader = build_road_dataloaders(
        data_root=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        split_ratio=0.8,
        seed=42,
        cache_dir=args.cache_dir,
        step_px=args.step_px,
        max_radius=args.max_radius,
        max_samples=args.max_samples,
        crop_size=args.crop_size,
    )

    # 3. Optimizer & Scheduler
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16
    )
    criterion = MultiTaskRoadLoss(keypoint_weight=args.kp_loss_weight, topo_weight=args.topo_loss_weight)

    best_road_iou = 0.0
    start_epoch = 1

    print(f"\n[train] Starting Phase {args.phase} training for {args.epochs} epochs.")
    print(f"[train] AMP dtype: {amp_dtype}; trainable parameters: {sum(p.numel() for p in trainable_params):,}")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        lock_frozen_modules_to_eval(model, args.phase)
        pbar = tqdm(enumerate(train_loader), total=len(train_loader),
                    bar_format="{l_bar}{bar:10}{r_bar}{bar:-10b} epoch: " + f"{epoch}/{args.epochs}")

        epoch_losses = []
        optimizer.zero_grad()

        for step, batch in pbar:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            heatmaps = batch["keypoint_heatmap"].to(device, non_blocking=True)

            verts_dev = [v.to(device) for v in batch["vertices"]]
            pairs_dev = [p.to(device) for p in batch["candidate_pairs"]]
            labels_dev = [l.to(device) for l in batch["pair_labels"]]

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                out_dict = model(images, verts_dev if args.phase == 2 else None, pairs_dev if args.phase == 2 else None)
                loss, loss_details = criterion(out_dict, masks, heatmaps, labels_dev, phase=args.phase)
                loss = loss / args.accum_steps

            scaler.scale(loss).backward()
            epoch_losses.append(loss.item() * args.accum_steps)

            if (step + 1) % args.accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            pbar.set_postfix({
                "loss": f"{loss.item() * args.accum_steps:.4f}",
                "seg": f"{loss_details['seg_loss']:.3f}",
                "kp": f"{loss_details['kp_loss']:.3f}",
                "topo": f"{loss_details['topo_loss']:.3f}",
            })

        scheduler.step()

        # Run Validation
        if epoch % args.val_interval == 0 or epoch == args.epochs:
            val_results = validate_epoch(model, val_loader, criterion, device, amp_dtype, phase=args.phase)
            miou = val_results.get("Mean IoU", 0.0)
            road_iou = val_results.get("Class IoU", {}).get(1, 0.0)
            overall_acc = val_results.get("Overall Acc", 0.0)

            print(f"\n[Epoch {epoch}/{args.epochs}] Val Loss: {val_results['Val_Loss']:.4f} | "
                  f"Road IoU: {road_iou*100:.2f}% | Mean IoU: {miou*100:.2f}% | Acc: {overall_acc*100:.2f}%")

            ckpt = {
                "epoch": epoch,
                "phase": args.phase,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_road_iou": best_road_iou,
                "model_cfg": args.model_cfg,
                "top_k": args.top_k,
            }
            torch.save(ckpt, osp.join(save_dir, "last.pth"))

            if road_iou > best_road_iou:
                best_road_iou = road_iou
                torch.save(ckpt, osp.join(save_dir, "best.pth"))
                print(f"  ✓ New Best Road IoU: {road_iou*100:.2f}% -> saved to {save_dir}/best.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SAM 2 + UNet+++ + TopoNet Road Graph Model")
    parser.add_argument("--phase", default=1, type=int, choices=[1, 2],
                        help="1 = Dense Heads (Seg + Keypoints), 2 = Joint TopoNet Fine-Tuning")
    parser.add_argument("--data_dir", default="./deep_globe", type=str)
    parser.add_argument("--cache_dir", default="./deep_globe/cached_graphs", type=str)
    parser.add_argument("--model_cfg", default="tiny", choices=["tiny", "small"],
                        help="SAM 2 Hiera configuration (tiny is the laptop default).")
    parser.add_argument("--checkpoint", default=None, type=str,
                        help="SAM 2 checkpoint; defaults to sam2.1_hiera_<model_cfg>.pt")
    parser.add_argument("--resume", default=None, type=str,
                        help="Path to previous checkpoint (e.g. phase 1 best.pth for phase 2)")
    parser.add_argument("--save_dir", default="./runs/sam2_unet3plus_road", type=str)
    parser.add_argument("--epochs", default=None, type=int,
                        help="Defaults to 10 for phase 1 and 5 for phase 2.")
    parser.add_argument("--batch_size", default=1, type=int,
                        help="Physical batch size (1-2 recommended for 6GB VRAM on 1024x1024 tiles)")
    parser.add_argument("--accum_steps", default=8, type=int,
                        help="Gradient accumulation steps (effective batch size = batch_size * accum_steps)")
    parser.add_argument("--lr", default=None, type=float,
                        help="Defaults to 5e-4 for phase 1 and 3e-4 for phase 2.")
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--kp_loss_weight", default=10.0, type=float)
    parser.add_argument("--topo_loss_weight", default=2.0, type=float)
    parser.add_argument("--step_px", default=24.0, type=float)
    parser.add_argument("--max_radius", default=80.0, type=float)
    parser.add_argument("--val_interval", default=1, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--crop_size", default=512, type=int,
                        help="Random train-crop side length; validation stays at 1024.")
    parser.add_argument("--top_k", default=512, type=int,
                        help="Maximum NMS control points per image for topology inference.")
    parser.add_argument("--max_samples", default=-1, type=int,
                        help="Subset training tiles (-1 for all)")
    parser.add_argument("--device", default="cuda", type=str)

    args = parser.parse_args()

    if args.epochs is None:
        args.epochs = 10 if args.phase == 1 else 5
    if args.lr is None:
        args.lr = 5e-4 if args.phase == 1 else 3e-4
    if args.checkpoint is None:
        args.checkpoint = f"sam2.1_hiera_{args.model_cfg}.pt"

    # Auto-resolve paths if running from within 'unet_sam_combine'
    if not osp.exists(args.data_dir) and osp.exists(osp.join("..", args.data_dir)):
        args.data_dir = osp.join("..", args.data_dir)
    if not osp.exists(args.cache_dir) and osp.exists(osp.join("..", args.cache_dir)):
        args.cache_dir = osp.join("..", args.cache_dir)
    elif not osp.exists(osp.dirname(args.cache_dir)) and osp.exists(osp.join("..", osp.dirname(args.cache_dir))):
        args.cache_dir = osp.join("..", args.cache_dir)
    if args.checkpoint and not osp.exists(args.checkpoint) and osp.exists(osp.join("..", args.checkpoint)):
        args.checkpoint = osp.join("..", args.checkpoint)
    if args.resume and not osp.exists(args.resume) and osp.exists(osp.join("..", args.resume)):
        args.resume = osp.join("..", args.resume)
    train_pipeline(args)

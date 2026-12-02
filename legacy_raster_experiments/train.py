#!/usr/bin/env python3
"""
SAM 2 Autonomous Road Segmentation Training Pipeline (Option A)
Supports:
  1. DeepGlobe Road Dataset
  2. SpaceNet 3 Road Dataset
  3. Combined Multi-Dataset Training
GPU Accelerated with Mixed Precision (AMP) optimized for RTX 4050 6GB VRAM.
"""

import os
import sys
import argparse
import time
import json
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from models.sam2_road import SAM2RoadModel
from datasets.road_dataset import get_road_dataset
from utils.metrics import CompoundRoadLoss, calculate_metrics

def parse_args():
    parser = argparse.ArgumentParser(description="Train SAM 2 for Road Segmentation")
    parser.add_argument("--dataset", type=str, choices=["deepglobe", "spacenet", "both"], default="deepglobe",
                        help="Dataset to train on (one by one or combined)")
    parser.add_argument("--data-root", type=str,
                        default=os.path.join(os.path.dirname(__file__), "data"),
                        help="Path to data directory")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size (fits RTX 4050 6GB)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for decoder")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--img-size", type=int, default=512, help="Image resolution for training")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument("--amp", action="store_true", default=True, help="Use Automatic Mixed Precision")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume / fine-tune from")
    parser.add_argument("--save-dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "checkpoints"),
                        help="Directory to save checkpoints")
    parser.add_argument("--max-train-samples", type=int, default=None,
                        help="Optional cap on training samples for quick runs/sanity checks")
    return parser.parse_args()

def train_epoch(model, loader, criterion, optimizer, scaler, device, amp=True):
    model.train()
    total_loss = 0.0
    total_bce = 0.0
    total_dice = 0.0
    metrics_sum = {"iou": 0.0, "dice": 0.0, "precision": 0.0, "recall": 0.0}
    num_batches = len(loader)

    pbar = tqdm(loader, desc="Train", leave=False)
    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if amp and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(images)
                loss, bce_val, dice_val = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss, bce_val, dice_val = criterion(logits, masks)
            loss.backward()
            optimizer.step()

        batch_metrics = calculate_metrics(logits, masks)
        total_loss += loss.item()
        total_bce += bce_val
        total_dice += dice_val
        for k in metrics_sum:
            metrics_sum[k] += batch_metrics[k]

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "bce": f"{bce_val:.4f}",
            "dice": f"{dice_val:.4f}",
            "iou": f"{batch_metrics['iou']:.3f}"
        })

    avg_metrics = {k: v / num_batches for k, v in metrics_sum.items()}
    avg_metrics["loss"] = total_loss / num_batches
    avg_metrics["bce"] = total_bce / num_batches
    avg_metrics["dice_loss"] = total_dice / num_batches
    return avg_metrics

@torch.no_grad()
def evaluate(model, loader, criterion, device, amp=True):
    model.eval()
    total_loss = 0.0
    metrics_sum = {"iou": 0.0, "dice": 0.0, "precision": 0.0, "recall": 0.0}
    num_batches = len(loader)

    if num_batches == 0:
        return {"loss": 0.0, "iou": 0.0, "dice": 0.0, "precision": 0.0, "recall": 0.0}

    for images, masks in tqdm(loader, desc="Val", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        if amp and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(images)
                loss, _, _ = criterion(logits, masks)
        else:
            logits = model(images)
            loss, _, _ = criterion(logits, masks)

        batch_metrics = calculate_metrics(logits, masks)
        total_loss += loss.item()
        for k in metrics_sum:
            metrics_sum[k] += batch_metrics[k]

    avg_metrics = {k: v / num_batches for k, v in metrics_sum.items()}
    avg_metrics["loss"] = total_loss / num_batches
    return avg_metrics

def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 65)
    print(f"SAM 2 Road Segmentation Training")
    print(f"Dataset:       {args.dataset.upper()}")
    print(f"Device:        {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Image Size:    {args.img_size}x{args.img_size}")
    print(f"Batch Size:    {args.batch_size}")
    print(f"Epochs:        {args.epochs}")
    print(f"Mixed Prec.:   {args.amp and device.type == 'cuda'}")
    print("=" * 65)

    # 1. Datasets & Loaders
    print("Loading datasets...")
    train_dataset = get_road_dataset(args.dataset, args.data_root,
                                     img_size=args.img_size, is_train=True,
                                     max_samples=args.max_train_samples)
    val_dataset = get_road_dataset(args.dataset, args.data_root,
                                   img_size=args.img_size, is_train=False)

    print(f"Training samples:   {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    # 2. Model & Loss
    model = SAM2RoadModel(freeze_backbone=True, device=device)
    model.to(device)

    # Optionally resume or fine-tune
    if args.resume and os.path.exists(args.resume):
        print(f"Resuming weights from {args.resume}...")
        ckpt = torch.load(args.resume, map_location=device)
        model.decoder.load_state_dict(ckpt.get("decoder_state_dict", ckpt))

    criterion = CompoundRoadLoss(bce_weight=1.0, dice_weight=1.0, pos_weight=2.5)

    # Only optimize the decoder parameters (backbone is frozen for low VRAM)
    trainable_params = [p for p in model.decoder.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and device.type == "cuda"))

    best_val_iou = 0.0
    history = []

    print("\nStarting training loop...")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_stats = train_epoch(model, train_loader, criterion, optimizer, scaler, device, amp=args.amp)
        val_stats = evaluate(model, val_loader, criterion, device, amp=args.amp)
        scheduler.step()

        elapsed = time.time() - t0
        lr_curr = optimizer.param_groups[0]["lr"]

        print(f"Epoch [{epoch:02d}/{args.epochs:02d}] ({elapsed:.1f}s, lr={lr_curr:.2e}) | "
              f"Train Loss: {train_stats['loss']:.4f} (IoU: {train_stats['iou']:.3f}) | "
              f"Val Loss: {val_stats['loss']:.4f} (IoU: {val_stats['iou']:.3f}, Dice: {val_stats['dice']:.3f})")

        epoch_record = {
            "epoch": epoch,
            "train": train_stats,
            "val": val_stats,
            "lr": lr_curr,
            "time_sec": elapsed
        }
        history.append(epoch_record)

        # Checkpoints
        latest_path = os.path.join(args.save_dir, f"sam2_road_{args.dataset}_latest.pt")
        torch.save({
            "epoch": epoch,
            "decoder_state_dict": model.decoder.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_iou": val_stats["iou"]
        }, latest_path)

        if val_stats["iou"] > best_val_iou:
            best_val_iou = val_stats["iou"]
            best_path = os.path.join(args.save_dir, f"sam2_road_{args.dataset}_best.pt")
            torch.save({
                "epoch": epoch,
                "decoder_state_dict": model.decoder.state_dict(),
                "val_iou": best_val_iou
            }, best_path)
            print(f"  --> Saved new best model to {best_path} (Val IoU: {best_val_iou:.4f})")

    # Save training history JSON
    history_path = os.path.join(args.save_dir, f"history_{args.dataset}.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining completed! History saved to {history_path}")

if __name__ == "__main__":
    main()


#!/usr/bin/env python3
"""
Curriculum Training Pipeline for SAM 1 Road Extraction:
  Stage 1: Pre-training on DeepGlobe (5,000 diverse tiles)
  Stage 2: Fine-tuning on SpaceNet 3 (ultra-high-res 30cm multi-city imagery)
Memory-optimized with Gradient Accumulation & BFloat16 AMP for RTX 4050 6GB.
"""

import os
import sys
import argparse
import time
import json
import gc
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from models.sam1_road import SAM1RoadModel
from datasets.road_dataset import get_road_dataset
from utils.losses import CompoundBCEWithDiceLoss, CompoundFocalWithDiceLoss, RunningThresholdMetrics

def train_epoch(model, loader, criterion, optimizer, scaler, device, accum_steps=4):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    num_batches = len(loader)

    pbar = tqdm(loader, desc="Train", leave=False)
    for step, (images, masks) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(images)
            loss, _, _ = criterion(logits, masks)
            loss_scaled = loss / accum_steps

        scaler.scale(loss_scaled).backward()

        if (step + 1) % accum_steps == 0 or (step + 1) == num_batches:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / max(1, num_batches)

@torch.no_grad()
def evaluate_epoch(model, loader, criterion, device, max_eval_batches=50):
    model.eval()
    total_loss = 0.0
    metric_tracker = RunningThresholdMetrics()
    num_batches = 0

    for step, (images, masks) in enumerate(tqdm(loader, desc="Eval", leave=False)):
        if max_eval_batches and step >= max_eval_batches:
            break
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(images)
            loss, _, _ = criterion(logits, masks)

        total_loss += loss.item()
        num_batches += 1
        metric_tracker.update(logits, masks)

    if num_batches == 0:
        return 0.0, 0.50, {"iou": 0.0, "dice": 0.0, "precision": 0.0, "recall": 0.0}

    best_thresh, best_metrics, _ = metric_tracker.get_best()
    return total_loss / num_batches, best_thresh, best_metrics

def run_curriculum_experiment(config, data_root, save_dir, exp_name="exp_1"):
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 70)
    print(f"RUNNING CURRICULUM EXPERIMENT: {exp_name}")
    print(f"Config: {json.dumps(config, indent=2)}")
    print("=" * 70)

    # Instantiate Loss
    if config.get("loss_type") == "focal_dice":
        criterion = CompoundFocalWithDiceLoss(alpha=0.75, gamma=2.0)
    else:
        criterion = CompoundBCEWithDiceLoss(pos_weight=config.get("pos_weight", 2.5))

    # Initialize SAM 1 Model
    model = SAM1RoadModel(freeze_backbone=True, device=device).to(device)

    img_size = config.get("img_size", 1024)
    batch_size = config.get("batch_size", 1)
    accum_steps = config.get("accum_steps", 4)
    scaler = torch.amp.GradScaler("cuda")

    history = {
        "exp_name": exp_name,
        "config": config,
        "stage1_deepglobe": [],
        "stage2_spacenet": [],
        "best_deepglobe_iou": 0.0,
        "best_spacenet_iou": 0.0,
        "best_spacenet_thresh": 0.50
    }

    # -------------------------------------------------------------
    # STAGE 1: Pre-training on DeepGlobe
    # -------------------------------------------------------------
    print("\n>>> [STAGE 1] Pre-training on DeepGlobe (General Road Features)...")
    dg_train = get_road_dataset("deepglobe", data_root, img_size=img_size, is_train=True,
                                max_samples=config.get("max_dg_samples", None))
    dg_val = get_road_dataset("deepglobe", data_root, img_size=img_size, is_train=False)

    dg_train_loader = DataLoader(dg_train, batch_size=batch_size, shuffle=True,
                                 num_workers=0, pin_memory=True, drop_last=True)
    dg_val_loader = DataLoader(dg_val, batch_size=batch_size, shuffle=False,
                               num_workers=0, pin_memory=True)

    s1_lr = config.get("stage1_lr", 1e-4)
    optimizer_s1 = AdamW(model.decoder.parameters(), lr=s1_lr, weight_decay=1e-4)
    scheduler_s1 = CosineAnnealingLR(optimizer_s1, T_max=config.get("stage1_epochs", 3), eta_min=1e-6)

    best_dg_iou = 0.0
    stage1_ckpt_path = os.path.join(save_dir, f"{exp_name}_stage1_dg_best.pt")

    for epoch in range(1, config.get("stage1_epochs", 3) + 1):
        t0 = time.time()
        train_loss = train_epoch(model, dg_train_loader, criterion, optimizer_s1, scaler, device, accum_steps)
        val_loss, thresh, metrics = evaluate_epoch(model, dg_val_loader, criterion, device,
                                                   max_eval_batches=config.get("max_eval_batches", 50))
        scheduler_s1.step()
        elapsed = time.time() - t0

        print(f"Stage 1 Epoch [{epoch}/{config.get('stage1_epochs', 3)}] ({elapsed:.1f}s) | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val IoU: {metrics['iou']:.4f} (at thresh={thresh:.2f})")

        history["stage1_deepglobe"].append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "val_iou": metrics["iou"], "val_dice": metrics["dice"], "thresh": thresh
        })

        if metrics["iou"] > best_dg_iou:
            best_dg_iou = metrics["iou"]
            torch.save(model.decoder.state_dict(), stage1_ckpt_path)
            print(f"  * Saved new best Stage 1 weights (IoU: {best_dg_iou:.4f})")

        gc.collect()
        torch.cuda.empty_cache()

    history["best_deepglobe_iou"] = best_dg_iou

    # -------------------------------------------------------------
    # STAGE 2: Fine-Tuning on SpaceNet 3 (Domain Adaptation)
    # -------------------------------------------------------------
    print("\n>>> [STAGE 2] Fine-tuning on SpaceNet 3 (High-Res Multi-City Geometry)...")
    if os.path.exists(stage1_ckpt_path):
        print(f"Loading Stage 1 checkpoint from {stage1_ckpt_path}...")
        model.decoder.load_state_dict(torch.load(stage1_ckpt_path, map_location=device))

    sn_train = get_road_dataset("spacenet", data_root, img_size=img_size, is_train=True)
    sn_val = get_road_dataset("spacenet", data_root, img_size=img_size, is_train=False)

    sn_train_loader = DataLoader(sn_train, batch_size=batch_size, shuffle=True,
                                 num_workers=0, pin_memory=True, drop_last=True)
    sn_val_loader = DataLoader(sn_val, batch_size=batch_size, shuffle=False,
                               num_workers=0, pin_memory=True)

    s2_lr = config.get("stage2_lr", 2e-5)
    optimizer_s2 = AdamW(model.decoder.parameters(), lr=s2_lr, weight_decay=1e-4)
    scheduler_s2 = CosineAnnealingLR(optimizer_s2, T_max=config.get("stage2_epochs", 3), eta_min=1e-6)

    best_sn_iou = 0.0
    best_sn_metrics = {}
    best_sn_thresh = 0.50
    stage2_ckpt_path = os.path.join(save_dir, f"{exp_name}_stage2_sn_best.pt")

    for epoch in range(1, config.get("stage2_epochs", 3) + 1):
        t0 = time.time()
        train_loss = train_epoch(model, sn_train_loader, criterion, optimizer_s2, scaler, device, accum_steps)
        val_loss, thresh, metrics = evaluate_epoch(model, sn_val_loader, criterion, device, max_eval_batches=None)
        scheduler_s2.step()
        elapsed = time.time() - t0

        print(f"Stage 2 Epoch [{epoch}/{config.get('stage2_epochs', 3)}] ({elapsed:.1f}s) | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val IoU: {metrics['iou']:.4f} (at thresh={thresh:.2f})")

        history["stage2_spacenet"].append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "val_iou": metrics["iou"], "val_dice": metrics["dice"], "thresh": thresh
        })

        if metrics["iou"] > best_sn_iou:
            best_sn_iou = metrics["iou"]
            best_sn_thresh = thresh
            best_sn_metrics = metrics
            torch.save({
                "decoder_state_dict": model.decoder.state_dict(),
                "config": config,
                "best_thresh": best_sn_thresh,
                "best_iou": best_sn_iou,
                "metrics": best_sn_metrics
            }, stage2_ckpt_path)
            print(f"  * Saved new best Stage 2 weights (IoU: {best_sn_iou:.4f})")

        gc.collect()
        torch.cuda.empty_cache()

    history["best_spacenet_iou"] = best_sn_iou
    history["best_spacenet_thresh"] = best_sn_thresh
    history["best_spacenet_metrics"] = best_sn_metrics

    # Save experiment result
    res_file = os.path.join(save_dir, f"{exp_name}_result.json")
    with open(res_file, "w") as f:
        json.dump(history, f, indent=2)

    return history

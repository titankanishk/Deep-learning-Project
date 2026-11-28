"""Training entrypoint for DLinkNet34MultiTask and ConvNeXtFPNTopo."""

from __future__ import annotations

import argparse
import csv
import json
import os
import os.path as osp
import random
import time
import uuid
from typing import Any

import numpy as np
from ruamel.yaml import YAML
import torch
from tqdm import tqdm

from road_topo_net.datasets import build_dataloaders
from road_topo_net.losses import MultiTaskRoadTopoLoss
from road_topo_net.metrics import compute_cldice, compute_pixel_metrics
from road_topo_net.models import build_model


def load_config(path: str) -> dict[str, Any]:
    yaml = YAML(typ="safe")
    with open(path, "r", encoding="utf-8") as f:
        return dict(yaml.load(f))


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved = dict(batch)
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            moved[k] = v.to(device)
    return moved


def _append_results_csv(csv_path: str, row: dict[str, Any]) -> None:
    os.makedirs(osp.dirname(csv_path), exist_ok=True)
    fieldnames = [
        "run_id",
        "experiment",
        "model",
        "dataset",
        "device",
        "epochs",
        "best_val_iou",
        "best_val_cldice",
        "final_train_loss",
        "wall_seconds",
        "checkpoint",
    ]
    write_header = not osp.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


@torch.no_grad()
def evaluate_validation(
    model: torch.nn.Module,
    val_loader: torch.utils.data.DataLoader,
    criterion: MultiTaskRoadTopoLoss,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    ious: list[float] = []
    cldices: list[float] = []
    n_batches = 0

    for raw_batch in val_loader:
        batch = _move_batch(raw_batch, device)
        outputs = model(batch["image"], batch["src_yx"], batch["dst_yx"])
        loss, _ = criterion(outputs, batch)
        total_loss += float(loss.item())
        n_batches += 1

        probs = torch.sigmoid(outputs["road_logits"]).cpu().numpy()
        gts = raw_batch["road_mask"].numpy()
        for p, g in zip(probs[:, 0], gts[:, 0]):
            ious.append(compute_pixel_metrics(p, g)["iou"])
            cldices.append(compute_cldice(p, g)["cldice"])

    return {
        "val_loss": total_loss / max(n_batches, 1),
        "val_iou": float(np.mean(ious)) if ious else 0.0,
        "val_cldice": float(np.mean(cldices)) if cldices else 0.0,
    }


def train_from_config(cfg: dict[str, Any], device_override: str = "auto") -> dict[str, Any]:
    set_seed(int(cfg.get("seed", 42)))
    device = select_device(device_override if device_override != "auto" else cfg.get("device", "auto"))

    train_loader, val_loader = build_dataloaders(cfg)
    model_cfg = cfg["model"]
    model = build_model(
        model_cfg["name"],
        pretrained_backbone=bool(model_cfg.get("pretrained_backbone", False)),
        use_topo_head=bool(model_cfg.get("use_topo_head", True)),
        num_curve_samples=int(model_cfg.get("num_curve_samples", 16)),
    ).to(device)

    loss_cfg = cfg.get("loss", {})
    criterion = MultiTaskRoadTopoLoss(
        w_road=float(loss_cfg.get("w_road", 1.0)),
        w_cldice=float(loss_cfg.get("w_cldice", 0.5)),
        w_kp=float(loss_cfg.get("w_kp", 0.5)),
        w_orient=float(loss_cfg.get("w_orient", 0.5)),
        w_edge=float(loss_cfg.get("w_edge", 0.5)),
        cldice_iters=int(loss_cfg.get("cldice_iters", 5)),
    )

    train_cfg = cfg["train"]
    epochs = int(train_cfg.get("epochs", 5))
    lr = float(train_cfg.get("lr", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_accum = int(train_cfg.get("grad_accum", 1))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    exp_name = cfg.get("experiment_name", model_cfg["name"])
    ckpt_dir = osp.join(cfg.get("checkpoint_dir", "checkpoints_smriti"), exp_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt_path = osp.join(ckpt_dir, "best.pt")

    run_id = uuid.uuid4().hex[:8]
    start_time = time.time()
    best_score = -1.0
    best_metrics = {"val_iou": 0.0, "val_cldice": 0.0, "val_loss": 0.0}
    final_train_loss = 0.0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        step_count = 0

        pbar = tqdm(train_loader, desc=f"[{exp_name}] Epoch {epoch}/{epochs} ({device.type})", leave=False)
        for step_idx, raw_batch in enumerate(pbar, start=1):
            batch = _move_batch(raw_batch, device)
            outputs = model(batch["image"], batch["src_yx"], batch["dst_yx"])
            loss, _ = criterion(outputs, batch)
            (loss / grad_accum).backward()

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                optimizer.zero_grad()

            running_loss += float(loss.item())
            step_count += 1
            pbar.set_postfix(loss=f"{running_loss / step_count:.4f}")

        scheduler.step()
        final_train_loss = running_loss / max(step_count, 1)
        val_stats = evaluate_validation(model, val_loader, criterion, device)
        score = 0.5 * val_stats["val_iou"] + 0.5 * val_stats["val_cldice"]

        epoch_rec = {
            "epoch": epoch,
            "train_loss": final_train_loss,
            **val_stats,
        }
        history.append(epoch_rec)
        print(
            f"Epoch {epoch}/{epochs} | train_loss={final_train_loss:.4f} | "
            f"val_iou={val_stats['val_iou']:.4f} | val_cldice={val_stats['val_cldice']:.4f}"
        )

        if score >= best_score:
            best_score = score
            best_metrics = val_stats
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "val_stats": val_stats,
                },
                best_ckpt_path,
            )

    wall_seconds = round(time.time() - start_time, 2)
    history_path = osp.join(ckpt_dir, "history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    result_row = {
        "run_id": run_id,
        "experiment": exp_name,
        "model": model_cfg["name"],
        "dataset": cfg["dataset"]["type"],
        "device": device.type,
        "epochs": epochs,
        "best_val_iou": round(best_metrics["val_iou"], 4),
        "best_val_cldice": round(best_metrics["val_cldice"], 4),
        "final_train_loss": round(final_train_loss, 4),
        "wall_seconds": wall_seconds,
        "checkpoint": best_ckpt_path,
    }
    _append_results_csv(cfg.get("results_csv", "experiments/results.csv"), result_row)
    return result_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Train orientation-aware road topology model.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--device", default="auto", help="Device override (auto, mps, cuda, cpu).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary = train_from_config(cfg, device_override=args.device)
    print("Training complete:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Automated Multi-Experiment Hyperparameter Tuner for SAM 1 Road Segmentation
Executes Strategy A (Two-Stage Curriculum Learning) across a hyperparameter grid
with a time budget (e.g. 3-4 hours) on NVIDIA RTX 4050 GPU.
"""

import os
import sys
import argparse
import time
import json
import shutil

from train_curriculum import run_curriculum_experiment

EXPERIMENT_GRID = [
    {
        "name": "Exp1_BCE_Dice_pos2.5_lr1e-4",
        "stage1_lr": 1e-4,
        "stage2_lr": 2e-5,
        "pos_weight": 2.5,
        "loss_type": "bce_dice",
        "description": "Baseline BCE+Dice with moderate road positive weight (2.5)"
    },
    {
        "name": "Exp2_BCE_Dice_pos4.0_lr1e-4",
        "stage1_lr": 1e-4,
        "stage2_lr": 2e-5,
        "pos_weight": 4.0,
        "loss_type": "bce_dice",
        "description": "High road penalty (pos_weight 4.0) to prioritize thin road recall"
    },
    {
        "name": "Exp3_Focal_Dice_lr1e-4",
        "stage1_lr": 1e-4,
        "stage2_lr": 2e-5,
        "loss_type": "focal_dice",
        "description": "Focal Loss + Dice to focus gradient on hard/occluded road segments"
    },
    {
        "name": "Exp4_Fast_LR_pos2.5",
        "stage1_lr": 2e-4,
        "stage2_lr": 4e-5,
        "pos_weight": 2.5,
        "loss_type": "bce_dice",
        "description": "Higher learning rate (2e-4 / 4e-5) for faster convergence"
    },
    {
        "name": "Exp5_Conservative_pos3.0",
        "stage1_lr": 8e-5,
        "stage2_lr": 1.5e-5,
        "pos_weight": 3.0,
        "loss_type": "bce_dice",
        "description": "Conservative learning rate with balanced road weighting"
    }
]

def generate_markdown_leaderboard(leaderboard, md_path):
    # Sort by SpaceNet IoU descending
    sorted_board = sorted(leaderboard, key=lambda x: x.get("spacenet_iou", 0.0), reverse=True)

    lines = [
        "# SAM 1 Road Segmentation — Hyperparameter Tuning Leaderboard",
        f"*Last Updated: {time.strftime('%Y-%m-%d %H:%M:%S')}*\n",
        "| Rank | Experiment | Loss Type | Pos Wt | S1 LR | S2 LR | DeepGlobe IoU | SpaceNet IoU | SpaceNet Dice | Optimal Thresh |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    ]

    for rank, entry in enumerate(sorted_board, 1):
        cfg = entry["config"]
        lines.append(
            f"| **#{rank}** | `{entry['exp_name']}` | `{cfg.get('loss_type')}` | "
            f"`{cfg.get('pos_weight', 'N/A')}` | `{cfg.get('stage1_lr'):.1e}` | `{cfg.get('stage2_lr'):.1e}` | "
            f"**{entry.get('deepglobe_iou', 0.0):.4f}** | **{entry.get('spacenet_iou', 0.0):.4f}** | "
            f"{entry.get('spacenet_dice', 0.0):.4f} | `{entry.get('optimal_thresh', 0.50):.2f}` |"
        )

    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")

def main():
    parser = argparse.ArgumentParser(description="Automated 3-4 Hour Hyperparameter Tuner for SAM 1")
    parser.add_argument("--time-budget-hours", type=float, default=3.5,
                        help="Maximum total time budget in hours (default: 3.5 hours)")
    parser.add_argument("--stage1-epochs", type=int, default=3,
                        help="Number of epochs for Stage 1 (DeepGlobe)")
    parser.add_argument("--stage2-epochs", type=int, default=3,
                        help="Number of epochs for Stage 2 (SpaceNet)")
    parser.add_argument("--max-dg-samples", type=int, default=1500,
                        help="Cap DeepGlobe training samples per epoch for fast turnaround (default: 1500)")
    parser.add_argument("--data-root", type=str,
                        default=os.path.join(os.path.dirname(__file__), "data"),
                        help="Data root directory")
    parser.add_argument("--save-dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "checkpoints", "auto_tune"),
                        help="Save directory for tuning checkpoints and logs")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    leaderboard_json = os.path.join(args.save_dir, "leaderboard.json")
    leaderboard_md = os.path.join(args.save_dir, "LEADERBOARD.md")
    best_overall_pt = os.path.join(args.save_dir, "best_curriculum_model.pt")

    leaderboard = []
    if os.path.exists(leaderboard_json):
        try:
            with open(leaderboard_json) as f:
                leaderboard = json.load(f)
        except Exception:
            leaderboard = []

    global_start_time = time.time()
    budget_seconds = args.time_budget_hours * 3600
    best_global_iou = max([x.get("spacenet_iou", 0.0) for x in leaderboard], default=0.0)

    print("=" * 75)
    print("STARTING SAM 1 AUTOMATED CURRICULUM HYPERPARAMETER TUNING")
    print(f"Time Budget:         {args.time_budget_hours:.1f} Hours ({budget_seconds/60:.0f} Minutes)")
    print(f"Stage 1 Epochs (DG): {args.stage1_epochs}")
    print(f"Stage 2 Epochs (SN): {args.stage2_epochs}")
    print(f"DeepGlobe Samples:   {args.max_dg_samples} per epoch")
    print(f"Results Directory:   {args.save_dir}")
    print("=" * 75)

    for i, exp in enumerate(EXPERIMENT_GRID):
        elapsed = time.time() - global_start_time
        remaining = budget_seconds - elapsed

        if remaining <= 10 and i > 0:
            print(f"\n[TIME BUDGET REACHED] Elapsed: {elapsed/3600:.2f}h / {args.time_budget_hours:.2f}h. Stopping gracefully.")
            break

        exp_name = exp["name"]
        print(f"\n>>> [EXPERIMENT {i+1}/{len(EXPERIMENT_GRID)}]: {exp_name}")
        print(f"Description: {exp.get('description')}")
        print(f"Remaining Time Budget: {remaining/3600:.2f} hours")

        cfg = exp.copy()
        cfg["stage1_epochs"] = args.stage1_epochs
        cfg["stage2_epochs"] = args.stage2_epochs
        cfg["max_dg_samples"] = args.max_dg_samples
        cfg["accum_steps"] = 4
        cfg["img_size"] = 1024
        cfg["batch_size"] = 1

        exp_history = run_curriculum_experiment(cfg, args.data_root, args.save_dir, exp_name=exp_name)

        sn_iou = exp_history["best_spacenet_iou"]
        sn_metrics = exp_history.get("best_spacenet_metrics", {})
        dg_iou = exp_history["best_deepglobe_iou"]
        opt_thresh = exp_history.get("best_spacenet_thresh", 0.50)

        entry = {
            "exp_name": exp_name,
            "config": exp,
            "deepglobe_iou": dg_iou,
            "spacenet_iou": sn_iou,
            "spacenet_dice": sn_metrics.get("dice", 0.0),
            "spacenet_precision": sn_metrics.get("precision", 0.0),
            "spacenet_recall": sn_metrics.get("recall", 0.0),
            "optimal_thresh": opt_thresh,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }

        leaderboard.append(entry)
        with open(leaderboard_json, "w") as f:
            json.dump(leaderboard, f, indent=2)

        generate_markdown_leaderboard(leaderboard, leaderboard_md)

        # Update global best checkpoint
        if sn_iou > best_global_iou:
            best_global_iou = sn_iou
            stage2_ckpt = os.path.join(args.save_dir, f"{exp_name}_stage2_sn_best.pt")
            if os.path.exists(stage2_ckpt):
                shutil.copyfile(stage2_ckpt, best_overall_pt)
                print(f"\n🏆 NEW GLOBAL BEST MODEL! SpaceNet IoU: {best_global_iou:.4f} -> Saved to {best_overall_pt}")

    total_time_h = (time.time() - global_start_time) / 3600
    print("\n" + "=" * 75)
    print(f"TUNING COMPLETE! Finished in {total_time_h:.2f} hours.")
    print(f"Best SpaceNet IoU: {best_global_iou:.4f}")
    print(f"Leaderboard: {leaderboard_md}")
    print("=" * 75)

if __name__ == "__main__":
    main()

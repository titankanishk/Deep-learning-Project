from argparse import ArgumentParser
from datetime import datetime, timezone
import csv
import hashlib
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import subprocess
import time
import yaml
import signal
import atexit

from utils import load_config
from dataset import SatMapDataset, graph_collate_fn
from model import SAMRoad

import wandb

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.callbacks import Callback

ACTIVE_RUN_ROW = None
FIT_STARTED_AT = None


parser = ArgumentParser()
parser.add_argument(
    "--config",
    default=None,
    help="config file (.yml) containing the hyper-parameters for training. "
    "If None, use the nnU-Net config. See /config for examples.",
)
parser.add_argument(
    "--resume", default=None, help="checkpoint of the last epoch of the model"
)
parser.add_argument(
    "--precision", default=16, help="32 or 16"
)
parser.add_argument(
    "--fast_dev_run", default=False, action='store_true'
)
parser.add_argument(
    "--dev_run", default=False, action='store_true'
)
parser.add_argument(
    "--short", default=False, action='store_true',
    help="Limit training to two hours (including validation); useful for screening.",
)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--resample_mode", choices=["none", "argmax", "softmax"], default=None)
parser.add_argument("--resample_temp", type=float, default=None)
parser.add_argument("--resample_sources", action="store_true", default=None)
parser.add_argument("--inject_fp_nodes", type=int, default=None)
parser.add_argument("--curved_evidence", action="store_true", default=None)
parser.add_argument("--nms_gt_training_nodes", action="store_true", default=None)
parser.add_argument("--snap_tau", type=float, default=None)
parser.add_argument("--multiscale_pair", action="store_true", default=None)
parser.add_argument("--multiscale_fine_stride", default=None)
parser.add_argument("--fine_spatial_mix", action="store_true", default=None)
parser.add_argument("--multiscale_corridor", action="store_true", default=None)
parser.add_argument("--endpoint_context", action="store_true", default=None)
parser.add_argument("--vit_mid_block", type=int, default=None)
parser.add_argument("--vit_mid_blocks", default=None)
parser.add_argument("--vit_mid_to_decoder", action="store_true", default=None)
parser.add_argument("--high_res_stem", action="store_true", default=None)
parser.add_argument("--decoupled_road_head", action="store_true", default=None)
parser.add_argument("--decoder_fine_mix", action="store_true", default=None)
parser.add_argument("--road_cldice_weight", type=float, default=None)
parser.add_argument("--road_dice_weight", type=float, default=None)
parser.add_argument("--kp_dice_weight", type=float, default=None)
parser.add_argument("--topo_loss_weight", type=float, default=None)
parser.add_argument("--mask_gap_aug_prob", type=float, default=None)
parser.add_argument("--mask_gap_road_focused", action="store_true", default=None)
parser.add_argument("--rgb_shadow_aug_prob", type=float, default=None)
parser.add_argument("--rgb_shadow_strength_min", type=float, default=None)
parser.add_argument("--rgb_shadow_strength_max", type=float, default=None)
parser.add_argument("--topo_focal_gamma", type=float, default=None)
parser.add_argument("--topo_point_jitter", type=float, default=None)
parser.add_argument("--data_worker_num", type=int, default=None)
parser.add_argument("--save_top_k", type=int, default=None)
parser.add_argument("--save_last_only", action="store_true", default=None)


class EpochTimingCallback(Callback):
    """Measure complete train+validation epoch wall time."""

    def __init__(self):
        self.epoch_start = None
        self.epoch_seconds = []

    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_start = time.perf_counter()

    def on_validation_epoch_end(self, trainer, pl_module):
        if self.epoch_start is None or trainer.sanity_checking:
            return
        elapsed = time.perf_counter() - self.epoch_start
        self.epoch_seconds.append(elapsed)
        if trainer.logger is not None:
            trainer.logger.log_metrics({"epoch_seconds": elapsed}, step=trainer.global_step)
        self.epoch_start = None


def _git_hash():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        repo = Path(__file__).resolve().parent
        digest = hashlib.sha256()
        digest.update(subprocess.check_output(
            ["git", "diff", "HEAD", "--binary"], cwd=repo, stderr=subprocess.DEVNULL
        ))
        untracked = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard"], cwd=repo,
            text=True, stderr=subprocess.DEVNULL,
        ).splitlines()
        for name in sorted(untracked):
            file_path = repo / name
            if file_path.is_file() and file_path.suffix == ".py":
                digest.update(name.encode())
                digest.update(file_path.read_bytes())
        return f"{commit}-worktree-{digest.hexdigest()[:12]}"
    except Exception:
        return "unknown"


def _record_experiment(row):
    """Append/update one durable experiment row in sam_road/results.csv."""
    path = Path(__file__).resolve().parent / "results.csv"
    columns = ["run_id", "status", "config", "git_hash", "seed", "flags",
               "metrics", "epoch_seconds", "gpu_hours", "started_utc", "ended_utc", "checkpoint", "error"]
    rows = []
    if path.exists():
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
    replaced = False
    for i, old in enumerate(rows):
        if old.get("run_id") == row["run_id"]:
            rows[i] = {**old, **row}
            replaced = True
            break
    if not replaced:
        rows.append(row)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _handle_stop_signal(signum, _frame):
    if ACTIVE_RUN_ROW is not None:
        elapsed = max(0.0, time.perf_counter() - FIT_STARTED_AT) if FIT_STARTED_AT is not None else 0.0
        ACTIVE_RUN_ROW.update({
            "status": "interrupted", "gpu_hours": f"{elapsed / 3600.0:.6f}",
            "ended_utc": datetime.now(timezone.utc).isoformat(),
            "error": f"received signal {signum}",
        })
        _record_experiment(ACTIVE_RUN_ROW)
        ACTIVE_RUN_ROW = None
    raise SystemExit(128 + signum)


def _finalize_unfinished_run():
    if ACTIVE_RUN_ROW is not None and ACTIVE_RUN_ROW.get("status") == "running":
        ACTIVE_RUN_ROW.update({
            "status": "failed", "ended_utc": datetime.now(timezone.utc).isoformat(),
            "error": "process exited before fit completed",
        })
        _record_experiment(ACTIVE_RUN_ROW)


atexit.register(_finalize_unfinished_run)


if __name__ == "__main__":
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, _handle_stop_signal)
    signal.signal(signal.SIGINT, _handle_stop_signal)
    config = load_config(args.config)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is unavailable; refusing to start an experiment on CPU")
    dev_run = args.dev_run or args.fast_dev_run
    config.RESAMPLE_MODE = args.resample_mode or config.get("RESAMPLE_MODE", "none")
    config.RESAMPLE_TEMP = args.resample_temp if args.resample_temp is not None else config.get("RESAMPLE_TEMP", 0.1)
    config.RESAMPLE_SOURCES = args.resample_sources if args.resample_sources is not None else config.get("RESAMPLE_SOURCES", False)
    config.INJECT_FP_NODES = args.inject_fp_nodes if args.inject_fp_nodes is not None else config.get("INJECT_FP_NODES", 0)
    config.CURVED_EVIDENCE = args.curved_evidence if args.curved_evidence is not None else config.get("CURVED_EVIDENCE", False)
    config.NMS_GT_TRAINING_NODES = args.nms_gt_training_nodes if args.nms_gt_training_nodes is not None else config.get("NMS_GT_TRAINING_NODES", False)
    config.SNAP_TAU = args.snap_tau if args.snap_tau is not None else config.get("SNAP_TAU", 8.0)
    config.MULTISCALE_PAIR_EVIDENCE = args.multiscale_pair if args.multiscale_pair is not None else config.get("MULTISCALE_PAIR_EVIDENCE", False)
    config.MULTISCALE_FINE_STRIDE = args.multiscale_fine_stride if args.multiscale_fine_stride is not None else config.get("MULTISCALE_FINE_STRIDE", 4)
    config.FINE_SPATIAL_MIX = args.fine_spatial_mix if args.fine_spatial_mix is not None else config.get("FINE_SPATIAL_MIX", False)
    config.MULTISCALE_CORRIDOR = args.multiscale_corridor if args.multiscale_corridor is not None else config.get("MULTISCALE_CORRIDOR", False)
    config.ENDPOINT_CONTEXT = args.endpoint_context if args.endpoint_context is not None else config.get("ENDPOINT_CONTEXT", False)
    config.VIT_MID_BLOCK_IDX = args.vit_mid_block if args.vit_mid_block is not None else config.get("VIT_MID_BLOCK_IDX", None)
    if args.vit_mid_blocks is not None:
        config.VIT_MID_BLOCKS = [int(x) for x in str(args.vit_mid_blocks).split(",") if x.strip()]
    else:
        config.VIT_MID_BLOCKS = config.get("VIT_MID_BLOCKS", None)
    config.VIT_MID_TO_DECODER = args.vit_mid_to_decoder if args.vit_mid_to_decoder is not None else config.get("VIT_MID_TO_DECODER", False)
    config.HIGH_RES_STEM = args.high_res_stem if args.high_res_stem is not None else config.get("HIGH_RES_STEM", False)
    config.DECOUPLED_ROAD_HEAD = args.decoupled_road_head if args.decoupled_road_head is not None else config.get("DECOUPLED_ROAD_HEAD", False)
    config.DECODER_FINE_MIX = args.decoder_fine_mix if args.decoder_fine_mix is not None else config.get("DECODER_FINE_MIX", False)
    config.ROAD_CLDICE_WEIGHT = args.road_cldice_weight if args.road_cldice_weight is not None else config.get("ROAD_CLDICE_WEIGHT", 0.0)
    config.ROAD_DICE_WEIGHT = args.road_dice_weight if args.road_dice_weight is not None else config.get("ROAD_DICE_WEIGHT", 0.0)
    config.KP_DICE_WEIGHT = args.kp_dice_weight if args.kp_dice_weight is not None else config.get("KP_DICE_WEIGHT", 0.0)
    config.TOPO_LOSS_WEIGHT = args.topo_loss_weight if args.topo_loss_weight is not None else config.get("TOPO_LOSS_WEIGHT", 1.0)
    config.MASK_GAP_AUG_PROB = args.mask_gap_aug_prob if args.mask_gap_aug_prob is not None else config.get("MASK_GAP_AUG_PROB", 0.0)
    config.MASK_GAP_ROAD_FOCUSED = args.mask_gap_road_focused if args.mask_gap_road_focused is not None else config.get("MASK_GAP_ROAD_FOCUSED", False)
    config.RGB_SHADOW_AUG_PROB = args.rgb_shadow_aug_prob if args.rgb_shadow_aug_prob is not None else config.get("RGB_SHADOW_AUG_PROB", 0.0)
    config.RGB_SHADOW_STRENGTH_MIN = args.rgb_shadow_strength_min if args.rgb_shadow_strength_min is not None else config.get("RGB_SHADOW_STRENGTH_MIN", 0.50)
    config.RGB_SHADOW_STRENGTH_MAX = args.rgb_shadow_strength_max if args.rgb_shadow_strength_max is not None else config.get("RGB_SHADOW_STRENGTH_MAX", 0.80)
    config.TOPO_FOCAL_GAMMA = args.topo_focal_gamma if args.topo_focal_gamma is not None else config.get("TOPO_FOCAL_GAMMA", 0.0)
    config.TOPO_POINT_JITTER = args.topo_point_jitter if args.topo_point_jitter is not None else config.get("TOPO_POINT_JITTER", 0.0)
    if args.data_worker_num is not None:
        config.DATA_WORKER_NUM = int(args.data_worker_num)
    if args.save_top_k is not None:
        config.SAVE_TOP_K = int(args.save_top_k)
    if args.save_last_only is not None:
        config.SAVE_LAST_ONLY = bool(args.save_last_only)
    if (
        config.RESAMPLE_MODE != "none" or config.RESAMPLE_SOURCES or config.INJECT_FP_NODES
        or config.CURVED_EVIDENCE or config.NMS_GT_TRAINING_NODES
        or config.MULTISCALE_PAIR_EVIDENCE or config.MULTISCALE_CORRIDOR
        or config.ENDPOINT_CONTEXT or config.VIT_MID_BLOCK_IDX is not None
        or config.VIT_MID_BLOCKS or config.HIGH_RES_STEM or config.DECOUPLED_ROAD_HEAD
        or config.DECODER_FINE_MIX or config.ROAD_CLDICE_WEIGHT or config.ROAD_DICE_WEIGHT
        or config.KP_DICE_WEIGHT or config.MASK_GAP_ROAD_FOCUSED or config.TOPO_FOCAL_GAMMA
    ) and not (
        config.get("ROAD_PLUS", False) or config.get("TOPONET_VERSION", "") == "road_plus"
    ):
        raise ValueError("RoadPlus/multi-scale extensions require ROAD_PLUS config")

    pl.seed_everything(args.seed, workers=True)

    # Persist the run record before constructing the trainer or starting GPU work.
    started_utc = datetime.now(timezone.utc).isoformat()
    run_id = hashlib.sha1(f"{started_utc}:{args.seed}:{args.config}".encode()).hexdigest()[:12]
    config.SAVE_DIR = str(Path(config.get("SAVE_DIR") or "save/checkpoints") / run_id)
    experiment_dir = Path(__file__).resolve().parent / "experiments"
    experiment_dir.mkdir(exist_ok=True)
    experiment_config = experiment_dir / f"{run_id}.yaml"
    effective_config = config.to_dict()
    effective_config["RUN_ID"] = run_id
    effective_config["SOURCE_CONFIG"] = args.config
    effective_config["SEED"] = args.seed
    effective_config["SHORT_TIME_LIMIT"] = bool(args.short)
    flags = ["--short"] if args.short else []
    if args.fast_dev_run:
        flags.append("--fast_dev_run")
    if args.dev_run:
        flags.append("--dev_run")
    if config.RESAMPLE_MODE != "none":
        flags.append(f"--resample_mode={config.RESAMPLE_MODE}")
    if config.RESAMPLE_MODE == "softmax":
        flags.append(f"--resample_temp={config.RESAMPLE_TEMP}")
    if config.RESAMPLE_SOURCES:
        flags.append("--resample_sources")
    if config.INJECT_FP_NODES:
        flags.append(f"--inject_fp_nodes={config.INJECT_FP_NODES}")
    if config.CURVED_EVIDENCE:
        flags.append("--curved_evidence")
    if config.NMS_GT_TRAINING_NODES:
        flags.append("--nms_gt_training_nodes")
        flags.append(f"--snap_tau={config.SNAP_TAU}")
    if config.MULTISCALE_PAIR_EVIDENCE:
        flags.append("--multiscale_pair")
        flags.append(f"--multiscale_fine_stride={config.MULTISCALE_FINE_STRIDE}")
    if config.FINE_SPATIAL_MIX:
        flags.append("--fine_spatial_mix")
    if config.MULTISCALE_CORRIDOR:
        flags.append("--multiscale_corridor")
    if config.ENDPOINT_CONTEXT:
        flags.append("--endpoint_context")
    if config.VIT_MID_BLOCK_IDX is not None:
        flags.append(f"--vit_mid_block={config.VIT_MID_BLOCK_IDX}")
    if config.VIT_MID_BLOCKS:
        flags.append(f"--vit_mid_blocks={','.join(str(x) for x in config.VIT_MID_BLOCKS)}")
    if config.VIT_MID_TO_DECODER:
        flags.append("--vit_mid_to_decoder")
    if config.HIGH_RES_STEM:
        flags.append("--high_res_stem")
    if config.DECOUPLED_ROAD_HEAD:
        flags.append("--decoupled_road_head")
    if config.DECODER_FINE_MIX:
        flags.append("--decoder_fine_mix")
    if config.ROAD_CLDICE_WEIGHT:
        flags.append(f"--road_cldice_weight={config.ROAD_CLDICE_WEIGHT}")
    if config.ROAD_DICE_WEIGHT:
        flags.append(f"--road_dice_weight={config.ROAD_DICE_WEIGHT}")
    if config.KP_DICE_WEIGHT:
        flags.append(f"--kp_dice_weight={config.KP_DICE_WEIGHT}")
    if float(config.TOPO_LOSS_WEIGHT) != 1.0:
        flags.append(f"--topo_loss_weight={config.TOPO_LOSS_WEIGHT}")
    if config.MASK_GAP_AUG_PROB:
        flags.append(f"--mask_gap_aug_prob={config.MASK_GAP_AUG_PROB}")
    if config.MASK_GAP_ROAD_FOCUSED:
        flags.append("--mask_gap_road_focused")
    if config.RGB_SHADOW_AUG_PROB:
        flags.append(f"--rgb_shadow_aug_prob={config.RGB_SHADOW_AUG_PROB}")
    if config.TOPO_FOCAL_GAMMA:
        flags.append(f"--topo_focal_gamma={config.TOPO_FOCAL_GAMMA}")
    if config.TOPO_POINT_JITTER:
        flags.append(f"--topo_point_jitter={config.TOPO_POINT_JITTER}")
    if config.get("SAVE_LAST_ONLY", False):
        flags.append("--save_last_only")
    if args.resume:
        flags.append(f"--resume={args.resume}")
    if args.precision:
        flags.append(f"--precision={args.precision}")
    effective_config["PRECISION"] = args.precision
    effective_config["RESUME_CHECKPOINT"] = args.resume
    effective_config["CLI_FLAGS"] = flags
    with experiment_config.open("w") as f:
        yaml.safe_dump(effective_config, f, sort_keys=True)
    run_row = {
        "run_id": run_id, "status": "running", "config": str(experiment_config.relative_to(Path(__file__).resolve().parent)),
        "git_hash": _git_hash(), "seed": str(args.seed), "flags": " ".join(flags),
        "metrics": "", "epoch_seconds": "", "gpu_hours": "", "error": "",
        "started_utc": started_utc, "ended_utc": "", "checkpoint": "",
    }
    _record_experiment(run_row)
    ACTIVE_RUN_ROW = run_row
    print(f"Experiment run_id={run_id}; config={experiment_config}")

    
    # start a new wandb run to track this script
    wandb.init(
        # set the wandb project where this run will be logged
        project="sam_road",
        # track hyperparameters and run metadata
        config=config,
        # disable wandb if debugging
        mode='disabled' if dev_run else None
    )


    # Good when model architecture/input shape are fixed.
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True
    
    is_road_plus = config.get("ROAD_PLUS", False) or config.get("TOPONET_VERSION", "") == "road_plus"
    if is_road_plus:
        from model_roadplus import SAMRoadplus
        net = SAMRoadplus(config)
    else:
        net = SAMRoad(config)

    train_ds, val_ds = SatMapDataset(config, is_train=True, dev_run=dev_run), SatMapDataset(config, is_train=False, dev_run=dev_run)

    use_pin_memory = bool(config.get("PIN_MEMORY", config.DATA_WORKER_NUM > 0))
    train_loader = DataLoader(
        train_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.DATA_WORKER_NUM,
        pin_memory=use_pin_memory,
        collate_fn=graph_collate_fn,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.DATA_WORKER_NUM,
        pin_memory=use_pin_memory,
        collate_fn=graph_collate_fn,
    )

    save_dir = config.get('SAVE_DIR', None)
    save_top_k = int(config.get("SAVE_TOP_K", -1))
    if bool(config.get("SAVE_LAST_ONLY", False)):
        checkpoint_callback = ModelCheckpoint(
            dirpath=save_dir,
            every_n_epochs=1,
            monitor=None,
            save_top_k=1,
            filename="latest-epoch={epoch}-step={step}",
            auto_insert_metric_name=False,
        )
    elif save_top_k > 0:
        checkpoint_callback = ModelCheckpoint(
            dirpath=save_dir,
            every_n_epochs=1,
            monitor="val_loss",
            mode="min",
            save_top_k=save_top_k,
            save_last=True,
        )
    else:
        checkpoint_callback = ModelCheckpoint(dirpath=save_dir, every_n_epochs=1, save_top_k=-1)
    lr_monitor = LearningRateMonitor(logging_interval='step')

    wandb_logger = WandbLogger()

    # from lightning.pytorch.profilers import AdvancedProfiler
    # profiler = AdvancedProfiler(dirpath='profile', filename='result_fast_matcher')

    accum_grad = int(config.get('ACCUMULATE_GRAD_BATCHES', 8))

    timing_callback = EpochTimingCallback()
    trainer = pl.Trainer(
        max_epochs=config.TRAIN_EPOCHS,
        max_time="00:02:00:00" if args.short else None,
        check_val_every_n_epoch=1,
        num_sanity_val_steps=2,
        callbacks=[checkpoint_callback, lr_monitor, timing_callback],
        logger=wandb_logger,
        fast_dev_run=args.fast_dev_run,
        accumulate_grad_batches=accum_grad,
        # strategy='ddp_find_unused_parameters_true',
        precision=args.precision,
        # profiler=profiler
        )

    fit_started = time.perf_counter()
    FIT_STARTED_AT = fit_started
    try:
        trainer.fit(net, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path=args.resume)
    except BaseException as exc:
        run_row.update({
            "status": "failed", "gpu_hours": f"{(time.perf_counter() - fit_started) / 3600.0:.6f}",
            "ended_utc": datetime.now(timezone.utc).isoformat(), "error": repr(exc),
        })
        _record_experiment(run_row)
        raise
    fit_wall_hours = (time.perf_counter() - fit_started) / 3600.0

    metrics = {k: float(v.detach().cpu()) for k, v in trainer.callback_metrics.items()
               if isinstance(v, torch.Tensor) and v.numel() == 1}
    epoch_seconds = timing_callback.epoch_seconds
    checkpoints = sorted(Path(config.SAVE_DIR).glob("*.ckpt"), key=lambda path: path.stat().st_mtime)
    checkpoint_path = str(checkpoints[-1].resolve()) if checkpoints else ""
    run_row.update({
        "status": "completed", "metrics": json.dumps(metrics, sort_keys=True),
        "epoch_seconds": repr(epoch_seconds),
        "gpu_hours": f"{fit_wall_hours:.6f}",
        "ended_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": checkpoint_path,
    })
    _record_experiment(run_row)
    if checkpoint_path:
        print(f"Final checkpoint: {checkpoint_path}")
    ACTIVE_RUN_ROW = None

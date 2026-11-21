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
    if (config.RESAMPLE_MODE != "none" or config.RESAMPLE_SOURCES or config.INJECT_FP_NODES or config.CURVED_EVIDENCE or config.NMS_GT_TRAINING_NODES) and not (
        config.get("ROAD_PLUS", False) or config.get("TOPONET_VERSION", "") == "road_plus"
    ):
        raise ValueError("resampling, false-positive injection, and curved evidence require ROAD_PLUS config")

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

    train_loader = DataLoader(
        train_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.DATA_WORKER_NUM,
        pin_memory=True,
        collate_fn=graph_collate_fn,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.DATA_WORKER_NUM,
        pin_memory=True,
        collate_fn=graph_collate_fn,
    )

    save_dir = config.get('SAVE_DIR', None)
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

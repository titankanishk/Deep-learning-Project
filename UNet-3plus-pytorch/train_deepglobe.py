"""
train_deepglobe.py
==================
Training script for UNet3Plus on the DeepGlobe Road Extraction dataset.

Usage:
    python train_deepglobe.py --cfg config/deepglobe.yaml
    python train_deepglobe.py --cfg config/deepglobe.yaml --data_dir /abs/path/to/deep_globe
    python train_deepglobe.py --cfg config/deepglobe.yaml --resume runs/u3p_deepglobe_road/best.pth
"""

import argparse
import math
import os
import os.path as osp
import random

import numpy as np
import torch
from torch.cuda import amp
from torch.optim import AdamW, Adam, SGD
from torch.optim import lr_scheduler
from tqdm import tqdm

from model import build_unet3plus
from datasets.deepglobe import build_deepglobe_loaders
from config.config import cfg
from utils.loss import build_u3p_loss
from utils.logger import AverageMeter, SummaryLogger
from utils.metrics import StreamSegMetrics


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

import sys

if not torch.cuda.is_available():
    print('No CUDA GPU detected – aborting training.')
    sys.exit(1)

def one_cycle(y1=0.0, y2=1.0, steps=100):
    return lambda x: ((1 - math.cos(x * math.pi / steps)) / 2) * (y2 - y1) + y1


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def save_checkpoint(state, save_dir, filename):
    os.makedirs(save_dir, exist_ok=True)
    path = osp.join(save_dir, filename)
    torch.save(state, path)
    return path


# ──────────────────────────────────────────────────────────────────────────────
# Trainer
# ──────────────────────────────────────────────────────────────────────────────

class Trainer:
    global_iter = 0
    start_epoch = 0
    epoch = 0

    def __init__(self, cfg, model, train_loader, val_loader):
        self.cfg_all = cfg
        self.metrics = StreamSegMetrics(cfg.data.num_classes)
        cfg_t = self.cfg = cfg.train

        self.save_dir = osp.join(cfg_t.logger.log_dir, cfg_t.save_name)
        os.makedirs(self.save_dir, exist_ok=True)

        self.model: torch.nn.Module = model
        self.train_loader = train_loader
        self.val_loader   = val_loader

        self.criterion = build_u3p_loss(cfg_t.loss_type, cfg_t.aux_weight)
        self.scaler    = amp.GradScaler(enabled=cfg_t.device == 'cuda')

        # Optimizer
        if cfg_t.optimizer == 'sgd':
            self.optimizer = SGD(model.parameters(), lr=cfg_t.lr,
                                 weight_decay=cfg_t.weight_decay,
                                 momentum=cfg_t.momentum, nesterov=cfg_t.nesterov)
        elif cfg_t.optimizer == 'adam':
            self.optimizer = Adam(model.parameters(), lr=cfg_t.lr,
                                  weight_decay=cfg_t.weight_decay)
        else:  # adamw (default)
            self.optimizer = AdamW(model.parameters(), lr=cfg_t.lr,
                                   weight_decay=cfg_t.weight_decay)

        # LR scheduler
        if cfg_t.scheduler == 'linear':
            lr_func = lambda x: (1 - x / (cfg_t.epochs - 1)) * (1.0 - cfg_t.lrf) + cfg_t.lrf
        else:  # cyclic
            lr_func = one_cycle(1, cfg_t.lrf, cfg_t.epochs)
        self.lr_func  = lr_func
        self.scheduler = lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_func)

        self.logger = SummaryLogger(self.cfg_all)
        self.model.to(cfg_t.device)

        self.best_miou = 0.0
        self.loss_dict     = {}
        self.val_loss_dict = {}

        if cfg_t.resume:
            self._resume(cfg_t.resume)

    # ------------------------------------------------------------------
    def _resume(self, path):
        print(f'Resuming from {path}')
        saved = torch.load(path, map_location=self.cfg.device)
        self.model.load_state_dict(saved['state_dict'])
        self.optimizer.load_state_dict(saved['optimizer'])
        self.scheduler.load_state_dict(saved['scheduler'])
        self.scheduler.step()
        self.epoch       = saved['epoch'] + 1
        self.start_epoch = saved['epoch'] + 1
        self.global_iter = saved['global_iter']
        self.best_miou   = saved.get('best_miou', 0.0)

    # ------------------------------------------------------------------
    def train(self):
        for epoch in range(self.start_epoch, self.cfg.epochs):
            self.logger.info(f'Epoch {epoch+1}/{self.cfg.epochs}')
            self._train_epoch()
            self._end_epoch()

    # ------------------------------------------------------------------
    def _train_epoch(self):
        self.model.train()
        device = self.cfg.device
        num_batches = len(self.train_loader)
        bs = self.train_loader.batch_size
        accum = self.cfg.accum_steps

        pbar = tqdm(enumerate(self.train_loader), total=num_batches,
                    bar_format='{l_bar}{bar:10}{r_bar}{bar:-10b} '
                               + f'epoch {self.epoch+1}/{self.cfg.epochs}')
        self.optimizer.zero_grad()
        for i, (imgs, masks) in pbar:
            self._warmup(i)
            imgs  = imgs.to(device)
            masks = masks.to(device, dtype=torch.long)
            self.global_iter += bs

            with amp.autocast():
                preds = self.model(imgs)
                loss, batch_loss = self.criterion(preds, masks)

            self._update_loss(self.loss_dict, batch_loss)
            self.scaler.scale(loss).backward()

            if (i + 1) % accum == 0 or i == num_batches - 1:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
        pbar.close()

    # ------------------------------------------------------------------
    def _end_epoch(self):
        self.epoch += 1
        self.scheduler.step()

        if self.epoch % self.cfg.val_interval == 0 or self.epoch == self.cfg.epochs:
            score = self._validate()
            miou  = score.get('Mean IoU', 0.0)
            print(f'\n  Mean IoU: {miou:.4f}  |  Road IoU: {score.get("Class IoU", {}).get(1, 0):.4f}')

            # Save latest
            ckpt = {
                'epoch': self.epoch,
                'global_iter': self.global_iter,
                'state_dict': self.model.state_dict(),
                'optimizer':  self.optimizer.state_dict(),
                'scheduler':  self.scheduler.state_dict(),
                'best_miou':  self.best_miou,
            }
            save_checkpoint(ckpt, self.save_dir, 'last.pth')

            # Save best
            if miou > self.best_miou:
                self.best_miou = miou
                save_checkpoint(ckpt, self.save_dir, 'best.pth')
                print(f'  ✓ New best mIoU: {miou:.4f}  → saved to {self.save_dir}/best.pth')

            self._log_results(score)

    # ------------------------------------------------------------------
    def _validate(self):
        self.metrics.reset()
        self.model.eval()
        device = self.cfg.device
        pbar = tqdm(self.val_loader, total=len(self.val_loader),
                    bar_format='{l_bar}{bar:10}{r_bar}{bar:-10b}')
        with torch.no_grad():
            for batch in pbar:
                if isinstance(batch, (list, tuple)) and len(batch) == 2:
                    imgs, masks = batch[0], batch[1]
                    have_masks = isinstance(masks, torch.Tensor)
                else:
                    imgs, masks = batch, None
                    have_masks = False

                imgs = imgs.to(device)
                if have_masks:
                    masks = masks.to(device, dtype=torch.long)

                out = self.model(imgs)
                pred_dict = out if isinstance(out, dict) else {'final_pred': out}
                preds = pred_dict['final_pred'].detach().max(dim=1)[1].cpu().numpy()
                if have_masks:
                    self.metrics.update(masks.cpu().numpy(), preds)
                    _, loss_dict = self.criterion(pred_dict, masks)
                    self._update_loss(self.val_loss_dict, loss_dict)
                else:
                    # No ground truth – we can still generate predictions for visual inspection
                    pass
        pbar.close()
        return self.metrics.get_results()

    # ------------------------------------------------------------------
    def _warmup(self, ni):
        warmup_iters = max(self.cfg.warmup_iters,
                           len(self.train_loader.dataset) * 3)
        if ni <= warmup_iters:
            xi = [0, warmup_iters]
            for j, x in enumerate(self.optimizer.param_groups):
                x['lr'] = np.interp(ni, xi,
                    [0.1 if j == 2 else 0.0,
                     x['initial_lr'] * self.lr_func(self.epoch)])
                if 'momentum' in x:
                    x['momentum'] = np.interp(ni, xi, [0.8, self.cfg.momentum])

    # ------------------------------------------------------------------
    def _update_loss(self, d, batch):
        if len(d) == 0:
            for k, v in batch.items():
                d[k] = AverageMeter(val=v)
        else:
            for k, v in batch.items():
                d[k].update(v)

    # ------------------------------------------------------------------
    def _log_results(self, score):
        log = {'Train': {}, 'Val': {}}
        for k, v in self.loss_dict.items():
            log['Train'][k] = v.avg
            v.reset()
        log['Train']['lr'] = self.optimizer.param_groups[0]['lr']
        for k, v in self.val_loss_dict.items():
            log['Val'][k] = v.avg
            v.reset()
        for k, v in score.items():
            if k == 'Class IoU':
                continue
            log['Val'][k] = v
        self.logger.summary(log, self.global_iter)


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main(args):
    cfg.merge_from_file(args.cfg)
    if args.data_dir:
        cfg.data.data_dir = args.data_dir
    if args.resume:
        cfg.train.resume = args.resume
    if args.epochs:
        cfg.train.epochs = int(args.epochs)
    if args.batch_size:
        cfg.data.batch_size = int(args.batch_size)
    if args.device:
        cfg.train.device = args.device
    cfg.freeze()
    print(cfg)

    set_seed(cfg.train.seed)

    # Build model (2 classes: background + road)
    model = build_unet3plus(
        num_classes  = cfg.data.num_classes,
        encoder      = cfg.model.encoder,
        skip_ch      = cfg.model.skip_ch,
        aux_losses   = cfg.model.aux_losses,
        use_cgm      = cfg.model.use_cgm,
        pretrained   = cfg.model.pretrained,
        dropout      = cfg.model.dropout,
    )

    # Build data loaders
    train_loader, val_loader = build_deepglobe_loaders(
        data_root   = cfg.data.data_dir,
        crop_size   = cfg.data.crop_size,
        batch_size  = cfg.data.batch_size,
        num_workers = cfg.data.num_workers,
        max_samples = cfg.data.max_training_samples,
    )

    trainer = Trainer(cfg, model, train_loader, val_loader)
    trainer.train()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train UNet3Plus on DeepGlobe Road Extraction')
    parser.add_argument('--cfg',        default='config/deepglobe.yaml', type=str)
    parser.add_argument('--data_dir',   default=None, type=str, help='Override data directory')
    parser.add_argument('--resume',     default=None, type=str, help='Path to checkpoint')
    parser.add_argument('--epochs',     default=None, type=int)
    parser.add_argument('--batch_size', default=None, type=int)
    parser.add_argument('--device',     default=None, type=str, help='cuda | cpu')
    args = parser.parse_args()
    main(args)

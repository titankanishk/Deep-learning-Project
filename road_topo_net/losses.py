"""Topology-preserving and orientation-aware loss functions."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, 3, 1, 1)


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def soft_skeletonize(img: torch.Tensor, iters: int = 5) -> torch.Tensor:
    """Differentiable soft skeletonization (Shit et al., CVPR 2021)."""
    opened = _soft_open(img)
    skel = F.relu(img - opened)
    curr = img
    for _ in range(iters):
        curr = _soft_erode(curr)
        opened = _soft_open(curr)
        delta = F.relu(curr - opened)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class SoftclDiceLoss(nn.Module):
    """Differentiable Centerline Dice loss emphasizing topological road connectivity."""

    def __init__(self, iters: int = 5, smooth: float = 1.0) -> None:
        super().__init__()
        self.iters = iters
        self.smooth = smooth

    def forward(self, road_logits: torch.Tensor, gt_mask: torch.Tensor) -> torch.Tensor:
        pred_prob = torch.sigmoid(road_logits)
        gt = gt_mask.float()

        skel_pred = soft_skeletonize(pred_prob, self.iters)
        skel_gt = soft_skeletonize(gt, self.iters)

        tprec = (torch.sum(skel_pred * gt) + self.smooth) / (torch.sum(skel_pred) + self.smooth)
        tsens = (torch.sum(skel_gt * pred_prob) + self.smooth) / (torch.sum(skel_gt) + self.smooth)
        cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + 1e-6)
        return 1.0 - cl_dice


class OrientationLoss(nn.Module):
    """Angular alignment loss on (cos 2theta, sin 2theta) masked to foreground road pixels."""

    def forward(
        self,
        pred_orient: torch.Tensor,
        gt_orient: torch.Tensor,
        orient_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = (orient_mask > 0.5).float()
        denom = mask.sum().clamp_min(1.0)

        cos_sim = (pred_orient * gt_orient).sum(dim=1, keepdim=True)
        angular_err = (1.0 - cos_sim) * mask
        l1_err = torch.abs(pred_orient - gt_orient).mean(dim=1, keepdim=True) * mask
        return (angular_err.sum() + 0.5 * l1_err.sum()) / denom


class BinaryDiceLoss(nn.Module):
    """Soft Dice loss for binary segmentation logits."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        num = 2.0 * (probs * targets).sum() + self.smooth
        den = probs.sum() + targets.sum() + self.smooth
        return 1.0 - num / den


class BinaryFocalLoss(nn.Module):
    """Focal loss for sparse junction/endpoint keypoint heatmaps."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        loss = alpha_t * ((1.0 - pt) ** self.gamma) * bce
        return loss.mean()


class MultiTaskRoadTopoLoss(nn.Module):
    """Combined multi-task objective with clean component ablation weights."""

    def __init__(
        self,
        w_road: float = 1.0,
        w_cldice: float = 0.5,
        w_kp: float = 0.5,
        w_orient: float = 0.5,
        w_edge: float = 0.5,
        cldice_iters: int = 5,
    ) -> None:
        super().__init__()
        self.w_road = w_road
        self.w_cldice = w_cldice
        self.w_kp = w_kp
        self.w_orient = w_orient
        self.w_edge = w_edge

        self.road_bce = nn.BCEWithLogitsLoss()
        self.road_dice = BinaryDiceLoss()
        self.cldice = SoftclDiceLoss(iters=cldice_iters)
        self.kp_focal = BinaryFocalLoss()
        self.orient_loss = OrientationLoss()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        road_gt = batch["road_mask"]
        kp_gt = batch["keypoint_heatmap"]

        loss_road = 0.5 * self.road_bce(outputs["road_logits"], road_gt) + \
            0.5 * self.road_dice(outputs["road_logits"], road_gt)
        total = self.w_road * loss_road

        logs: dict[str, float] = {"loss_road": float(loss_road.detach().item())}

        if self.w_cldice > 0:
            loss_cl = self.cldice(outputs["road_logits"], road_gt)
            total = total + self.w_cldice * loss_cl
            logs["loss_cldice"] = float(loss_cl.detach().item())

        if self.w_kp > 0:
            loss_kp = self.kp_focal(outputs["keypoint_logits"], kp_gt)
            total = total + self.w_kp * loss_kp
            logs["loss_kp"] = float(loss_kp.detach().item())

        if self.w_orient > 0:
            loss_ori = self.orient_loss(
                outputs["orientation_vec"],
                batch["orientation_vec"],
                batch["orientation_mask"],
            )
            total = total + self.w_orient * loss_ori
            logs["loss_orient"] = float(loss_ori.detach().item())

        if self.w_edge > 0 and "edge_logits" in outputs and "edge_labels" in batch:
            valid = batch["edge_valid"] > 0.5
            if valid.any():
                loss_edge = F.binary_cross_entropy_with_logits(
                    outputs["edge_logits"][valid],
                    batch["edge_labels"][valid],
                )
            else:
                loss_edge = outputs["edge_logits"].sum() * 0.0
            total = total + self.w_edge * loss_edge
            logs["loss_edge"] = float(loss_edge.detach().item())

        logs["loss_total"] = float(total.detach().item())
        return total, logs

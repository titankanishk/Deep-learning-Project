import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs = probs.view(-1)
        targets = targets.view(-1)

        intersection = (probs * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (probs.sum() + targets.sum() + self.smooth)
        return 1.0 - dice

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_factor = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        modulating_factor = torch.pow(1.0 - p_t, self.gamma)
        loss = alpha_factor * modulating_factor * bce
        return loss.mean()

class CompoundBCEWithDiceLoss(nn.Module):
    def __init__(self, pos_weight=2.5, dice_weight=1.0):
        super().__init__()
        self.pos_weight_val = pos_weight
        self.dice_weight = dice_weight
        self.dice_loss = DiceLoss()

    def forward(self, logits, targets):
        pos_weight = torch.tensor([self.pos_weight_val], device=logits.device)
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
        dice = self.dice_loss(logits, targets)
        total = bce + self.dice_weight * dice
        return total, bce.item(), dice.item()

class CompoundFocalWithDiceLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, dice_weight=1.0):
        super().__init__()
        self.focal = FocalLoss(alpha=alpha, gamma=gamma)
        self.dice_loss = DiceLoss()
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        focal = self.focal(logits, targets)
        dice = self.dice_loss(logits, targets)
        total = focal + self.dice_weight * dice
        return total, focal.item(), dice.item()

class RunningThresholdMetrics:
    """
    Streaming running confusion matrix tracker across thresholds.
    Zero RAM memory overhead: accumulates TP, FP, FN counts as scalars without saving tensors.
    """
    def __init__(self, thresholds=None):
        if thresholds is None:
            self.thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
        else:
            self.thresholds = thresholds
        self.reset()

    def reset(self):
        self.tp = {t: 0.0 for t in self.thresholds}
        self.fp = {t: 0.0 for t in self.thresholds}
        self.fn = {t: 0.0 for t in self.thresholds}

    @torch.no_grad()
    def update(self, logits, targets):
        probs = torch.sigmoid(logits).view(-1)
        targets_bool = (targets.view(-1) > 0.5)

        for t in self.thresholds:
            preds_bool = (probs > t)
            self.tp[t] += (preds_bool & targets_bool).sum().item()
            self.fp[t] += (preds_bool & ~targets_bool).sum().item()
            self.fn[t] += (~preds_bool & targets_bool).sum().item()

    def get_best(self):
        best_t = 0.50
        best_iou = -1.0
        results = {}

        for t in self.thresholds:
            tp = self.tp[t]
            fp = self.fp[t]
            fn = self.fn[t]
            union = tp + fp + fn
            iou = (tp + 1e-6) / (union + 1e-6)
            dice = (2.0 * tp + 1e-6) / (2.0 * tp + fp + fn + 1e-6)
            prec = (tp + 1e-6) / (tp + fp + 1e-6)
            rec = (tp + 1e-6) / (tp + fn + 1e-6)

            results[t] = {"iou": iou, "dice": dice, "precision": prec, "recall": rec}
            if iou > best_iou:
                best_iou = iou
                best_t = t

        return best_t, results[best_t], results

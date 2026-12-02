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

class CompoundRoadLoss(nn.Module):
    """
    Combines BCE with Logits (with positive weight for roads) and Dice Loss.
    Essential for satellite road segmentation due to ~98% background vs ~2% road imbalance.
    """
    def __init__(self, bce_weight=1.0, dice_weight=1.0, pos_weight=2.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.pos_weight_val = pos_weight
        self.dice_loss = DiceLoss()

    def forward(self, logits, targets):
        pos_weight = torch.tensor([self.pos_weight_val], device=logits.device)
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
        dice = self.dice_loss(logits, targets)
        return self.bce_weight * bce + self.dice_weight * dice, bce.item(), dice.item()

def calculate_metrics(logits, targets, threshold=0.5):
    """
    Computes IoU (Jaccard), Dice (F1), Precision, and Recall.
    """
    with torch.no_grad():
        preds = (torch.sigmoid(logits) > threshold).float()
        preds = preds.view(-1)
        targets = targets.view(-1)

        intersection = (preds * targets).sum().item()
        total_pred = preds.sum().item()
        total_target = targets.sum().item()
        union = total_pred + total_target - intersection

        iou = (intersection + 1e-6) / (union + 1e-6)
        dice = (2.0 * intersection + 1e-6) / (total_pred + total_target + 1e-6)
        precision = (intersection + 1e-6) / (total_pred + 1e-6)
        recall = (intersection + 1e-6) / (total_target + 1e-6)

    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall
    }


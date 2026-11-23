"""
metrics.py
==========
Stream segmentation metrics for road segmentation evaluation:
  - Confusion Matrix based Overall Accuracy
  - Mean Accuracy
  - Mean IoU (mIoU)
  - Class IoU (Background vs Road)
"""

import numpy as np


class StreamSegMetrics:
    def __init__(self, n_classes=2):
        self.n_classes = n_classes
        self.confusion_matrix = np.zeros((n_classes, n_classes), dtype=np.int64)

    def _fast_hist(self, label_true, label_pred):
        mask = (label_true >= 0) & (label_true < self.n_classes)
        hist = np.bincount(
            self.n_classes * label_true[mask].astype(int) + label_pred[mask],
            minlength=self.n_classes ** 2,
        ).reshape(self.n_classes, self.n_classes)
        return hist

    def update(self, label_trues, label_preds):
        for lt, lp in zip(label_trues, label_preds):
            self.confusion_matrix += self._fast_hist(lt.flatten(), lp.flatten())

    def get_results(self):
        hist = self.confusion_matrix
        total = hist.sum()
        if total == 0:
            return {
                "Overall Acc": 0.0,
                "Mean Acc": 0.0,
                "Mean IoU": 0.0,
                "Class IoU": {0: 0.0, 1: 0.0},
            }

        acc = np.diag(hist).sum() / total
        denom_cls = hist.sum(axis=1)
        acc_cls = np.divide(np.diag(hist), denom_cls, out=np.zeros_like(denom_cls, dtype=float), where=denom_cls != 0)
        mean_acc = np.mean(acc_cls)

        denom_iu = hist.sum(axis=1) + hist.sum(axis=0) - np.diag(hist)
        iu = np.divide(np.diag(hist), denom_iu, out=np.zeros_like(denom_iu, dtype=float), where=denom_iu != 0)
        mean_iu = np.mean(iu)
        cls_iu = dict(zip(range(self.n_classes), iu))

        return {
            "Overall Acc": float(acc),
            "Mean Acc": float(mean_acc),
            "Mean IoU": float(mean_iu),
            "Class IoU": {int(k): float(v) for k, v in cls_iu.items()},
        }

    def reset(self):
        self.confusion_matrix = np.zeros((self.n_classes, self.n_classes), dtype=np.int64)

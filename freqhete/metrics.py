"""Micro-averaged metrics. Rows are ground truth, columns are predictions."""

import numpy as np


def confusion_batch(labels, predictions):
    """One row per image in TN, FP, FN, TP order."""
    if labels.shape != predictions.shape or labels.ndim != 3:
        raise ValueError("Labels and predictions must have matching [B, H, W] shapes")
    if not all(((x == 0) | (x == 1)).all() for x in (labels, predictions)):
        raise ValueError("Expected binary labels and predictions")
    return np.stack(
        [
            np.bincount((2 * gt + pred).reshape(-1).astype(np.int64), minlength=4)
            for gt, pred in zip(labels, predictions)
        ]
    )


def scores(counts):
    """Foreground scores as fractions. An empty denominator gives zero."""
    tn, fp, fn, tp = map(int, counts)
    return {
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "iou": tp / max(tp + fp + fn, 1),
    }

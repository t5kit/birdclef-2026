"""Evaluation metric (FROZEN: this is the yardstick for every score; do not change it).

The competition metric is a macro-averaged ROC-AUC that skips classes with no true
positive labels. Predictions are probabilities per species for each 5-second segment.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def macro_auc_skip_empty(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """y_true, y_pred: (n_segments, n_species).

    Species with no positives (or, degenerately, no negatives) are skipped.
    Returns nan when no species can be scored.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape or y_true.ndim != 2:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    positives = y_true.sum(axis=0)
    keep = (positives > 0) & (positives < len(y_true))
    if not keep.any():
        return float("nan")
    return float(roc_auc_score(y_true[:, keep], y_pred[:, keep], average="macro"))


def per_class_auc(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict[str, float]:
    """AUC per species (only those that can be scored). Useful to find weak species."""
    out = {}
    for j, label in enumerate(labels):
        col = y_true[:, j]
        if 0 < col.sum() < len(col):
            out[label] = float(roc_auc_score(col, y_pred[:, j]))
    return out

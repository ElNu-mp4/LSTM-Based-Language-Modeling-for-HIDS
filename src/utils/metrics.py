"""
src/utils/metrics.py
--------------------
ROC curve, AUC, and false-alarm-rate utilities.
"""

import numpy as np
from sklearn.metrics import roc_curve, auc
from typing import List, Tuple


def compute_roc(
    normal_scores: np.ndarray,
    attack_scores: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute ROC curve and AUC for an anomaly scorer.

    Convention (paper):
        - x-axis: False Alarm Rate (FPR) — normal sequences flagged as attacks
        - y-axis: Detection Rate (TPR)  — attacks correctly flagged

    Parameters
    ----------
    normal_scores : anomaly scores for normal validation sequences
    attack_scores : anomaly scores for attack sequences

    Returns
    -------
    fpr, tpr : arrays for ROC curve
    auc_val  : area under curve in [0, 1]
    """
    y_true   = np.concatenate([np.zeros(len(normal_scores)), np.ones(len(attack_scores))])
    y_scores = np.concatenate([normal_scores, attack_scores])

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    auc_val = auc(fpr, tpr)
    return fpr, tpr, auc_val


def far_at_dr(
    fpr: np.ndarray,
    tpr: np.ndarray,
    target_dr: float = 0.90,
) -> float:
    """
    Compute False Alarm Rate (FAR) at a given Detection Rate (DR).

    Interpolates the ROC curve linearly.

    Parameters
    ----------
    target_dr : desired detection rate (default: 0.90)

    Returns
    -------
    far : false alarm rate at the target detection rate
    """
    # Find the point on the ROC curve closest to target_dr
    idx = np.searchsorted(tpr, target_dr)
    idx = min(idx, len(fpr) - 1)
    return float(fpr[idx])


def summarize(name: str, fpr: np.ndarray, tpr: np.ndarray, auc_val: float) -> None:
    """Print a summary table row."""
    far_90  = far_at_dr(fpr, tpr, 0.90)
    far_100 = far_at_dr(fpr, tpr, 1.00)
    print(f"  {name:<25} | AUC={auc_val:.3f} | FAR@90%DR={far_90:.3f} | FAR@100%DR={far_100:.3f}")

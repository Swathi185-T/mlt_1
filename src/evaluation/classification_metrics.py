"""Classification evaluation metrics, PR/ROC curves, and threshold optimization."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classification(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | list[list[int]]]:
    """Compute Accuracy, Precision, Recall, F1, F2, ROC-AUC, PR-AUC, and confusion matrix."""
    y_t = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    y_hat = (p >= threshold).astype(int)

    cm = confusion_matrix(y_t, y_hat, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    try:
        roc_auc = float(roc_auc_score(y_t, p))
    except ValueError:
        roc_auc = float("nan")
    try:
        pr_auc = float(average_precision_score(y_t, p))
    except ValueError:
        pr_auc = float("nan")

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_t, y_hat)),
        "precision": float(precision_score(y_t, y_hat, zero_division=0)),
        "recall": float(recall_score(y_t, y_hat, zero_division=0)),
        "f1": float(f1_score(y_t, y_hat, zero_division=0)),
        "f2": float(fbeta_score(y_t, y_hat, beta=2.0, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "confusion_matrix": cm.tolist(),
    }


def sweep_classification_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_thresh: float = 0.10,
    max_thresh: float = 0.90,
    step: float = 0.05,
    min_target_recall: float = 0.85,
) -> tuple[float, list[dict[str, float | list[list[int]]]]]:
    """Evaluate thresholds across [min_thresh, max_thresh] and select best trade-off.

    Prioritizes thresholds achieving recall >= min_target_recall with highest F2-score
    (falling back to maximum F2-score overall if none meet min_target_recall).
    """
    thresholds = np.round(np.arange(min_thresh, max_thresh + 1e-9, step), 4)
    records = [evaluate_classification(y_true, y_prob, float(th)) for th in thresholds]

    eligible = [r for r in records if r["recall"] >= min_target_recall]
    if eligible:
        best = max(eligible, key=lambda r: (float(r["f2"]), float(r["f1"])))
    else:
        best = max(records, key=lambda r: (float(r["f2"]), float(r["recall"])))
    return float(best["threshold"]), records

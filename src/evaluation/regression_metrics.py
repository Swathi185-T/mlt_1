"""Regression evaluation metrics including RMSE, MAE, R2, and NASA score."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.evaluation.nasa_score import compute_nasa_score


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clip_non_negative: bool = True,
) -> dict[str, float]:
    """Compute standard regression metrics and official NASA asymmetric score."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    if clip_non_negative:
        y_p = np.clip(y_p, 0.0, None)

    rmse = float(root_mean_squared_error(y_t, y_p))
    mae = float(mean_absolute_error(y_t, y_p))
    r2 = float(r2_score(y_t, y_p))
    nasa = compute_nasa_score(y_t, y_p)
    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "nasa_score_total": nasa["nasa_score_total"],
        "nasa_score_mean": nasa["nasa_score_mean"],
    }

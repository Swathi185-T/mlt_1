"""Official NASA PHM08 / C-MAPSS asymmetric scoring function."""

from __future__ import annotations

import numpy as np


def compute_nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute the official NASA asymmetric RUL scoring function.

    Error convention:
        d = predicted_RUL - actual_RUL

    Penalty:
        If d < 0 (early prediction):  score_i = exp(-d / 13) - 1
        If d >= 0 (late prediction):  score_i = exp(d / 10) - 1

    Lower total score is better.
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    d = y_p - y_t

    scores = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    total = float(np.sum(scores))
    mean = float(np.mean(scores))
    return {
        "nasa_score_total": total,
        "nasa_score_mean": mean,
        "early_predictions_count": int(np.sum(d < 0)),
        "late_predictions_count": int(np.sum(d >= 0)),
    }

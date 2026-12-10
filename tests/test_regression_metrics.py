"""Unit tests for regression evaluation metrics."""

from __future__ import annotations

import numpy as np

from src.evaluation.regression_metrics import evaluate_regression


def test_regression_metrics_exact_and_clipping() -> None:
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([10.0, 20.0, 30.0])
    res = evaluate_regression(y_true, y_pred)
    assert np.isclose(res["rmse"], 0.0)
    assert np.isclose(res["mae"], 0.0)
    assert np.isclose(res["r2"], 1.0)
    assert np.isclose(res["nasa_score_total"], 0.0)

    # Negative predictions clipped to 0 when clip_non_negative=True
    res_clipped = evaluate_regression(np.array([0.0, 10.0]), np.array([-5.0, 10.0]), clip_non_negative=True)
    assert np.isclose(res_clipped["mae"], 0.0)

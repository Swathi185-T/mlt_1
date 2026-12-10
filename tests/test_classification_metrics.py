"""Unit tests for classification evaluation metrics and threshold sweeping."""

from __future__ import annotations

import numpy as np

from src.evaluation.classification_metrics import (
    evaluate_classification,
    sweep_classification_thresholds,
)


def test_classification_metrics_and_threshold_sweep() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.4, 0.35, 0.6, 0.8, 0.9])

    res_05 = evaluate_classification(y_true, y_prob, threshold=0.5)
    assert res_05["tp"] == 3
    assert res_05["fn"] == 1
    assert res_05["fp"] == 0
    assert res_05["tn"] == 4
    assert np.isclose(res_05["recall"], 0.75)

    best_th, records = sweep_classification_thresholds(
        y_true, y_prob, min_thresh=0.2, max_thresh=0.8, step=0.1, min_target_recall=0.95
    )
    assert best_th <= 0.35
    assert len(records) > 0

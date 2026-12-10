"""Unit tests for the official NASA asymmetric RUL scoring function."""

from __future__ import annotations

import numpy as np

from src.evaluation.nasa_score import compute_nasa_score


def test_nasa_score_exact_and_asymmetric() -> None:
    # Exact prediction -> score 0
    exact = compute_nasa_score(np.array([50.0, 20.0]), np.array([50.0, 20.0]))
    assert np.isclose(exact["nasa_score_total"], 0.0)

    # Error magnitude 10:
    # Early prediction (d = -10): exp(10/13) - 1
    # Late prediction  (d = +10): exp(10/10) - 1
    early = compute_nasa_score(np.array([50.0]), np.array([40.0]))["nasa_score_total"]
    late = compute_nasa_score(np.array([50.0]), np.array([60.0]))["nasa_score_total"]

    assert np.isclose(early, np.exp(10.0 / 13.0) - 1.0)
    assert np.isclose(late, np.exp(10.0 / 10.0) - 1.0)
    assert late > early  # Late prediction must be penalized more heavily

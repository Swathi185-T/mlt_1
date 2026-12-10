"""Unit tests for model artifact loading, prediction pipeline, and health-status rules."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.load_data import load_fd002_raw
from src.models.predict import TurbofanPredictor, classify_health_status
from src.utils.paths import get_project_root, load_configs, resolve_path


def test_health_status_rules() -> None:
    assert classify_health_status(81.0) == "Healthy"
    assert classify_health_status(80.0) == "Warning"
    assert classify_health_status(30.0) == "Warning"
    assert classify_health_status(29.9) == "Critical"


def test_prediction_pipeline_partial_history_consistency() -> None:
    root = get_project_root()
    cfg = load_configs(root)["main"]
    models_dir = resolve_path(cfg["paths"]["models_dir"], root)
    if not (models_dir / "regression" / "ridge.joblib").exists():
        pytest.skip("Trained model artifacts not generated yet.")

    _, test_df, _ = load_fd002_raw(cfg)
    unit_id = int(test_df["unit_id"].min())
    unit_df = test_df[test_df["unit_id"] == unit_id].sort_values("cycle")
    half_cycle = int(unit_df["cycle"].median())

    predictor = TurbofanPredictor(root=root)
    full_pred = predictor.predict_engine_trajectory(unit_df)
    part_pred = predictor.predict_engine_trajectory(unit_df[unit_df["cycle"] <= half_cycle])

    assert len(full_pred) == len(unit_df)
    assert len(part_pred) == half_cycle
    # Causal consistency: predictions up to half_cycle must match exactly
    assert (part_pred["predicted_rul"].round(6).to_numpy() == full_pred.iloc[:half_cycle]["predicted_rul"].round(6).to_numpy()).all()

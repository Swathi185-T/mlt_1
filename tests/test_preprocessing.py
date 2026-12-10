"""Unit tests for sensor filtering, operating-condition grouping, and regime normalization."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing.preprocessing_pipeline import FD002Preprocessor


def test_preprocessor_fit_transform_no_leakage() -> None:
    rng = np.random.default_rng(42)
    train_df = pd.DataFrame(
        {
            "unit_id": [1] * 60 + [2] * 60,
            "cycle": list(range(1, 61)) + list(range(1, 61)),
            "setting_1": ([0.0] * 30 + [42.0] * 30) * 2,
            "setting_2": ([0.0] * 30 + [0.84] * 30) * 2,
            "setting_3": ([100.0] * 30 + [100.0] * 30) * 2,
            "sensor_1": np.ones(120) * 518.67,  # constant -> should be removed
            "sensor_2": np.concatenate(
                [
                    600.0 + rng.normal(0, 1.0, 30),
                    500.0 + rng.normal(0, 1.0, 30),
                    600.0 + rng.normal(0, 1.0, 30),
                    500.0 + rng.normal(0, 1.0, 30),
                ]
            ),
        }
    )
    # Test set with shifted mean to confirm test statistics do NOT affect training scaler
    test_df = train_df.copy()
    test_df["sensor_2"] = test_df["sensor_2"] + 50.0

    prep = FD002Preprocessor(
        sensor_columns=["sensor_1", "sensor_2"],
        scaler_type="standard",
        min_regime_samples=10,
    )
    train_out = prep.fit_transform(train_df)
    test_out = prep.transform(test_df)

    assert "sensor_1" in prep.removed_sensors_
    assert "sensor_1" not in train_out.columns
    assert prep.retained_sensors_ == ["sensor_2"]
    assert set(train_out["operating_condition"].unique()) == {0, 1}
    # Train normalized mean per regime should be ~0, while test mean should be strongly positive (> 10)
    assert abs(train_out["sensor_2"].mean()) < 1e-10
    assert test_out["sensor_2"].mean() > 10.0

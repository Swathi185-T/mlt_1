"""Unit tests for causal rolling, lag, slope, and delta feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.feature_pipeline import FD002FeatureEngineer


def _make_sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unit_id": [1] * 10 + [2] * 8,
            "cycle": list(range(1, 11)) + list(range(1, 9)),
            "operating_condition": [0] * 10 + [1] * 8,
            "sensor_a": np.arange(1.0, 11.0).tolist() + (np.arange(1.0, 9.0) * 2.0).tolist(),
        }
    )


def test_rolling_lag_slope_delta_exact_values() -> None:
    df = _make_sample_df()
    fe = FD002FeatureEngineer(
        sensor_columns=["sensor_a"],
        rolling_windows=[5],
        lag_steps=[1, 2],
        delta_steps=[1],
    )
    out = fe.transform(df)

    u1 = out[out["unit_id"] == 1].reset_index(drop=True)
    # Cycle 1: sensor_a=1 -> roll_mean=1, roll_std=0, slope=0, lag_1=1, delta_1=0
    assert u1.loc[0, "sensor_a_roll_mean_5"] == 1.0
    assert u1.loc[0, "sensor_a_roll_std_5"] == 0.0
    assert u1.loc[0, "sensor_a_roll_slope_5"] == 0.0
    assert u1.loc[0, "sensor_a_lag_1"] == 1.0
    assert u1.loc[0, "sensor_a_delta_1"] == 0.0

    # Linear sequence y = t + 1 -> slope must be exact 1.0 for cycles >= 2
    assert np.allclose(u1.loc[1:, "sensor_a_roll_slope_5"], 1.0)
    # Cycle 6 (index 5): mean of [2, 3, 4, 5, 6] = 4.0
    assert np.isclose(u1.loc[5, "sensor_a_roll_mean_5"], 4.0)
    assert u1.loc[5, "sensor_a_lag_2"] == 4.0
    assert u1.loc[5, "sensor_a_delta_1"] == 1.0

    # Engine 2 has slope 2.0 and must NOT mix with Engine 1
    u2 = out[out["unit_id"] == 2].reset_index(drop=True)
    assert u2.loc[0, "sensor_a_lag_1"] == 2.0
    assert u2.loc[0, "sensor_a_delta_1"] == 0.0
    assert np.allclose(u2.loc[1:, "sensor_a_roll_slope_5"], 2.0)


def test_strict_causality_on_partial_history() -> None:
    """Predictions at cycle t must be identical whether future cycles exist or not."""
    df = _make_sample_df()
    fe = FD002FeatureEngineer(
        sensor_columns=["sensor_a"],
        rolling_windows=[5, 10],
        lag_steps=[1, 2, 3, 5],
        delta_steps=[1, 5],
    )
    full_out = fe.transform(df)
    partial_df = df[(df["unit_id"] == 1) & (df["cycle"] <= 6)].copy()
    partial_out = fe.transform(partial_df)

    full_u1 = full_out[(full_out["unit_id"] == 1) & (full_out["cycle"] <= 6)].reset_index(drop=True)
    for col in fe.feature_columns_:
        assert np.allclose(full_u1[col].to_numpy(), partial_out[col].to_numpy())

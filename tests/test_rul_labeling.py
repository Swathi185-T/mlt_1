"""Unit tests for RUL calculation, capping, and test-set RUL reconstruction."""

from __future__ import annotations

import pandas as pd

from src.preprocessing.rul_labeling import add_test_rul_labels, add_training_rul_labels


def test_training_rul_and_capping() -> None:
    df = pd.DataFrame(
        {
            "unit_id": [1, 1, 1, 2, 2],
            "cycle": [1, 20, 200, 1, 150],
            "sensor_1": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )
    out = add_training_rul_labels(df, rul_cap=125, failure_horizon=30)
    # Unit 1 max_cycle = 200 -> RUL = [199, 180, 0], capped = [125, 125, 0]
    assert out.loc[0, "RUL"] == 199
    assert out.loc[0, "RUL_capped"] == 125
    assert out.loc[1, "RUL"] == 180
    assert out.loc[1, "RUL_capped"] == 125
    assert out.loc[2, "RUL"] == 0
    assert out.loc[2, "RUL_capped"] == 0
    assert out.loc[2, "failure_within_30_cycles"] == 1
    assert out.loc[1, "failure_within_30_cycles"] == 0


def test_test_rul_reconstruction_not_assuming_failure_at_last_cycle() -> None:
    test_df = pd.DataFrame(
        {
            "unit_id": [1, 1, 1, 2, 2],
            "cycle": [1, 10, 50, 1, 40],
            "sensor_1": [1.0, 1.1, 1.2, 2.0, 2.1],
        }
    )
    rul_df = pd.DataFrame({"unit_id": [1, 2], "RUL_at_last_cycle": [100, 25]})
    out = add_test_rul_labels(test_df, rul_df, rul_cap=125, failure_horizon=30)

    # Unit 1: last=50, final RUL=100 -> cycle 1 has 100+49=149 (capped 125), cycle 50 has 100
    u1 = out[out["unit_id"] == 1].reset_index(drop=True)
    assert u1["RUL"].tolist() == [149, 140, 100]
    assert u1["RUL_capped"].tolist() == [125, 125, 100]
    assert u1["failure_within_30_cycles"].tolist() == [0, 0, 0]

    # Unit 2: last=40, final RUL=25 -> cycle 1 has 25+39=64, cycle 40 has 25 (failure_within_30=1)
    u2 = out[out["unit_id"] == 2].reset_index(drop=True)
    assert u2["RUL"].tolist() == [64, 25]
    assert u2["failure_within_30_cycles"].tolist() == [0, 1]

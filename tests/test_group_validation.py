"""Unit tests for engine-wise GroupKFold validation and leakage prevention."""

from __future__ import annotations

import pandas as pd
import pytest

from src.validation.group_split import build_fold_assignment_table, create_group_kfold_splits
from src.validation.leakage_checks import (
    assert_no_engine_overlap,
    assert_no_target_leakage_in_features,
)


def test_group_kfold_no_engine_overlap() -> None:
    df = pd.DataFrame(
        {
            "unit_id": [u for u in range(1, 21) for _ in range(5)],
            "cycle": [c for _ in range(1, 21) for c in range(1, 6)],
            "x": list(range(100)),
        }
    )
    splits = create_group_kfold_splits(df, n_splits=5, group_col="unit_id")
    assert len(splits) == 5

    for tr_idx, va_idx in splits:
        assert_no_engine_overlap(df.iloc[tr_idx], df.iloc[va_idx])

    table = build_fold_assignment_table(df, splits)
    assert len(table) == 20
    assert table["fold"].nunique() == 5


def test_target_leakage_assertion() -> None:
    with pytest.raises(AssertionError):
        assert_no_target_leakage_in_features(["sensor_2", "RUL_capped"])
    assert_no_target_leakage_in_features(["sensor_2", "sensor_2_roll_mean_5"])

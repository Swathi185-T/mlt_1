"""Automated leakage detection utilities."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

FORBIDDEN_TARGET_COLUMNS = {"RUL", "RUL_capped", "failure_within_30_cycles", "unit_id", "cycle"}


def assert_no_engine_overlap(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    group_col: str = "unit_id",
) -> None:
    """Verify train and validation DataFrames share zero engines."""
    train_units = set(train_df[group_col].unique().tolist())
    val_units = set(val_df[group_col].unique().tolist())
    overlap = train_units.intersection(val_units)
    if overlap:
        raise AssertionError(f"Data leakage: engines {sorted(overlap)} appear in both train and validation.")


def assert_no_target_leakage_in_features(feature_columns: Sequence[str]) -> None:
    """Verify no target or identifier columns leaked into the model feature matrix."""
    leaked = [c for c in feature_columns if c in FORBIDDEN_TARGET_COLUMNS]
    if leaked:
        raise AssertionError(f"Target/ID columns leaked into feature list: {leaked}")


def assert_causal_feature_equivalence(
    full_features_df: pd.DataFrame,
    partial_features_df: pd.DataFrame,
    feature_columns: Sequence[str],
    unit_id: int,
    max_cycle: int,
) -> None:
    """Verify features at cycles <= max_cycle do not depend on future cycles > max_cycle."""
    sub_full = (
        full_features_df[(full_features_df["unit_id"] == unit_id) & (full_features_df["cycle"] <= max_cycle)]
        .sort_values("cycle")
        .reset_index(drop=True)
    )
    sub_part = (
        partial_features_df[(partial_features_df["unit_id"] == unit_id) & (partial_features_df["cycle"] <= max_cycle)]
        .sort_values("cycle")
        .reset_index(drop=True)
    )
    if len(sub_full) != len(sub_part):
        raise AssertionError("Row count mismatch in causal equivalence check.")
    for col in feature_columns:
        if not np.allclose(sub_full[col].to_numpy(dtype=float), sub_part[col].to_numpy(dtype=float), atol=1e-10):
            raise AssertionError(f"Future leakage detected in feature '{col}' for unit {unit_id} at cycle <= {max_cycle}.")

"""Engine-wise GroupKFold splitting to guarantee zero engine overlap across train and validation."""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def create_group_kfold_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    group_col: str = "unit_id",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate deterministic GroupKFold (train_idx, val_idx) splits grouped by engine unit_id."""
    gkf = GroupKFold(n_splits=n_splits)
    groups = df[group_col].to_numpy()
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for train_idx, val_idx in gkf.split(df, groups=groups):
        train_units = set(df.iloc[train_idx][group_col].unique().tolist())
        val_units = set(df.iloc[val_idx][group_col].unique().tolist())
        overlap = train_units.intersection(val_units)
        if overlap:
            raise AssertionError(f"Engine overlap detected between train and val: {overlap}")
        splits.append((train_idx, val_idx))
    return splits


def build_fold_assignment_table(
    df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    group_col: str = "unit_id",
) -> pd.DataFrame:
    """Create a per-engine fold assignment table for reproducibility."""
    records = []
    for fold_idx, (_, val_idx) in enumerate(splits):
        val_units = sorted(df.iloc[val_idx][group_col].unique().tolist())
        for uid in val_units:
            records.append({group_col: int(uid), "fold": int(fold_idx)})
    return pd.DataFrame(records).sort_values(group_col).reset_index(drop=True)

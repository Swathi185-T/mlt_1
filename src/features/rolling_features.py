"""Causal rolling mean and rolling standard deviation features per engine."""

from __future__ import annotations

import pandas as pd


def add_rolling_stats_features(
    df: pd.DataFrame,
    sensor_columns: list[str],
    windows: list[int],
    include_mean: bool = True,
    include_std: bool = True,
    unit_col: str = "unit_id",
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Compute strictly causal rolling mean and rolling std within each engine.

    Uses min_periods=1 so initial cycles do not produce missing values and never
    uses centered windows or future sensor readings.
    """
    new_cols: dict[str, pd.Series] = {}
    metadata: list[dict[str, str]] = []
    grouped = df.groupby(unit_col, sort=False)

    for w in windows:
        if include_mean:
            roll_mean = grouped[sensor_columns].rolling(window=w, min_periods=1).mean().reset_index(level=0, drop=True)
            for col in sensor_columns:
                fname = f"{col}_roll_mean_{w}"
                new_cols[fname] = roll_mean[col]
                metadata.append(
                    {
                        "feature": fname,
                        "sensor": col,
                        "family": "rolling_mean",
                        "window": str(w),
                        "description": f"Causal {w}-cycle rolling mean of {col}",
                    }
                )
        if include_std:
            roll_std = (
                grouped[sensor_columns]
                .rolling(window=w, min_periods=1)
                .std(ddof=0)
                .reset_index(level=0, drop=True)
                .fillna(0.0)
            )
            for col in sensor_columns:
                fname = f"{col}_roll_std_{w}"
                new_cols[fname] = roll_std[col]
                metadata.append(
                    {
                        "feature": fname,
                        "sensor": col,
                        "family": "rolling_std",
                        "window": str(w),
                        "description": f"Causal {w}-cycle rolling std of {col}",
                    }
                )

    out = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return out, metadata

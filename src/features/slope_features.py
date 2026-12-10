"""Causal rolling linear-slope features computed via exact vectorized OLS per engine."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_rolling_slope_features(
    df: pd.DataFrame,
    sensor_columns: list[str],
    windows: list[int],
    unit_col: str = "unit_id",
    cycle_col: str = "cycle",
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Compute strictly causal OLS rate-of-change (slope) over rolling windows per engine.

    For each engine, t is zero-indexed from its first cycle (cycle - first_cycle),
    and slope is computed over the trailing window [max(0, i-w+1) .. i] with:
        slope = (sum(t*y) - sum(t)*sum(y)/n) / (sum(t^2) - sum(t)^2/n)
    Returns 0.0 when fewer than 2 observations exist in the window.
    """
    t_series = df[cycle_col] - df.groupby(unit_col, sort=False)[cycle_col].transform("min")
    t_df = pd.DataFrame({"t": t_series.astype(float), "t2": (t_series.astype(float) ** 2)}, index=df.index)
    t_df[unit_col] = df[unit_col]

    grouped_t = t_df.groupby(unit_col, sort=False)
    grouped_y = df.groupby(unit_col, sort=False)[sensor_columns]

    new_cols: dict[str, pd.Series] = {}
    metadata: list[dict[str, str]] = []

    for w in windows:
        n = grouped_t["t"].rolling(window=w, min_periods=1).count().reset_index(level=0, drop=True)
        sum_t = grouped_t["t"].rolling(window=w, min_periods=1).sum().reset_index(level=0, drop=True)
        sum_t2 = grouped_t["t2"].rolling(window=w, min_periods=1).sum().reset_index(level=0, drop=True)
        denom = sum_t2 - (sum_t ** 2) / n

        sum_y = grouped_y.rolling(window=w, min_periods=1).sum().reset_index(level=0, drop=True)

        ty_df = df[sensor_columns].multiply(t_df["t"], axis=0)
        ty_df[unit_col] = df[unit_col]
        sum_ty = ty_df.groupby(unit_col, sort=False)[sensor_columns].rolling(window=w, min_periods=1).sum().reset_index(level=0, drop=True)

        valid_mask = (n >= 2) & (denom > 1e-12)

        for col in sensor_columns:
            num = sum_ty[col] - (sum_t * sum_y[col]) / n
            slope = np.where(valid_mask, num / denom, 0.0)
            fname = f"{col}_roll_slope_{w}"
            new_cols[fname] = pd.Series(slope, index=df.index)
            metadata.append(
                {
                    "feature": fname,
                    "sensor": col,
                    "family": "rolling_slope",
                    "window": str(w),
                    "description": f"Causal {w}-cycle OLS slope of {col}",
                }
            )

    out = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return out, metadata

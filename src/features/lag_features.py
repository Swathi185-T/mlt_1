"""Causal lag features per engine."""

from __future__ import annotations

import pandas as pd


def add_lag_features(
    df: pd.DataFrame,
    sensor_columns: list[str],
    lags: list[int],
    unit_col: str = "unit_id",
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Generate causal lag features per engine.

    For cycles earlier than the lag horizon (cycle <= lag), values are clamped
    to that engine's first observed cycle (s.iloc[0]), guaranteeing zero future leakage
    and identical results on partial engine histories.
    """
    new_cols: dict[str, pd.Series] = {}
    metadata: list[dict[str, str]] = []
    grouped = df.groupby(unit_col, sort=False)

    first_vals = grouped[sensor_columns].transform("first")

    for k in lags:
        shifted = grouped[sensor_columns].shift(k)
        filled = shifted.fillna(first_vals)
        for col in sensor_columns:
            fname = f"{col}_lag_{k}"
            new_cols[fname] = filled[col]
            metadata.append(
                {
                    "feature": fname,
                    "sensor": col,
                    "family": "lag",
                    "window": str(k),
                    "description": f"Causal lag-{k} reading of {col}",
                }
            )

    out = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return out, metadata

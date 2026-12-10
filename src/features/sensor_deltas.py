"""Causal sensor delta (rate-of-change difference) features per engine."""

from __future__ import annotations

import pandas as pd


def add_sensor_delta_features(
    df: pd.DataFrame,
    sensor_columns: list[str],
    delta_steps: list[int],
    unit_col: str = "unit_id",
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Compute change between current sensor value and causal lag-k value per engine."""
    new_cols: dict[str, pd.Series] = {}
    metadata: list[dict[str, str]] = []
    grouped = df.groupby(unit_col, sort=False)
    first_vals = grouped[sensor_columns].transform("first")

    for k in delta_steps:
        lagged = grouped[sensor_columns].shift(k).fillna(first_vals)
        deltas = df[sensor_columns] - lagged
        for col in sensor_columns:
            fname = f"{col}_delta_{k}"
            new_cols[fname] = deltas[col]
            metadata.append(
                {
                    "feature": fname,
                    "sensor": col,
                    "family": "delta",
                    "window": str(k),
                    "description": f"Change in {col} relative to {k} cycles earlier",
                }
            )

    out = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return out, metadata

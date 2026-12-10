"""Unified causal feature engineering pipeline for training, evaluation, and dashboard inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.features.lag_features import add_lag_features
from src.features.rolling_features import add_rolling_stats_features
from src.features.sensor_deltas import add_sensor_delta_features
from src.features.slope_features import add_rolling_slope_features


@dataclass
class FD002FeatureEngineer:
    """Stateless, strictly causal time-series feature generator for FD002 engines."""

    sensor_columns: list[str]
    rolling_windows: list[int] = field(default_factory=lambda: [5, 10, 30])
    lag_steps: list[int] = field(default_factory=lambda: [1, 2, 3, 5])
    delta_steps: list[int] = field(default_factory=lambda: [1, 5])
    include_rolling_mean: bool = True
    include_rolling_std: bool = True
    include_rolling_slope: bool = True
    include_lags: bool = True
    include_deltas: bool = True
    include_operating_condition: bool = True

    feature_dictionary_: list[dict[str, str]] = field(default_factory=list)
    feature_columns_: list[str] = field(default_factory=list)

    @classmethod
    def from_config(cls, sensor_columns: list[str], feature_cfg: dict[str, Any]) -> "FD002FeatureEngineer":
        fe_cfg = feature_cfg["feature_engineering"]
        return cls(
            sensor_columns=list(sensor_columns),
            rolling_windows=list(fe_cfg["rolling_windows"]),
            lag_steps=list(fe_cfg["lag_steps"]),
            delta_steps=list(fe_cfg["delta_steps"]),
            include_rolling_mean=bool(fe_cfg["include_rolling_mean"]),
            include_rolling_std=bool(fe_cfg["include_rolling_std"]),
            include_rolling_slope=bool(fe_cfg["include_rolling_slope"]),
            include_lags=bool(fe_cfg["include_lags"]),
            include_deltas=bool(fe_cfg["include_deltas"]),
        )

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sort by unit_id and cycle, then generate all causal historical features."""
        work = df.sort_values(["unit_id", "cycle"], kind="mergesort").reset_index(drop=True)
        dictionary: list[dict[str, str]] = []

        for col in self.sensor_columns:
            dictionary.append(
                {
                    "feature": col,
                    "sensor": col,
                    "family": "raw_sensor",
                    "window": "1",
                    "description": f"Operating-condition-normalized {col}",
                }
            )

        if self.include_operating_condition and "operating_condition" in work.columns:
            dictionary.append(
                {
                    "feature": "operating_condition",
                    "sensor": "settings",
                    "family": "operating_condition",
                    "window": "1",
                    "description": "Identified operating condition regime ID",
                }
            )

        if self.include_rolling_mean or self.include_rolling_std:
            work, meta = add_rolling_stats_features(
                work,
                self.sensor_columns,
                self.rolling_windows,
                include_mean=self.include_rolling_mean,
                include_std=self.include_rolling_std,
            )
            dictionary.extend(meta)

        if self.include_rolling_slope:
            work, meta = add_rolling_slope_features(work, self.sensor_columns, self.rolling_windows)
            dictionary.extend(meta)

        if self.include_lags:
            work, meta = add_lag_features(work, self.sensor_columns, self.lag_steps)
            dictionary.extend(meta)

        if self.include_deltas:
            work, meta = add_sensor_delta_features(work, self.sensor_columns, self.delta_steps)
            dictionary.extend(meta)

        self.feature_dictionary_ = dictionary
        self.feature_columns_ = [item["feature"] for item in dictionary]
        return work

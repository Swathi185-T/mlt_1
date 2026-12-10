"""Sensor filtering: detect and remove constant or non-informative sensors on training data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class SensorFilter:
    """Identifies constant and near-constant sensors using training data only.

    Checks both global variance/nunique and within-operating-condition variance,
    so sensors that only shift due to operating-regime offsets (and remain constant
    within each regime) are properly diagnosed.
    """

    constant_std_threshold: float = 1e-6
    near_constant_std_threshold: float = 1e-3
    near_constant_unique_count: int = 2
    sensor_columns: list[str] = field(default_factory=list)
    retained_sensors: list[str] = field(default_factory=list)
    removed_sensors: list[str] = field(default_factory=list)
    diagnostics_: dict[str, dict[str, Any]] = field(default_factory=dict)

    def fit(
        self,
        df: pd.DataFrame,
        sensor_columns: list[str],
        regime_col: str | None = None,
    ) -> "SensorFilter":
        self.sensor_columns = list(sensor_columns)
        self.retained_sensors = []
        self.removed_sensors = []
        self.diagnostics_ = {}

        for col in self.sensor_columns:
            series = df[col]
            global_std = float(series.std())
            global_nunique = int(series.nunique())

            within_regime_max_std = global_std
            if regime_col is not None and regime_col in df.columns:
                regime_stds = df.groupby(regime_col)[col].std().fillna(0.0)
                within_regime_max_std = float(regime_stds.max())

            is_constant = global_std <= self.constant_std_threshold or global_nunique <= 1
            is_near_constant_global = global_std <= self.near_constant_std_threshold
            is_constant_within_regime = (
                regime_col is not None
                and regime_col in df.columns
                and within_regime_max_std <= self.constant_std_threshold
            )

            remove_reason = None
            if is_constant:
                remove_reason = "globally_constant"
            elif is_near_constant_global:
                remove_reason = "globally_near_constant"
            elif is_constant_within_regime:
                remove_reason = "constant_within_every_operating_regime"

            self.diagnostics_[col] = {
                "global_std": global_std,
                "global_nunique": global_nunique,
                "within_regime_max_std": within_regime_max_std,
                "retained": remove_reason is None,
                "reason": remove_reason or "informative",
            }

            if remove_reason is not None:
                self.removed_sensors.append(col)
            else:
                self.retained_sensors.append(col)

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        cols_to_drop = [c for c in self.removed_sensors if c in out.columns]
        return out.drop(columns=cols_to_drop)

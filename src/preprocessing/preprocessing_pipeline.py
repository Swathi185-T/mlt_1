"""End-to-end leakage-safe preprocessing pipeline combining regime ID, sensor filtering, and scaling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.preprocessing.normalization import OperatingConditionScaler
from src.preprocessing.operating_conditions import OperatingConditionIdentifier
from src.preprocessing.sensor_filtering import SensorFilter


@dataclass
class FD002Preprocessor:
    """Fit-transform preprocessing pipeline for FD002 sensor trajectories."""

    sensor_columns: list[str]
    scaler_type: str = "standard"
    constant_std_threshold: float = 1e-6
    near_constant_std_threshold: float = 1e-3
    near_constant_unique_count: int = 2
    rounding_decimals: dict[str, int] = field(
        default_factory=lambda: {"setting_1": 0, "setting_2": 2, "setting_3": 0}
    )
    min_regime_samples: int = 50

    regime_identifier: OperatingConditionIdentifier = field(init=False)
    sensor_filter: SensorFilter = field(init=False)
    condition_scaler: OperatingConditionScaler = field(init=False)
    retained_sensors_: list[str] = field(default_factory=list)
    removed_sensors_: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.regime_identifier = OperatingConditionIdentifier(
            rounding_decimals=self.rounding_decimals,
            min_regime_samples=self.min_regime_samples,
        )
        self.sensor_filter = SensorFilter(
            constant_std_threshold=self.constant_std_threshold,
            near_constant_std_threshold=self.near_constant_std_threshold,
            near_constant_unique_count=self.near_constant_unique_count,
        )
        self.condition_scaler = OperatingConditionScaler(scaler_type=self.scaler_type)

    @classmethod
    def from_configs(cls, main_cfg: dict[str, Any], feature_cfg: dict[str, Any], scaler_override: str | None = None) -> "FD002Preprocessor":
        prep_cfg = feature_cfg["preprocessing"]
        op_cfg = prep_cfg["operating_conditions"]
        return cls(
            sensor_columns=list(main_cfg["dataset"]["columns"]["sensors"]),
            scaler_type=scaler_override or prep_cfg["scaler"],
            constant_std_threshold=float(prep_cfg["constant_std_threshold"]),
            near_constant_std_threshold=float(prep_cfg["near_constant_std_threshold"]),
            near_constant_unique_count=int(prep_cfg["near_constant_unique_count"]),
            rounding_decimals=dict(op_cfg["rounding_decimals"]),
            min_regime_samples=int(op_cfg["min_regime_samples"]),
        )

    def fit(self, train_df: pd.DataFrame) -> "FD002Preprocessor":
        df = train_df.copy()
        self.regime_identifier.fit(df)
        df["operating_condition"] = self.regime_identifier.transform(df)

        self.sensor_filter.fit(df, self.sensor_columns, regime_col="operating_condition")
        self.retained_sensors_ = list(self.sensor_filter.retained_sensors)
        self.removed_sensors_ = list(self.sensor_filter.removed_sensors)

        self.condition_scaler.fit(df, self.retained_sensors_)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["operating_condition"] = self.regime_identifier.transform(out)
        out = self.sensor_filter.transform(out)
        out = self.condition_scaler.transform(out)
        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train_df).transform(train_df)

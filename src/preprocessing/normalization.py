"""Operating-condition-conditioned sensor normalization (fit on training data only)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


@dataclass
class OperatingConditionScaler:
    """Fits one scaler per operating condition on training data only.

    Supports 'standard' (StandardScaler) and 'minmax' (MinMaxScaler) to allow
    direct experimental comparison without any data leakage from validation or test sets.
    """

    scaler_type: str = "standard"
    sensor_columns: list[str] = field(default_factory=list)
    regime_col: str = "operating_condition"
    scalers_: dict[int, StandardScaler | MinMaxScaler] = field(default_factory=dict)
    fallback_scaler_: StandardScaler | MinMaxScaler | None = None

    def _make_scaler(self) -> StandardScaler | MinMaxScaler:
        if self.scaler_type == "standard":
            return StandardScaler()
        if self.scaler_type == "minmax":
            return MinMaxScaler()
        raise ValueError(f"Unsupported scaler_type '{self.scaler_type}'. Use 'standard' or 'minmax'.")

    def fit(self, df: pd.DataFrame, sensor_columns: list[str]) -> "OperatingConditionScaler":
        self.sensor_columns = list(sensor_columns)
        self.scalers_ = {}

        if self.regime_col not in df.columns:
            raise ValueError(f"Missing regime column '{self.regime_col}' during scaler fit.")

        self.fallback_scaler_ = self._make_scaler().fit(df[self.sensor_columns].to_numpy(dtype=float))

        for regime_id, grp in df.groupby(self.regime_col):
            scaler = self._make_scaler()
            scaler.fit(grp[self.sensor_columns].to_numpy(dtype=float))
            self.scalers_[int(regime_id)] = scaler
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.fallback_scaler_ is None:
            raise RuntimeError("OperatingConditionScaler must be fitted before transform().")

        out = df.copy()
        values = out[self.sensor_columns].to_numpy(dtype=float)
        scaled = np.empty_like(values, dtype=float)

        regimes = out[self.regime_col].to_numpy()
        for regime_id in np.unique(regimes):
            mask = regimes == regime_id
            scaler = self.scalers_.get(int(regime_id), self.fallback_scaler_)
            scaled[mask] = scaler.transform(values[mask])

        out[self.sensor_columns] = scaled
        return out

"""Operating-condition regime identification without prohibited clustering algorithms."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class OperatingConditionIdentifier:
    """Identify the 6 discrete FD002 operating regimes from operational settings.

    Uses deterministic rounding of (setting_1, setting_2, setting_3) learned from
    training data, with a deterministic nearest-centroid fallback (Euclidean distance
    on standardized setting coordinates) if an unseen test observation falls slightly
    outside exact rounded training keys. Does NOT use K-Means or k-NN.
    """

    rounding_decimals: dict[str, int] = field(
        default_factory=lambda: {"setting_1": 0, "setting_2": 2, "setting_3": 0}
    )
    min_regime_samples: int = 50
    setting_cols: tuple[str, str, str] = ("setting_1", "setting_2", "setting_3")
    regime_map_: dict[tuple[float, float, float], int] = field(default_factory=dict)
    regime_centroids_: dict[int, np.ndarray] = field(default_factory=dict)
    setting_mean_: np.ndarray | None = None
    setting_std_: np.ndarray | None = None
    regime_summary_: list[dict[str, Any]] = field(default_factory=list)

    def _rounded_tuples(self, df: pd.DataFrame) -> list[tuple[float, float, float]]:
        s1 = df[self.setting_cols[0]].round(self.rounding_decimals.get("setting_1", 0)).astype(float)
        s2 = df[self.setting_cols[1]].round(self.rounding_decimals.get("setting_2", 2)).astype(float)
        s3 = df[self.setting_cols[2]].round(self.rounding_decimals.get("setting_3", 0)).astype(float)
        return list(zip(s1.tolist(), s2.tolist(), s3.tolist()))

    def fit(self, df: pd.DataFrame) -> "OperatingConditionIdentifier":
        tuples = self._rounded_tuples(df)
        counts = pd.Series(tuples).value_counts()

        # Keep valid major regimes (merging rare boundary artifacts if any occur)
        valid_keys = sorted([k for k, cnt in counts.items() if cnt >= self.min_regime_samples])
        if not valid_keys:
            valid_keys = sorted(counts.index.tolist())

        self.regime_map_ = {key: idx for idx, key in enumerate(valid_keys)}

        raw_settings = df[list(self.setting_cols)].to_numpy(dtype=float)
        self.setting_mean_ = raw_settings.mean(axis=0)
        self.setting_std_ = np.where(raw_settings.std(axis=0) > 1e-9, raw_settings.std(axis=0), 1.0)

        # Compute centroids of each valid regime
        self.regime_centroids_ = {}
        tuple_series = pd.Series(tuples, index=df.index)
        self.regime_summary_ = []
        for key, regime_id in self.regime_map_.items():
            mask = tuple_series == key
            vals = df.loc[mask, list(self.setting_cols)].to_numpy(dtype=float)
            norm_vals = (vals - self.setting_mean_) / self.setting_std_
            self.regime_centroids_[regime_id] = norm_vals.mean(axis=0)
            self.regime_summary_.append(
                {
                    "regime_id": int(regime_id),
                    "rounded_key": list(key),
                    "train_count": int(mask.sum()),
                    "setting_1_mean": float(vals[:, 0].mean()),
                    "setting_2_mean": float(vals[:, 1].mean()),
                    "setting_3_mean": float(vals[:, 2].mean()),
                }
            )
        return self

    def transform(self, df: pd.DataFrame) -> pd.Series:
        if not self.regime_map_ or self.setting_mean_ is None or self.setting_std_ is None:
            raise RuntimeError("OperatingConditionIdentifier must be fitted before transform().")

        tuples = self._rounded_tuples(df)
        regime_ids = [self.regime_map_.get(t, -1) for t in tuples]
        result = np.array(regime_ids, dtype=int)

        # Fallback to nearest training regime centroid for any boundary-rounded row
        unmatched_mask = result == -1
        if np.any(unmatched_mask):
            centroid_ids = sorted(self.regime_centroids_.keys())
            centroids = np.vstack([self.regime_centroids_[rid] for rid in centroid_ids])
            raw = df.loc[unmatched_mask, list(self.setting_cols)].to_numpy(dtype=float)
            norm_raw = (raw - self.setting_mean_) / self.setting_std_
            dists = np.linalg.norm(norm_raw[:, None, :] - centroids[None, :, :], axis=2)
            nearest_idx = np.argmin(dists, axis=1)
            result[unmatched_mask] = [centroid_ids[i] for i in nearest_idx]

        return pd.Series(result, index=df.index, name="operating_condition")

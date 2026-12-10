"""Correlation-based redundancy filtering (fitted strictly on training fold)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class CorrelationFilter:
    """Remove highly correlated redundant features using training data only.

    Among any pair with |corr| > threshold, drops the feature with weaker
    absolute correlation with the target (or lower variance if no target given).
    """

    threshold: float = 0.95
    selected_features_: list[str] = field(default_factory=list)
    dropped_features_: list[str] = field(default_factory=list)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> "CorrelationFilter":
        cols = list(X.columns)
        arr = X.to_numpy(dtype=float)
        stds = np.std(arr, axis=0)
        safe_arr = np.where(stds > 1e-12, arr, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            corr_vals = np.abs(np.corrcoef(safe_arr, rowvar=False))
        corr_vals = np.nan_to_num(corr_vals, nan=0.0)

        if y is not None:
            y_arr = np.asarray(y, dtype=float)
            y_centered = y_arr - np.mean(y_arr)
            y_norm = np.linalg.norm(y_centered)
            X_centered = arr - np.mean(arr, axis=0)
            X_norms = np.linalg.norm(X_centered, axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                t_corr = np.abs((X_centered.T @ y_centered) / (X_norms * y_norm))
            t_corr = np.nan_to_num(t_corr, nan=0.0)
            target_corr = pd.Series(t_corr, index=cols)
        else:
            target_corr = pd.Series(np.var(arr, axis=0), index=cols)

        to_drop: set[str] = set()
        upper_indices = np.triu_indices_from(corr_vals, k=1)

        for i, j in zip(*upper_indices):
            if corr_vals[i, j] > self.threshold:
                ci, cj = cols[i], cols[j]
                if ci in to_drop or cj in to_drop:
                    continue
                if target_corr[ci] >= target_corr[cj]:
                    to_drop.add(cj)
                else:
                    to_drop.add(ci)

        self.dropped_features_ = [c for c in cols if c in to_drop]
        self.selected_features_ = [c for c in cols if c not in to_drop]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.selected_features_]

    def fit_transform(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

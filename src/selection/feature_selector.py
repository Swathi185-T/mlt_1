"""Unified fold-safe feature selection orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.selection.correlation_filter import CorrelationFilter
from src.selection.mutual_information import MutualInformationSelector
from src.selection.rfe_selection import RFESelector


@dataclass
class FoldFeatureSelector:
    """Leakage-safe feature selector fitted strictly inside each training fold.

    Supports methods:
      - 'all': retain all candidate features
      - 'correlation': correlation filter only
      - 'mutual_info': correlation filter -> Mutual Information top-k
      - 'rfe_after_corr': correlation filter -> RFE
      - 'pca': correlation filter -> StandardScaler -> PCA (optional experiment)
    """

    task: str = "regression"
    method: str = "rfe_after_corr"
    correlation_threshold: float = 0.95
    mi_top_k: int = 45
    rfe_n_features: int = 35
    rfe_step: int = 10
    pca_variance_ratio: float = 0.95
    random_state: int = 42

    corr_filter_: CorrelationFilter | None = field(default=None, init=False)
    mi_selector_: MutualInformationSelector | None = field(default=None, init=False)
    rfe_selector_: RFESelector | None = field(default=None, init=False)
    pca_scaler_: StandardScaler | None = field(default=None, init=False)
    pca_: PCA | None = field(default=None, init=False)
    selected_features_: list[str] = field(default_factory=list, init=False)
    output_columns_: list[str] = field(default_factory=list, init=False)

    @classmethod
    def from_config(cls, task: str, feature_cfg: dict[str, Any], method_override: str | None = None, random_state: int = 42) -> "FoldFeatureSelector":
        fs_cfg = feature_cfg["feature_selection"]
        return cls(
            task=task,
            method=method_override or fs_cfg["final_method"],
            correlation_threshold=float(fs_cfg["correlation_threshold"]),
            mi_top_k=int(fs_cfg["mi_top_k"]),
            rfe_n_features=int(fs_cfg["rfe_n_features"]),
            rfe_step=int(fs_cfg["rfe_step"]),
            pca_variance_ratio=float(fs_cfg["pca_variance_ratio"]),
            random_state=random_state,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "FoldFeatureSelector":
        if self.method == "all":
            self.selected_features_ = list(X.columns)
            self.output_columns_ = list(X.columns)
            return self

        self.corr_filter_ = CorrelationFilter(threshold=self.correlation_threshold).fit(X, y)
        X_corr = self.corr_filter_.transform(X)

        if self.method == "correlation":
            self.selected_features_ = list(X_corr.columns)
            self.output_columns_ = list(X_corr.columns)
        elif self.method == "mutual_info":
            self.mi_selector_ = MutualInformationSelector(
                task=self.task,
                top_k=self.mi_top_k,
                random_state=self.random_state,
            ).fit(X_corr, y)
            self.selected_features_ = list(self.mi_selector_.selected_features_)
            self.output_columns_ = list(self.selected_features_)
        elif self.method == "rfe_after_corr":
            self.rfe_selector_ = RFESelector(
                task=self.task,
                n_features_to_select=self.rfe_n_features,
                step=self.rfe_step,
                random_state=self.random_state,
            ).fit(X_corr, y)
            self.selected_features_ = list(self.rfe_selector_.selected_features_)
            self.output_columns_ = list(self.selected_features_)
        elif self.method == "pca":
            self.selected_features_ = list(X_corr.columns)
            self.pca_scaler_ = StandardScaler().fit(X_corr)
            X_scaled = self.pca_scaler_.transform(X_corr)
            self.pca_ = PCA(n_components=self.pca_variance_ratio, random_state=self.random_state).fit(X_scaled)
            self.output_columns_ = [f"PC_{i+1}" for i in range(self.pca_.n_components_)]
        else:
            raise ValueError(f"Unknown feature selection method: {self.method}")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.method == "pca":
            if self.pca_ is None or self.pca_scaler_ is None:
                raise RuntimeError("PCA selector must be fitted first.")
            X_corr = X[self.selected_features_]
            comps = self.pca_.transform(self.pca_scaler_.transform(X_corr))
            return pd.DataFrame(comps, columns=self.output_columns_, index=X.index)
        return X[self.selected_features_]

    def fit_transform(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

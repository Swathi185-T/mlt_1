"""Recursive Feature Elimination (RFE) wrapper using approved estimators."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.feature_selection import RFE


@dataclass
class RFESelector:
    """Select features using Recursive Feature Elimination with LightGBM importance."""

    task: str = "regression"
    n_features_to_select: int = 35
    step: int = 25
    random_state: int = 42
    max_samples: int = 10000
    selected_features_: list[str] = field(default_factory=list)
    ranking_: pd.Series = field(default_factory=lambda: pd.Series(dtype=int))

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "RFESelector":
        if len(X) > self.max_samples:
            rng = np.random.default_rng(self.random_state)
            idx = np.sort(rng.choice(len(X), size=self.max_samples, replace=False))
            X_fit = X.iloc[idx]
            y_fit = np.asarray(y)[idx]
        else:
            X_fit = X
            y_fit = np.asarray(y)

        if self.task == "regression":
            estimator = LGBMRegressor(
                n_estimators=60,
                learning_rate=0.08,
                num_leaves=31,
                random_state=self.random_state,
                n_jobs=4,
                verbose=-1,
            )
        elif self.task == "classification":
            estimator = LGBMClassifier(
                n_estimators=60,
                learning_rate=0.08,
                num_leaves=31,
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=4,
                verbose=-1,
            )
        else:
            raise ValueError(f"Unsupported task '{self.task}'.")

        n_select = min(self.n_features_to_select, X.shape[1])
        rfe = RFE(estimator=estimator, n_features_to_select=n_select, step=self.step)
        rfe.fit(X_fit, y_fit)

        self.ranking_ = pd.Series(rfe.ranking_, index=X.columns).sort_values()
        self.selected_features_ = X.columns[rfe.support_].tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.selected_features_]

"""Mutual Information feature ranking and selection (fitted on training fold)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression


@dataclass
class MutualInformationSelector:
    """Select top-k features by Mutual Information with regression or classification target."""

    task: str = "regression"
    top_k: int = 45
    random_state: int = 42
    max_samples: int = 4000
    scores_: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    selected_features_: list[str] = field(default_factory=list)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "MutualInformationSelector":
        if len(X) > self.max_samples:
            rng = np.random.default_rng(self.random_state)
            idx = np.sort(rng.choice(len(X), size=self.max_samples, replace=False))
            X_fit = X.iloc[idx]
            y_fit = np.asarray(y)[idx]
        else:
            X_fit = X
            y_fit = np.asarray(y)

        if self.task == "regression":
            mi = mutual_info_regression(X_fit, y_fit, random_state=self.random_state)
        elif self.task == "classification":
            mi = mutual_info_classif(X_fit, y_fit, random_state=self.random_state)
        else:
            raise ValueError(f"Unsupported task '{self.task}'.")

        self.scores_ = pd.Series(mi, index=X.columns).sort_values(ascending=False)
        k = min(self.top_k, len(X.columns))
        self.selected_features_ = self.scores_.head(k).index.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.selected_features_]

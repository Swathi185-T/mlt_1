"""Approved regression model builders (zero prohibited algorithms)."""

from __future__ import annotations

from typing import Any

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor


class SubsampledRegressor(BaseEstimator, RegressorMixin):
    """Wraps a kernel-based regressor (e.g., SVR) with deterministic subsampling for O(N^2) scalability."""

    def __init__(self, estimator: BaseEstimator, max_samples: int = 15000, random_state: int = 42) -> None:
        self.estimator = estimator
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "SubsampledRegressor":
        n = len(X)
        if n > self.max_samples:
            rng = np.random.default_rng(self.random_state)
            idx = np.sort(rng.choice(n, size=self.max_samples, replace=False))
            X_fit = X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]
            y_fit = np.asarray(y)[idx]
        else:
            X_fit = X
            y_fit = y
        self.estimator.fit(X_fit, y_fit)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self.estimator.predict(X)


def build_regression_model(
    name: str,
    params: dict[str, Any] | None = None,
    random_state: int = 42,
    n_jobs: int = -1,
    max_svr_samples: int = 6000,
) -> BaseEstimator:
    """Instantiate an approved regression model by name."""
    p = dict(params or {})

    if name == "ridge":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=float(p.get("alpha", 10.0)), random_state=random_state)),
            ]
        )
    if name == "svr":
        svr = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVR(
                        C=float(p.get("C", 10.0)),
                        epsilon=float(p.get("epsilon", 1.0)),
                        kernel=str(p.get("kernel", "rbf")),
                        max_iter=5000,
                    ),
                ),
            ]
        )
        return SubsampledRegressor(svr, max_samples=max_svr_samples, random_state=random_state)
    if name == "decision_tree":
        return DecisionTreeRegressor(
            max_depth=p.get("max_depth", 10),
            min_samples_leaf=int(p.get("min_samples_leaf", 10)),
            random_state=random_state,
        )
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=int(p.get("n_estimators", 100)),
            max_depth=p.get("max_depth", 14),
            min_samples_leaf=int(p.get("min_samples_leaf", 5)),
            max_samples=0.4,
            random_state=random_state,
            n_jobs=n_jobs,
        )
    if name == "extra_trees":
        return ExtraTreesRegressor(
            n_estimators=int(p.get("n_estimators", 150)),
            max_depth=p.get("max_depth", 16),
            min_samples_leaf=int(p.get("min_samples_leaf", 5)),
            random_state=random_state,
            n_jobs=n_jobs,
        )
    if name == "xgboost":
        return XGBRegressor(
            n_estimators=int(p.get("n_estimators", 250)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            max_depth=int(p.get("max_depth", 5)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            reg_lambda=float(p.get("reg_lambda", 1.0)),
            random_state=random_state,
            n_jobs=n_jobs,
            tree_method="hist",
        )
    if name == "lightgbm":
        return LGBMRegressor(
            n_estimators=int(p.get("n_estimators", 250)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            num_leaves=int(p.get("num_leaves", 31)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            reg_lambda=float(p.get("reg_lambda", 1.0)),
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=-1,
        )
    raise ValueError(f"Unsupported or unapproved regression model: {name}")

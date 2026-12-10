"""Leakage-safe Stacking Ensemble builders using GroupKFold out-of-fold predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold

from src.models.classification_models import build_classification_model
from src.models.regression_models import build_regression_model


class GroupStackingRegressor(BaseEstimator, RegressorMixin):
    """Stacking Ensemble Regressor using engine-wise GroupKFold out-of-fold predictions.

    Prevents same-engine leakage between base learners and the Ridge meta-learner.
    """

    def __init__(
        self,
        base_specs: list[tuple[str, dict[str, Any]]],
        meta_alpha: float = 10.0,
        cv_splits: int = 5,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.base_specs = base_specs
        self.meta_alpha = meta_alpha
        self.cv_splits = cv_splits
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: Any, y: Any, groups: np.ndarray | None = None) -> "GroupStackingRegressor":
        y_arr = np.asarray(y, dtype=float)
        n_samples = len(y_arr)
        n_base = len(self.base_specs)
        oof_preds = np.zeros((n_samples, n_base), dtype=float)

        if groups is not None:
            splitter = GroupKFold(n_splits=self.cv_splits).split(X, y_arr, groups=groups)
        else:
            from sklearn.model_selection import KFold

            splitter = KFold(n_splits=self.cv_splits, shuffle=True, random_state=self.random_state).split(X)

        for tr_idx, va_idx in splitter:
            X_tr = X.iloc[tr_idx] if hasattr(X, "iloc") else np.asarray(X)[tr_idx]
            X_va = X.iloc[va_idx] if hasattr(X, "iloc") else np.asarray(X)[va_idx]
            y_tr = y_arr[tr_idx]
            for j, (name, params) in enumerate(self.base_specs):
                est = build_regression_model(name, params, random_state=self.random_state, n_jobs=self.n_jobs)
                est.fit(X_tr, y_tr)
                oof_preds[va_idx, j] = est.predict(X_va)

        self.meta_learner_ = Ridge(alpha=self.meta_alpha, random_state=self.random_state)
        self.meta_learner_.fit(oof_preds, y_arr)

        # Refit base estimators on 100% of fold training data
        self.fitted_base_estimators_: list[tuple[str, BaseEstimator]] = []
        for name, params in self.base_specs:
            est = build_regression_model(name, params, random_state=self.random_state, n_jobs=self.n_jobs)
            est.fit(X, y_arr)
            self.fitted_base_estimators_.append((name, est))
        return self

    def predict(self, X: Any) -> np.ndarray:
        meta_features = np.column_stack([est.predict(X) for _, est in self.fitted_base_estimators_])
        return self.meta_learner_.predict(meta_features)


class GroupStackingClassifier(BaseEstimator, ClassifierMixin):
    """Stacking Ensemble Classifier using engine-wise GroupKFold out-of-fold probabilities.

    Prevents same-engine leakage between base classifiers and the LogisticRegression meta-learner.
    """

    def __init__(
        self,
        base_specs: list[tuple[str, dict[str, Any]]],
        meta_C: float = 1.0,
        cv_splits: int = 5,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.base_specs = base_specs
        self.meta_C = meta_C
        self.cv_splits = cv_splits
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: Any, y: Any, groups: np.ndarray | None = None) -> "GroupStackingClassifier":
        y_arr = np.asarray(y, dtype=int)
        n_samples = len(y_arr)
        n_base = len(self.base_specs)
        oof_probs = np.zeros((n_samples, n_base), dtype=float)

        if groups is not None:
            splitter = GroupKFold(n_splits=self.cv_splits).split(X, y_arr, groups=groups)
        else:
            from sklearn.model_selection import StratifiedKFold

            splitter = StratifiedKFold(n_splits=self.cv_splits, shuffle=True, random_state=self.random_state).split(X, y_arr)

        for tr_idx, va_idx in splitter:
            X_tr = X.iloc[tr_idx] if hasattr(X, "iloc") else np.asarray(X)[tr_idx]
            X_va = X.iloc[va_idx] if hasattr(X, "iloc") else np.asarray(X)[va_idx]
            y_tr = y_arr[tr_idx]
            for j, (name, params) in enumerate(self.base_specs):
                est = build_classification_model(
                    name, params, y_train=y_tr, random_state=self.random_state, n_jobs=self.n_jobs
                )
                est.fit(X_tr, y_tr)
                oof_probs[va_idx, j] = est.predict_proba(X_va)[:, 1]

        self.meta_learner_ = LogisticRegression(
            C=self.meta_C,
            class_weight="balanced",
            max_iter=1000,
            random_state=self.random_state,
        )
        self.meta_learner_.fit(oof_probs, y_arr)
        self.classes_ = self.meta_learner_.classes_

        self.fitted_base_estimators_: list[tuple[str, BaseEstimator]] = []
        for name, params in self.base_specs:
            est = build_classification_model(
                name, params, y_train=y_arr, random_state=self.random_state, n_jobs=self.n_jobs
            )
            est.fit(X, y_arr)
            self.fitted_base_estimators_.append((name, est))
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        meta_features = np.column_stack([est.predict_proba(X)[:, 1] for _, est in self.fitted_base_estimators_])
        return self.meta_learner_.predict_proba(meta_features)

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

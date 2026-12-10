"""Approved classification model builders with class-imbalance handling (no SMOTE)."""

from __future__ import annotations

from typing import Any

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


class SubsampledClassifier(BaseEstimator, ClassifierMixin):
    """Wraps a kernel-based classifier (e.g., SVC) with stratified subsampling for scalability."""

    def __init__(self, estimator: BaseEstimator, max_samples: int = 15000, random_state: int = 42) -> None:
        self.estimator = estimator
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "SubsampledClassifier":
        y_arr = np.asarray(y)
        n = len(y_arr)
        if n > self.max_samples:
            rng = np.random.default_rng(self.random_state)
            pos_idx = np.where(y_arr == 1)[0]
            neg_idx = np.where(y_arr == 0)[0]
            pos_ratio = len(pos_idx) / n
            n_pos = max(1, int(round(self.max_samples * pos_ratio)))
            n_neg = self.max_samples - n_pos
            sel_pos = rng.choice(pos_idx, size=min(n_pos, len(pos_idx)), replace=False)
            sel_neg = rng.choice(neg_idx, size=min(n_neg, len(neg_idx)), replace=False)
            idx = np.sort(np.concatenate([sel_pos, sel_neg]))
            X_fit = X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]
            y_fit = y_arr[idx]
        else:
            X_fit = X
            y_fit = y_arr
        self.estimator.fit(X_fit, y_fit)
        self.classes_ = getattr(self.estimator, "classes_", np.array([0, 1]))
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self.estimator.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.estimator.predict_proba(X)


def build_classification_model(
    name: str,
    params: dict[str, Any] | None = None,
    y_train: np.ndarray | None = None,
    random_state: int = 42,
    n_jobs: int = -1,
    max_svc_samples: int = 6000,
) -> BaseEstimator:
    """Instantiate an approved classification model by name."""
    p = dict(params or {})

    if name == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=float(p.get("C", 1.0)),
                        class_weight=p.get("class_weight", "balanced"),
                        max_iter=int(p.get("max_iter", 1000)),
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if name == "svc":
        svc = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVC(
                        C=float(p.get("C", 1.0)),
                        kernel=str(p.get("kernel", "rbf")),
                        class_weight=p.get("class_weight", "balanced"),
                        probability=bool(p.get("probability", True)),
                        max_iter=5000,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        return SubsampledClassifier(svc, max_samples=max_svc_samples, random_state=random_state)
    if name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=p.get("max_depth", 8),
            min_samples_leaf=int(p.get("min_samples_leaf", 15)),
            class_weight=p.get("class_weight", "balanced"),
            random_state=random_state,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(p.get("n_estimators", 100)),
            max_depth=p.get("max_depth", 12),
            min_samples_leaf=int(p.get("min_samples_leaf", 5)),
            max_samples=0.4,
            class_weight=p.get("class_weight", "balanced"),
            random_state=random_state,
            n_jobs=n_jobs,
        )
    if name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=int(p.get("n_estimators", 150)),
            max_depth=p.get("max_depth", 14),
            min_samples_leaf=int(p.get("min_samples_leaf", 5)),
            class_weight=p.get("class_weight", "balanced"),
            random_state=random_state,
            n_jobs=n_jobs,
        )
    if name == "xgboost":
        scale_pos_weight = float(p.get("scale_pos_weight", 1.0))
        if p.get("use_scale_pos_weight", True) and y_train is not None:
            pos = int(np.sum(y_train == 1))
            neg = int(np.sum(y_train == 0))
            scale_pos_weight = float(neg / max(pos, 1))
        return XGBClassifier(
            n_estimators=int(p.get("n_estimators", 250)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            max_depth=int(p.get("max_depth", 5)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=n_jobs,
            tree_method="hist",
        )
    if name == "lightgbm":
        return LGBMClassifier(
            n_estimators=int(p.get("n_estimators", 250)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            num_leaves=int(p.get("num_leaves", 31)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            class_weight=p.get("class_weight", "balanced"),
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=-1,
        )
    raise ValueError(f"Unsupported or unapproved classification model: {name}")

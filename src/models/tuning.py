"""Hyperparameter tuning using engine-wise GroupKFold cross-validation on training data only."""

from __future__ import annotations

import itertools
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold

from src.models.classification_models import build_classification_model
from src.models.regression_models import build_regression_model
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def _subsample_by_engine(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    max_samples: int,
    random_state: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Deterministically sample whole engines so GroupKFold integrity is preserved."""
    if len(X) <= max_samples:
        return X, y, groups

    rng = np.random.default_rng(random_state)
    unique_units = np.unique(groups)
    rng.shuffle(unique_units)

    selected_units: list[Any] = []
    total = 0
    for u in unique_units:
        cnt = int(np.sum(groups == u))
        selected_units.append(u)
        total += cnt
        if total >= max_samples:
            break

    mask = np.isin(groups, selected_units)
    return X.iloc[mask], y[mask], groups[mask]


def tune_regression_models(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    model_cfg: dict[str, Any],
    random_state: int = 42,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Tune regression models via bounded GroupKFold grid search on training data."""
    reg_cfg = model_cfg["regression"]["models"]
    cv_splits = int(model_cfg["training"].get("tuning_cv_splits", 3))
    max_samples = int(model_cfg["training"].get("tuning_max_samples", 18000))
    n_jobs = int(model_cfg["training"].get("n_jobs", -1))

    X_sub, y_sub, g_sub = _subsample_by_engine(X, y, groups, max_samples=max_samples, random_state=random_state)
    gkf = list(GroupKFold(n_splits=cv_splits).split(X_sub, y_sub, groups=g_sub))

    best_params_map: dict[str, dict[str, Any]] = {}
    tuning_logs: list[dict[str, Any]] = []

    for model_name, cfg in reg_cfg.items():
        if not cfg.get("enabled", False):
            continue
        default_params = dict(cfg.get("params", {}))
        grid = cfg.get("param_grid")
        if not grid:
            best_params_map[model_name] = default_params
            continue

        keys = list(grid.keys())
        combos = list(itertools.product(*[grid[k] for k in keys]))
        best_rmse = float("inf")
        best_combo = default_params

        t0 = time.perf_counter()
        for combo in combos:
            cand = {**default_params, **dict(zip(keys, combo))}
            fold_rmses = []
            # Use full X for linear/tree models if fast, subsampled engines for SVR/RF
            X_use, y_use, splits_use = (
                (X_sub, y_sub, gkf)
                if model_name in {"svr", "random_forest", "decision_tree"}
                else (X_sub, y_sub, gkf)
            )
            for tr_idx, va_idx in splits_use:
                est = build_regression_model(model_name, cand, random_state=random_state, n_jobs=n_jobs)
                est.fit(X_use.iloc[tr_idx], y_use[tr_idx])
                preds = np.clip(est.predict(X_use.iloc[va_idx]), 0.0, None)
                fold_rmses.append(float(root_mean_squared_error(y_use[va_idx], preds)))
            mean_rmse = float(np.mean(fold_rmses))
            tuning_logs.append(
                {
                    "task": "regression",
                    "model": model_name,
                    "params": str(cand),
                    "cv_metric": "rmse",
                    "cv_score": mean_rmse,
                }
            )
            if mean_rmse < best_rmse:
                best_rmse = mean_rmse
                best_combo = cand

        elapsed = time.perf_counter() - t0
        best_params_map[model_name] = best_combo
        logger.info("Tuned regression %-15s | best RMSE=%.4f | time=%.2fs | params=%s", model_name, best_rmse, elapsed, best_combo)

    return best_params_map, tuning_logs


def tune_classification_models(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    model_cfg: dict[str, Any],
    random_state: int = 42,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Tune classification models via bounded GroupKFold grid search optimizing PR-AUC."""
    clf_cfg = model_cfg["classification"]["models"]
    cv_splits = int(model_cfg["training"].get("tuning_cv_splits", 3))
    max_samples = int(model_cfg["training"].get("tuning_max_samples", 18000))
    n_jobs = int(model_cfg["training"].get("n_jobs", -1))

    X_sub, y_sub, g_sub = _subsample_by_engine(X, y, groups, max_samples=max_samples, random_state=random_state)
    gkf = list(GroupKFold(n_splits=cv_splits).split(X_sub, y_sub, groups=g_sub))

    best_params_map: dict[str, dict[str, Any]] = {}
    tuning_logs: list[dict[str, Any]] = []

    for model_name, cfg in clf_cfg.items():
        if not cfg.get("enabled", False):
            continue
        default_params = dict(cfg.get("params", {}))
        grid = cfg.get("param_grid")
        if not grid:
            best_params_map[model_name] = default_params
            continue

        keys = list(grid.keys())
        combos = list(itertools.product(*[grid[k] for k in keys]))
        best_score = -1.0
        best_combo = default_params

        t0 = time.perf_counter()
        for combo in combos:
            cand = {**default_params, **dict(zip(keys, combo))}
            fold_scores = []
            for tr_idx, va_idx in gkf:
                est = build_classification_model(
                    model_name, cand, y_train=y_sub[tr_idx], random_state=random_state, n_jobs=n_jobs
                )
                est.fit(X_sub.iloc[tr_idx], y_sub[tr_idx])
                probs = est.predict_proba(X_sub.iloc[va_idx])[:, 1]
                fold_scores.append(float(average_precision_score(y_sub[va_idx], probs)))
            mean_ap = float(np.mean(fold_scores))
            tuning_logs.append(
                {
                    "task": "classification",
                    "model": model_name,
                    "params": str(cand),
                    "cv_metric": "pr_auc",
                    "cv_score": mean_ap,
                }
            )
            if mean_ap > best_score:
                best_score = mean_ap
                best_combo = cand

        elapsed = time.perf_counter() - t0
        best_params_map[model_name] = best_combo
        logger.info("Tuned classification %-18s | best PR-AUC=%.4f | time=%.2fs | params=%s", model_name, best_score, elapsed, best_combo)

    return best_params_map, tuning_logs

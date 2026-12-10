"""SHAP explainability wrappers supporting TreeExplainer and full Stacking Ensemble explanations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

TREE_MODEL_TYPES = (
    DecisionTreeRegressor,
    DecisionTreeClassifier,
    RandomForestRegressor,
    RandomForestClassifier,
    ExtraTreesRegressor,
    ExtraTreesClassifier,
    XGBRegressor,
    XGBClassifier,
    LGBMRegressor,
    LGBMClassifier,
)


def _extract_positive_or_scalar_shap(explanation: shap.Explanation, task: str) -> shap.Explanation:
    """Normalize SHAP Explanation values to 2D (n_samples, n_features) for binary classification or regression."""
    vals = np.asarray(explanation.values)
    base = np.asarray(explanation.base_values)

    if vals.ndim == 3:
        # (n_samples, n_features, 2) -> take class 1
        vals = vals[:, :, 1]
        if base.ndim == 2 and base.shape[1] >= 2:
            base = base[:, 1]
    elif vals.ndim == 2 and task == "classification" and base.ndim == 1 and len(base) == 2 and len(vals) != 2:
        pass

    return shap.Explanation(
        values=vals,
        base_values=base,
        data=explanation.data,
        feature_names=explanation.feature_names,
    )


def compute_shap_explanation(
    model: Any,
    X_background: pd.DataFrame,
    X_explain: pd.DataFrame,
    task: str = "regression",
    random_state: int = 42,
    max_bg_samples: int = 50,
) -> tuple[shap.Explanation, str]:
    """Compute SHAP explanations for tree, linear, or full Stacking Ensemble models.

    Note: Uses random subsampling (shap.sample / pandas.sample) for background data,
    never K-Means clustering. For Stacking models, explains the complete end-to-end
    prediction function rather than a single base estimator.
    """
    bg = X_background.sample(n=min(max_bg_samples, len(X_background)), random_state=random_state)

    if isinstance(model, TREE_MODEL_TYPES):
        explainer = shap.TreeExplainer(model)
        raw_exp = explainer(X_explain)
        exp = _extract_positive_or_scalar_shap(raw_exp, task=task)
        return exp, "TreeExplainer"

    # Full prediction function for Stacking Ensemble, Pipeline, or SVR/SVC
    if task == "regression":
        def predict_fn(data: Any) -> np.ndarray:
            df_in = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data, columns=X_explain.columns)
            return np.asarray(model.predict(df_in), dtype=float)
    else:
        def predict_fn(data: Any) -> np.ndarray:
            df_in = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data, columns=X_explain.columns)
            return np.asarray(model.predict_proba(df_in)[:, 1], dtype=float)

    explainer = shap.Explainer(predict_fn, bg, seed=random_state)
    raw_exp = explainer(X_explain, max_evals=max(2 * X_explain.shape[1] + 1, 150))
    exp = _extract_positive_or_scalar_shap(raw_exp, task=task)
    method_label = f"PermutationExplainer(End-to-End {type(model).__name__})"
    return exp, method_label


def summarize_feature_and_sensor_contributions(
    explanation: shap.Explanation,
    feature_dictionary: list[dict[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate mean |SHAP| by individual feature, underlying sensor, and feature family."""
    mean_abs = np.mean(np.abs(explanation.values), axis=0)
    feat_names = list(explanation.feature_names)

    dict_map = {item["feature"]: item for item in feature_dictionary}
    rows = []
    for fname, imp in zip(feat_names, mean_abs):
        meta = dict_map.get(fname, {"sensor": "unknown", "family": "other"})
        rows.append(
            {
                "feature": fname,
                "mean_abs_shap": float(imp),
                "sensor": meta.get("sensor", "unknown"),
                "family": meta.get("family", "other"),
            }
        )

    feat_df = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    sensor_df = (
        feat_df.groupby("sensor", as_index=False)["mean_abs_shap"]
        .sum()
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    family_df = (
        feat_df.groupby("family", as_index=False)["mean_abs_shap"]
        .sum()
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return feat_df, sensor_df, family_df

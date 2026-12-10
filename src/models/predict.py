"""Leakage-free inference pipeline used by evaluation scripts and the Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.artifact_manager import load_joblib, load_json
from src.utils.paths import get_project_root, load_configs, resolve_path


def classify_health_status(predicted_rul: float, main_cfg: dict[str, Any] | None = None) -> str:
    """Apply project health rules: Healthy (>80), Warning (30..80), Critical (<30)."""
    if main_cfg is None:
        main_cfg = load_configs()["main"]
    rules = main_cfg["rul"]["health_status"]
    if predicted_rul > float(rules["healthy_gt"]):
        return "Healthy"
    if predicted_rul >= float(rules["warning_min"]):
        return "Warning"
    return "Critical"


class TurbofanPredictor:
    """Loads persisted preprocessing, feature engineering, selection, and ML artifacts for inference."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or get_project_root()
        configs = load_configs(self.root)
        self.main_cfg = configs["main"]
        models_dir = resolve_path(self.main_cfg["paths"]["models_dir"], self.root)
        reports_dir = resolve_path(self.main_cfg["paths"]["reports_dir"], self.root)

        prep_dir = models_dir / "preprocessing"
        self.preprocessor = load_joblib(prep_dir / "fd002_preprocessor.joblib")
        self.feature_engineer = load_joblib(prep_dir / "fd002_feature_engineer.joblib")
        self.reg_selector = load_joblib(prep_dir / "feature_selector_regression.joblib")
        self.clf_selector = load_joblib(prep_dir / "feature_selector_classification.joblib")

        manifest_path = reports_dir / "training_manifest.json"
        self.manifest = load_json(manifest_path) if manifest_path.exists() else {}

        self.reg_models: dict[str, Any] = {}
        for p in sorted((models_dir / "regression").glob("*.joblib")):
            self.reg_models[p.stem] = load_joblib(p)

        self.clf_models: dict[str, Any] = {}
        for p in sorted((models_dir / "classification").glob("*.joblib")):
            self.clf_models[p.stem] = load_joblib(p)

        # Prefer evaluation-selected best models if available, else CV best
        eval_summary_path = reports_dir / "evaluation_summary.json"
        if eval_summary_path.exists():
            eval_summary = load_json(eval_summary_path)
            self.default_reg_model = eval_summary.get("best_regression_model", self.manifest.get("best_regression_model_cv", "stacking"))
            self.default_clf_model = eval_summary.get("best_classification_model", self.manifest.get("best_classification_model_cv", "stacking"))
        else:
            self.default_reg_model = self.manifest.get("best_regression_model_cv", next(iter(self.reg_models), "stacking"))
            self.default_clf_model = self.manifest.get("best_classification_model_cv", next(iter(self.clf_models), "stacking"))

        self.thresholds: dict[str, float] = self.manifest.get("optimal_thresholds", {})

    def transform_history(self, raw_history_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Run exact training preprocessing -> causal features -> selectors on engine history."""
        if raw_history_df.empty:
            raise ValueError("Input engine history DataFrame is empty.")
        proc_df = self.preprocessor.transform(raw_history_df)
        feat_df = self.feature_engineer.transform(proc_df)
        feature_cols = self.feature_engineer.feature_columns_
        X_reg = self.reg_selector.transform(feat_df[feature_cols])
        X_clf = self.clf_selector.transform(feat_df[feature_cols])
        return feat_df, X_reg, X_clf

    def predict_engine_trajectory(
        self,
        raw_history_df: pd.DataFrame,
        reg_model_name: str | None = None,
        clf_model_name: str | None = None,
        threshold: float | None = None,
    ) -> pd.DataFrame:
        """Predict RUL and failure probability for every cycle in the provided causal history."""
        reg_name = reg_model_name or self.default_reg_model
        clf_name = clf_model_name or self.default_clf_model
        if reg_name not in self.reg_models:
            raise KeyError(f"Regression model '{reg_name}' not loaded. Available: {list(self.reg_models)}")
        if clf_name not in self.clf_models:
            raise KeyError(f"Classification model '{clf_name}' not loaded. Available: {list(self.clf_models)}")

        th = float(threshold if threshold is not None else self.thresholds.get(clf_name, 0.5))
        feat_df, X_reg, X_clf = self.transform_history(raw_history_df)

        pred_rul = np.clip(self.reg_models[reg_name].predict(X_reg), 0.0, None)
        fail_prob = self.clf_models[clf_name].predict_proba(X_clf)[:, 1]
        fail_flag = (fail_prob >= th).astype(int)

        result = pd.DataFrame(
            {
                "unit_id": feat_df["unit_id"].to_numpy(),
                "cycle": feat_df["cycle"].to_numpy(),
                "operating_condition": feat_df["operating_condition"].to_numpy(),
                "predicted_rul": pred_rul,
                "failure_probability": fail_prob,
                "failure_within_30_cycles_pred": fail_flag,
                "threshold_used": th,
                "health_status": [classify_health_status(float(r), self.main_cfg) for r in pred_rul],
            }
        )
        return result

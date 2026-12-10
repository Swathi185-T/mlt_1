"""Shared Streamlit UI components, cached artifact loaders, and input validation."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from dashboard.styles import PALETTE, render_html
from src.data.load_data import load_fd002_raw
from src.models.predict import TurbofanPredictor
from src.utils.artifact_manager import load_json
from src.utils.paths import get_project_root, load_configs, resolve_path

HEALTH_COLORS = {
    "Healthy": {"bg": PALETTE["healthy_bg"], "fg": "#14532D", "accent": PALETTE["healthy"]},
    "Warning": {"bg": PALETTE["warning_bg"], "fg": "#78350F", "accent": PALETTE["warning"]},
    "Critical": {"bg": PALETTE["critical_bg"], "fg": "#7F1D1D", "accent": PALETTE["critical"]},
}


@st.cache_resource(show_spinner="Loading trained Ensemble Learning models and preprocessing artifacts...")
def get_predictor() -> TurbofanPredictor:
    return TurbofanPredictor(root=get_project_root())


@st.cache_data(show_spinner="Loading NASA C-MAPSS FD002 dataset...")
def get_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    root = get_project_root()
    cfg = load_configs(root)["main"]
    return load_fd002_raw(cfg)


@st.cache_data(show_spinner="Loading SHAP background sample...")
def get_shap_background(n_samples: int = 40) -> pd.DataFrame | None:
    root = get_project_root()
    cfg = load_configs(root)["main"]
    processed_dir = resolve_path(cfg["paths"]["data_processed"], root)
    train_feat_path = processed_dir / "train_features.parquet"
    if not train_feat_path.exists():
        return None
    df = pd.read_parquet(train_feat_path)
    return df.sample(n=min(n_samples, len(df)), random_state=42).reset_index(drop=True)


@st.cache_data
def get_evaluation_artifacts() -> dict[str, Any]:
    root = get_project_root()
    cfg = load_configs(root)["main"]
    tables_dir = resolve_path(cfg["paths"]["tables_dir"], root)
    reports_dir = resolve_path(cfg["paths"]["reports_dir"], root)
    preds_dir = resolve_path(cfg["paths"]["predictions_dir"], root)
    artifacts: dict[str, Any] = {}

    table_files = {
        "reg_test": "regression_test_comparison.csv",
        "reg_test_uncapped": "regression_test_uncapped_comparison.csv",
        "reg_cv": "regression_cv_summary.csv",
        "clf_test": "classification_test_comparison.csv",
        "clf_cv": "classification_cv_summary.csv",
        "ablation": "ablation_experiments.csv",
        "shap_reg_feat": "shap_regression_feature_importance.csv",
        "shap_clf_feat": "shap_classification_feature_importance.csv",
        "shap_reg_sensor": "shap_regression_sensor_importance.csv",
        "shap_clf_sensor": "shap_classification_sensor_importance.csv",
        "shap_reg_family": "shap_regression_family_importance.csv",
        "shap_clf_family": "shap_classification_family_importance.csv",
        "threshold_sweep": "threshold_sweep_results.csv",
    }
    for key, fname in table_files.items():
        p = tables_dir / fname
        if p.exists():
            artifacts[key] = pd.read_csv(p)

    for key, fname in [
        ("test_probs", "test_last_cycle_probabilities.csv"),
        ("test_reg_preds", "test_last_cycle_regression_predictions.csv"),
    ]:
        p = preds_dir / fname
        if p.exists():
            artifacts[key] = pd.read_csv(p)

    for key, fname in [
        ("eval_summary", "evaluation_summary.json"),
        ("training_manifest", "training_manifest.json"),
        ("shap_summary", "shap_config_and_summary.json"),
        ("dataset_validation", "dataset_validation.json"),
    ]:
        p = reports_dir / fname
        if p.exists():
            artifacts[key] = load_json(p)
    return artifacts


def render_health_badge(status: str, subtitle: str | None = None) -> None:
    colors = HEALTH_COLORS.get(status, HEALTH_COLORS["Warning"])
    sub_html = f'<div style="font-size:0.84rem;font-weight:500;margin-top:0.2rem;color:{colors["fg"]};">{subtitle}</div>' if subtitle else ""
    render_html(
        f"""
        <div style="background-color:{colors['bg']};border:1px solid {PALETTE['border']};border-left:6px solid {colors['accent']};color:{colors['fg']};padding:0.85rem 1.1rem;border-radius:10px;font-weight:700;font-size:1.02rem;">
            Engine Health Status: {status.upper()}
            {sub_html}
        </div>
        """
    )


def compute_true_rul_series(
    engine_history: pd.DataFrame,
    split_name: str,
    rul_df: pd.DataFrame,
    full_engine_df: pd.DataFrame,
) -> pd.Series:
    """Compute ground-truth RUL series for plotting comparison when available."""
    max_obs_cycle = int(full_engine_df["cycle"].max())
    if split_name.startswith("Test"):
        uid = int(engine_history["unit_id"].iloc[0])
        final_rul = int(rul_df.loc[rul_df["unit_id"] == uid, "RUL_at_last_cycle"].iloc[0])
        return final_rul + (max_obs_cycle - engine_history["cycle"])
    return max_obs_cycle - engine_history["cycle"]

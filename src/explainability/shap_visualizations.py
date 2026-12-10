"""SHAP visualizations and comprehensive explainability report generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.explainability.shap_explainer import (
    compute_shap_explanation,
    summarize_feature_and_sensor_contributions,
)
from src.utils.artifact_manager import df_to_markdown, load_joblib, load_json, save_json
from src.utils.logging_config import get_logger
from src.utils.paths import resolve_path

logger = get_logger(__name__)


def _save_shap_plots(
    explanation: shap.Explanation,
    prefix: str,
    title_prefix: str,
    sample_idx: int,
    output_dir: Path,
) -> list[Path]:
    """Generate SHAP bar summary, beeswarm, and individual waterfall plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Global feature importance bar plot
    plt.figure(figsize=(10, 7))
    shap.plots.bar(explanation, max_display=20, show=False)
    plt.title(f"{title_prefix} — Global SHAP Feature Importance")
    plt.tight_layout()
    p_bar = output_dir / f"{prefix}_shap_bar.png"
    plt.savefig(p_bar, dpi=150, bbox_inches="tight")
    plt.close()
    saved.append(p_bar)

    # 2. Beeswarm summary plot
    plt.figure(figsize=(10, 7))
    shap.plots.beeswarm(explanation, max_display=20, show=False)
    plt.title(f"{title_prefix} — SHAP Summary Beeswarm")
    plt.tight_layout()
    p_bee = output_dir / f"{prefix}_shap_beeswarm.png"
    plt.savefig(p_bee, dpi=150, bbox_inches="tight")
    plt.close()
    saved.append(p_bee)

    # 3. Waterfall plot for individual high-risk / representative prediction
    plt.figure(figsize=(10, 7))
    shap.plots.waterfall(explanation[sample_idx], max_display=15, show=False)
    plt.title(f"{title_prefix} — Individual Engine Waterfall Explanation")
    plt.tight_layout()
    p_wf = output_dir / f"{prefix}_shap_waterfall.png"
    plt.savefig(p_wf, dpi=150, bbox_inches="tight")
    plt.close()
    saved.append(p_wf)

    return saved


def run_shap_analysis(
    main_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    root: Path,
) -> dict[str, Any]:
    """Run Step 10 SHAP analysis for the final selected regression & classification models."""
    processed_dir = resolve_path(main_cfg["paths"]["data_processed"], root)
    models_dir = resolve_path(main_cfg["paths"]["models_dir"], root)
    prep_dir = models_dir / "preprocessing"
    reg_dir = models_dir / "regression"
    clf_dir = models_dir / "classification"
    reports_dir = resolve_path(main_cfg["paths"]["reports_dir"], root)
    tables_dir = resolve_path(main_cfg["paths"]["tables_dir"], root)
    fig_dir = resolve_path(main_cfg["paths"]["figures_dir"], root) / "shap"

    train_feat = pd.read_parquet(processed_dir / "train_features.parquet")
    test_feat = pd.read_parquet(processed_dir / "test_features.parquet")
    fe = load_joblib(prep_dir / "fd002_feature_engineer.joblib")
    feature_dict = load_json(prep_dir / "feature_dictionary.json")
    reg_selector = load_joblib(prep_dir / "feature_selector_regression.joblib")
    clf_selector = load_joblib(prep_dir / "feature_selector_classification.joblib")
    eval_summary = load_json(reports_dir / "evaluation_summary.json")

    seed = int(main_cfg["project"]["random_seed"])
    shap_cfg = model_cfg.get("shap", {})
    n_bg = int(shap_cfg.get("background_samples", 100))
    n_explain = min(int(shap_cfg.get("explain_samples", 300)), 259)

    feature_cols = list(fe.feature_columns_)
    test_last = test_feat.sort_values(["unit_id", "cycle"]).groupby("unit_id", sort=True).tail(1).reset_index(drop=True)

    # Pick a high-risk engine (smallest true RUL in test_last) for individual waterfall plots
    critical_pos = int(np.argmin(test_last["RUL"].to_numpy()))
    critical_unit = int(test_last.loc[critical_pos, "unit_id"])

    # Regression SHAP
    best_reg_name = eval_summary["best_regression_model"]
    reg_model = load_joblib(reg_dir / f"{best_reg_name}.joblib")
    X_bg_reg = reg_selector.transform(train_feat[feature_cols]).sample(n=min(n_bg, len(train_feat)), random_state=seed)
    X_exp_reg = reg_selector.transform(test_last[feature_cols]).iloc[:n_explain]

    # For stacking/permutation explainer, keep explain batch bounded for deterministic runtime
    if "stacking" in best_reg_name or "svr" in best_reg_name:
        # Ensure critical engine is included in explain slice
        indices = list(range(min(80, len(test_last))))
        if critical_pos not in indices:
            indices[-1] = critical_pos
        X_exp_reg = reg_selector.transform(test_last[feature_cols]).iloc[indices]
        wf_idx_reg = indices.index(critical_pos)
    else:
        wf_idx_reg = critical_pos if critical_pos < len(X_exp_reg) else 0

    reg_exp, reg_method = compute_shap_explanation(
        reg_model, X_bg_reg, X_exp_reg, task="regression", random_state=seed, max_bg_samples=40
    )
    _save_shap_plots(reg_exp, "regression", f"RUL Regression ({best_reg_name})", wf_idx_reg, fig_dir)
    reg_feat_imp, reg_sensor_imp, reg_family_imp = summarize_feature_and_sensor_contributions(reg_exp, feature_dict)
    reg_feat_imp.to_csv(tables_dir / "shap_regression_feature_importance.csv", index=False)
    reg_sensor_imp.to_csv(tables_dir / "shap_regression_sensor_importance.csv", index=False)
    reg_family_imp.to_csv(tables_dir / "shap_regression_family_importance.csv", index=False)

    # Classification SHAP
    best_clf_name = eval_summary["best_classification_model"]
    clf_model = load_joblib(clf_dir / f"{best_clf_name}.joblib")
    X_bg_clf = clf_selector.transform(train_feat[feature_cols]).sample(n=min(n_bg, len(train_feat)), random_state=seed)
    X_exp_clf = clf_selector.transform(test_last[feature_cols]).iloc[:n_explain]

    if "stacking" in best_clf_name or "svc" in best_clf_name:
        indices_c = list(range(min(80, len(test_last))))
        if critical_pos not in indices_c:
            indices_c[-1] = critical_pos
        X_exp_clf = clf_selector.transform(test_last[feature_cols]).iloc[indices_c]
        wf_idx_clf = indices_c.index(critical_pos)
    else:
        wf_idx_clf = critical_pos if critical_pos < len(X_exp_clf) else 0

    clf_exp, clf_method = compute_shap_explanation(
        clf_model, X_bg_clf, X_exp_clf, task="classification", random_state=seed, max_bg_samples=40
    )
    _save_shap_plots(clf_exp, "classification", f"Failure Classification ({best_clf_name})", wf_idx_clf, fig_dir)
    clf_feat_imp, clf_sensor_imp, clf_family_imp = summarize_feature_and_sensor_contributions(clf_exp, feature_dict)
    clf_feat_imp.to_csv(tables_dir / "shap_classification_feature_importance.csv", index=False)
    clf_sensor_imp.to_csv(tables_dir / "shap_classification_sensor_importance.csv", index=False)
    clf_family_imp.to_csv(tables_dir / "shap_classification_family_importance.csv", index=False)

    # Save SHAP explanation configuration & write shap_report.md
    shap_summary = {
        "regression_model": best_reg_name,
        "regression_explainer": reg_method,
        "regression_explained_samples": int(len(X_exp_reg)),
        "classification_model": best_clf_name,
        "classification_explainer": clf_method,
        "classification_explained_samples": int(len(X_exp_clf)),
        "individual_example_unit_id": critical_unit,
        "top_10_regression_features": reg_feat_imp.head(10).to_dict(orient="records"),
        "top_10_classification_features": clf_feat_imp.head(10).to_dict(orient="records"),
        "regression_family_contributions": reg_family_imp.to_dict(orient="records"),
        "classification_family_contributions": clf_family_imp.to_dict(orient="records"),
    }
    save_json(shap_summary, reports_dir / "shap_config_and_summary.json")

    report_lines = [
        "# SHAP Explainable AI Report — NASA C-MAPSS FD002",
        "",
        "## 1. Selected Models & Explainers",
        f"- **Final Regression Model:** `{best_reg_name}` explained via `{reg_method}` ({len(X_exp_reg)} test engines)",
        f"- **Final Classification Model:** `{best_clf_name}` explained via `{clf_method}` ({len(X_exp_clf)} test engines)",
        f"- **Individual Engine Case Study:** Test Engine `unit_id={critical_unit}` (true final RUL = {int(test_last.loc[critical_pos, 'RUL'])} cycles)",
        "",
        "## 2. Top 15 Features — RUL Regression",
        df_to_markdown(reg_feat_imp.head(15).set_index("feature")),
        "",
        "## 3. Sensor-Level Contribution Ranking — RUL Regression",
        df_to_markdown(reg_sensor_imp.set_index("sensor")),
        "",
        "## 4. Feature-Family Contribution — RUL Regression vs Failure Classification",
        "### Regression Feature Families",
        df_to_markdown(reg_family_imp.set_index("family")),
        "",
        "### Classification Feature Families",
        df_to_markdown(clf_family_imp.set_index("family")),
        "",
        "## 5. Top 15 Features — Failure Classification",
        df_to_markdown(clf_feat_imp.head(15).set_index("feature")),
        "",
        "## 6. Methodological Notes & Limitations",
        "1. **Correlated Sensor Features:** Even after correlation filtering (`|r| > 0.95`), physical turbofan sensors (e.g., HPC outlet pressure, core speed, EGT, and their rolling means) remain physically coupled. SHAP attribution distributes credit across correlated features rather than isolating a single physical root cause.",
        "2. **Stacking Ensemble Attribution:** When explaining a Stacking Ensemble, attributions are computed against the complete end-to-end stacking prediction function (base learners feeding into the meta-learner), never substituting a single base model.",
        "3. **Decision-Support Scope:** SHAP explanations reflect statistical associations learned from simulated C-MAPSS FD002 trajectories and serve as engineering decision support rather than certified aviation maintenance instructions.",
    ]
    (reports_dir / "shap_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    logger.info("SHAP explainability complete. Report saved to %s", reports_dir / "shap_report.md")
    return shap_summary

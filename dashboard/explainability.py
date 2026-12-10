"""Explainable AI (SHAP) interactive dashboard page."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import get_shap_background
from dashboard.styles import PALETTE, apply_plotly_theme, render_section_heading
from src.explainability.shap_explainer import compute_shap_explanation
from src.utils.paths import get_project_root, load_configs, resolve_path


def _build_narrative(
    local_df: pd.DataFrame,
    task_choice: str,
    model_name: str,
    pred_value: float,
    engine_id: int,
    selected_cycle: int,
) -> str:
    """Translate top local SHAP attributions into clear engineering language."""
    top_pos = local_df[local_df["shap_value"] > 0].sort_values("shap_value", ascending=False).head(3)
    top_neg = local_df[local_df["shap_value"] < 0].sort_values("shap_value", ascending=True).head(3)

    if task_choice == "RUL Regression":
        risk_drivers = ", ".join(f"`{r['feature']}` ({r['shap_value']:+.2f} cyc)" for _, r in top_neg.iterrows()) or "none"
        health_drivers = ", ".join(f"`{r['feature']}` ({r['shap_value']:+.2f} cyc)" for _, r in top_pos.iterrows()) or "none"
        return (
            f"For **Unit {engine_id}** at **Cycle {selected_cycle}**, `{model_name}` predicts **{pred_value:.1f} remaining cycles**. "
            f"Features lowering the RUL estimate (indicating degradation) are {risk_drivers}; "
            f"features supporting higher RUL are {health_drivers}."
        )
    risk_drivers = ", ".join(f"`{r['feature']}` ({r['shap_value']:+.3f})" for _, r in top_pos.iterrows()) or "none"
    safe_drivers = ", ".join(f"`{r['feature']}` ({r['shap_value']:+.3f})" for _, r in top_neg.iterrows()) or "none"
    return (
        f"For **Unit {engine_id}** at **Cycle {selected_cycle}**, `{model_name}` estimates a **{pred_value*100:.1f}%** probability "
        f"of failure within 30 cycles. Features increasing failure risk are {risk_drivers}; "
        f"features reducing failure risk are {safe_drivers}."
    )


def render_explainability_page(
    engine_id: int,
    selected_cycle: int,
    predictor: Any,
    X_reg_row: pd.DataFrame,
    X_clf_row: pd.DataFrame,
    preds_df: pd.DataFrame,
    reg_model_name: str,
    clf_model_name: str,
    eval_artifacts: dict[str, Any],
) -> None:
    render_section_heading(
        f"Explainable AI (SHAP) — Unit {engine_id} at Cycle {selected_cycle}",
        "Global and local Shapley attributions linking predictions to physical sensors and rolling degradation trends.",
    )

    root = get_project_root()
    cfg = load_configs(root)["main"]
    shap_fig_dir = resolve_path(cfg["paths"]["figures_dir"], root) / "shap"

    task_choice = st.radio(
        "Target Pipeline to Explain Locally",
        options=["RUL Regression", "30-Cycle Failure Classification"],
        horizontal=True,
    )

    # Live Local Explanation + Waterfall
    st.subheader("Why Did the Model Make This Prediction?")
    bg_raw = get_shap_background(n_samples=40)
    latest_pred = preds_df.iloc[-1]

    if bg_raw is not None:
        try:
            feat_cols = predictor.feature_engineer.feature_columns_
            if task_choice == "RUL Regression":
                bg_df = predictor.reg_selector.transform(bg_raw[feat_cols])
                exp_row = X_reg_row.iloc[[-1]]
                model = predictor.reg_models[reg_model_name]
                active_name = reg_model_name
                pred_val = float(latest_pred["predicted_rul"])
                exp, method = compute_shap_explanation(model, bg_df, exp_row, task="regression", max_bg_samples=30)
            else:
                bg_df = predictor.clf_selector.transform(bg_raw[feat_cols])
                exp_row = X_clf_row.iloc[[-1]]
                model = predictor.clf_models[clf_model_name]
                active_name = clf_model_name
                pred_val = float(latest_pred["failure_probability"])
                exp, method = compute_shap_explanation(model, bg_df, exp_row, task="classification", max_bg_samples=30)

            vals = np.asarray(exp.values[0], dtype=float)
            base_val = float(np.asarray(exp.base_values).reshape(-1)[0])
            names = list(exp.feature_names)
            local_df = pd.DataFrame({"feature": names, "shap_value": vals, "abs_shap": np.abs(vals)})
            top15 = local_df.sort_values("abs_shap", ascending=False).head(15)

            st.info(_build_narrative(local_df, task_choice, active_name, pred_val, engine_id, selected_cycle))

            col_bar, col_wf = st.columns(2)
            with col_bar:
                bar_df = top15.sort_values("shap_value")
                colors = [PALETTE["dark_navy"] if v < 0 else PALETTE["primary_blue"] for v in bar_df["shap_value"]]
                fig_bar = go.Figure(
                    go.Bar(x=bar_df["shap_value"], y=bar_df["feature"], orientation="h", marker_color=colors)
                )
                fig_bar.update_layout(
                    title=f"Local Feature Contributions ({method})",
                    xaxis_title="SHAP Value",
                    yaxis_title="Feature",
                )
                apply_plotly_theme(fig_bar, height=440)
                st.plotly_chart(fig_bar, use_container_width=True)

            with col_wf:
                wf_df = top15.head(10).sort_values("abs_shap", ascending=True)
                other_sum = float(vals.sum() - wf_df["shap_value"].sum())
                wf_labels = ["Base Value", "Other Features"] + wf_df["feature"].tolist() + ["Model Output"]
                wf_measures = ["absolute", "relative"] + ["relative"] * len(wf_df) + ["total"]
                wf_values = [base_val, other_sum] + wf_df["shap_value"].tolist() + [0.0]

                fig_wf = go.Figure(
                    go.Waterfall(
                        orientation="h",
                        measure=wf_measures,
                        y=wf_labels,
                        x=wf_values,
                        connector={"line": {"color": PALETTE["border"]}},
                        increasing={"marker": {"color": PALETTE["primary_blue"]}},
                        decreasing={"marker": {"color": PALETTE["dark_navy"]}},
                        totals={"marker": {"color": PALETTE["secondary_blue"]}},
                    )
                )
                fig_wf.update_layout(
                    title=f"Individual Prediction Waterfall (Unit {engine_id}, Cycle {selected_cycle})",
                    xaxis_title="Cumulative Contribution",
                )
                apply_plotly_theme(fig_wf, height=440)
                st.plotly_chart(fig_wf, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not compute live local SHAP explanation: {exc}")
    else:
        st.warning("Processed training features not found for live local SHAP background sampling.")

    # Global Feature, Sensor, and Rolling Feature Family Contributions
    st.subheader("Global SHAP Feature, Sensor & Rolling Feature Contributions")
    feat_key = "shap_reg_feat" if task_choice == "RUL Regression" else "shap_clf_feat"
    sensor_key = "shap_reg_sensor" if task_choice == "RUL Regression" else "shap_clf_sensor"
    fam_key = "shap_reg_family" if task_choice == "RUL Regression" else "shap_clf_family"

    c1, c2, c3 = st.columns(3)
    with c1:
        if feat_key in eval_artifacts:
            df_f = eval_artifacts[feat_key].head(12).sort_values("mean_abs_shap")
            fig_f = px.bar(
                df_f, x="mean_abs_shap", y="feature", orientation="h",
                title="Top 12 Features (Mean |SHAP|)",
                color_discrete_sequence=[PALETTE["primary_blue"]],
            )
            apply_plotly_theme(fig_f, height=370)
            st.plotly_chart(fig_f, use_container_width=True)
    with c2:
        if sensor_key in eval_artifacts:
            df_s = eval_artifacts[sensor_key].head(12).sort_values("mean_abs_shap")
            fig_s = px.bar(
                df_s, x="mean_abs_shap", y="sensor", orientation="h",
                title="Sensor Importance Ranking",
                color_discrete_sequence=[PALETTE["dark_navy"]],
            )
            apply_plotly_theme(fig_s, height=370)
            st.plotly_chart(fig_s, use_container_width=True)
    with c3:
        if fam_key in eval_artifacts:
            df_fam = eval_artifacts[fam_key].sort_values("mean_abs_shap")
            fig_fam = px.bar(
                df_fam, x="mean_abs_shap", y="family", orientation="h",
                title="Rolling & Engineered Family Contributions",
                color_discrete_sequence=[PALETTE["secondary_blue"]],
            )
            apply_plotly_theme(fig_fam, height=370)
            st.plotly_chart(fig_fam, use_container_width=True)

    st.subheader("Pre-Generated High-Resolution SHAP Plots (Official Test Set)")
    prefix = "regression" if task_choice == "RUL Regression" else "classification"
    p_bar = shap_fig_dir / f"{prefix}_shap_bar.png"
    p_bee = shap_fig_dir / f"{prefix}_shap_beeswarm.png"
    p_wf = shap_fig_dir / f"{prefix}_shap_waterfall.png"
    img_cols = st.columns(3)
    if p_bar.exists():
        img_cols[0].image(str(p_bar), caption=f"{task_choice} — SHAP Bar Plot", use_container_width=True)
    if p_bee.exists():
        img_cols[1].image(str(p_bee), caption=f"{task_choice} — SHAP Beeswarm", use_container_width=True)
    if p_wf.exists():
        img_cols[2].image(str(p_wf), caption=f"{task_choice} — SHAP Waterfall (Critical Engine)", use_container_width=True)

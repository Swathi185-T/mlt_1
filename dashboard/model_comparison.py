"""Model Comparison & Ablation Studies page."""

from __future__ import annotations

from typing import Any

import plotly.express as px
import streamlit as st

from dashboard.styles import PALETTE, apply_plotly_theme, render_section_heading


def render_model_comparison_page(eval_artifacts: dict[str, Any]) -> None:
    render_section_heading(
        "Model Comparison & Controlled Ablation Studies",
        "All metrics are loaded directly from saved GroupKFold CV and official 259-engine FD002 test evaluation files.",
    )

    eval_sum = eval_artifacts.get("eval_summary", {})
    if eval_sum:
        best_reg = eval_sum.get("best_regression_model", "N/A")
        best_clf = eval_sum.get("best_classification_model", "N/A")
        reg_m = eval_sum.get("best_regression_test_metrics_capped", {})
        clf_m = eval_sum.get("best_classification_test_metrics", {})
        c1, c2 = st.columns(2)
        c1.success(
            f"**Best Test Regression Model:** `{best_reg}` "
            f"(RMSE: **{reg_m.get('rmse', 0):.3f}**, MAE: **{reg_m.get('mae', 0):.3f}**, NASA: **{reg_m.get('nasa_score_total', 0):.2f}**)"
        )
        c2.success(
            f"**Best Test Classification Model:** `{best_clf}` "
            f"(PR-AUC: **{clf_m.get('pr_auc', 0):.4f}**, Recall: **{clf_m.get('recall', 0)*100:.1f}%**, F1: **{clf_m.get('f1', 0):.4f}**)"
        )

    tab_reg, tab_clf, tab_cv, tab_abl = st.tabs(
        ["Regression (Official Test)", "Classification (Official Test)", "5-Fold GroupKFold CV", "Ablation Studies"]
    )

    with tab_reg:
        reg_test = eval_artifacts.get("reg_test")
        reg_uncapped = eval_artifacts.get("reg_test_uncapped")
        if reg_test is not None:
            st.subheader("Official FD002 Test Set (259 Engines, Capped RUL <= 125)")
            st.dataframe(reg_test, use_container_width=True, hide_index=True)
            col1, col2 = st.columns(2)
            with col1:
                fig1 = px.bar(
                    reg_test.sort_values("rmse"),
                    x="rmse",
                    y="model",
                    orientation="h",
                    title="Test RMSE (Lower is Better)",
                    color_discrete_sequence=[PALETTE["primary_blue"]],
                )
                apply_plotly_theme(fig1, height=360)
                st.plotly_chart(fig1, use_container_width=True)
            with col2:
                fig2 = px.bar(
                    reg_test.sort_values("nasa_score_total"),
                    x="nasa_score_total",
                    y="model",
                    orientation="h",
                    log_x=True,
                    title="Test NASA Asymmetric Score (Log Scale, Lower is Better)",
                    color_discrete_sequence=[PALETTE["dark_navy"]],
                )
                apply_plotly_theme(fig2, height=360)
                st.plotly_chart(fig2, use_container_width=True)
        if reg_uncapped is not None:
            st.subheader("Official FD002 Test Set (Uncapped True RUL Evaluation)")
            st.dataframe(reg_uncapped, use_container_width=True, hide_index=True)

    with tab_clf:
        clf_test = eval_artifacts.get("clf_test")
        if clf_test is not None:
            st.subheader("Failure Within 30 Cycles — Test Set Metrics (CV-Tuned Thresholds)")
            st.dataframe(clf_test, use_container_width=True, hide_index=True)
            col1, col2 = st.columns(2)
            with col1:
                fig3 = px.bar(
                    clf_test.sort_values("pr_auc"),
                    x="pr_auc",
                    y="model",
                    orientation="h",
                    title="Test PR-AUC (Higher is Better)",
                    color_discrete_sequence=[PALETTE["primary_blue"]],
                )
                apply_plotly_theme(fig3, height=360)
                st.plotly_chart(fig3, use_container_width=True)
            with col2:
                fig4 = px.bar(
                    clf_test.sort_values("recall"),
                    x="recall",
                    y="model",
                    orientation="h",
                    title="Test Recall (Higher is Better)",
                    color_discrete_sequence=[PALETTE["dark_navy"]],
                )
                apply_plotly_theme(fig4, height=360)
                st.plotly_chart(fig4, use_container_width=True)

    with tab_cv:
        if "reg_cv" in eval_artifacts:
            st.subheader("5-Fold Engine-Wise GroupKFold Regression CV")
            st.dataframe(eval_artifacts["reg_cv"], use_container_width=True, hide_index=True)
        if "clf_cv" in eval_artifacts:
            st.subheader("5-Fold Engine-Wise GroupKFold Classification CV")
            st.dataframe(eval_artifacts["clf_cv"], use_container_width=True, hide_index=True)

    with tab_abl:
        if "ablation" in eval_artifacts:
            st.subheader("Controlled Ablation Experiments (5-Fold Engine-Wise CV)")
            st.dataframe(eval_artifacts["ablation"], use_container_width=True, hide_index=True)
        else:
            st.info("Ablation table not found. Run `python scripts/train_models.py` first.")

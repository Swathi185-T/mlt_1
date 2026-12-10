"""Failure Prediction (<= 30 cycles) page with Precision/Recall, Confusion Matrix, and PR Curve."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

from dashboard.styles import PALETTE, apply_plotly_theme, render_section_heading


def render_failure_prediction_page(
    engine_id: int,
    selected_cycle: int,
    preds_df: pd.DataFrame,
    clf_model_name: str,
    threshold: float,
    true_rul_series: pd.Series | None,
    eval_artifacts: dict[str, Any],
) -> None:
    render_section_heading(
        f"30-Cycle Failure Prediction — Unit {engine_id}",
        f"Classifier: {clf_model_name} | Decision Threshold: {threshold:.2f} | Causal Trajectory Through Cycle {selected_cycle}",
    )

    latest = preds_df.iloc[-1]
    prob = float(latest["failure_probability"])
    alert = bool(prob >= threshold)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Failure Within 30 Cycles", "YES" if alert else "NO")
    c2.metric("Failure Probability", f"{prob * 100:.2f}%")
    c3.metric("Classification Threshold", f"{threshold:.2f}")

    clf_test_df = eval_artifacts.get("clf_test")
    if clf_test_df is not None and clf_model_name in clf_test_df["model"].values:
        model_row = clf_test_df[clf_test_df["model"] == clf_model_name].iloc[0]
        c4.metric(
            f"Test Precision / Recall ({clf_model_name})",
            f"{model_row['precision']*100:.1f}% / {model_row['recall']*100:.1f}%",
        )
    else:
        c4.metric("Selected Cycle", f"Cycle {selected_cycle}")

    if alert:
        st.error(
            f"**MAINTENANCE WARNING ({clf_model_name}):** Failure probability ({prob:.2%}) meets or exceeds the "
            f"decision threshold ({threshold:.2f}). Predicted failure within 30 operating cycles."
        )
    else:
        st.success(
            f"**NOMINAL WINDOW ({clf_model_name}):** Failure probability ({prob:.2%}) is below the "
            f"decision threshold ({threshold:.2f}). No imminent 30-cycle failure predicted."
        )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=preds_df["cycle"],
            y=preds_df["failure_probability"],
            mode="lines",
            name="Failure Probability (<= 30 cycles)",
            line=dict(color=PALETTE["primary_blue"], width=2.8),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.12)",
        )
    )
    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color=PALETTE["critical"],
        annotation_text=f"Decision Threshold ({threshold:.2f})",
    )
    if true_rul_series is not None:
        true_fail = (true_rul_series <= 30).astype(int)
        fig.add_trace(
            go.Scatter(
                x=preds_df["cycle"],
                y=true_fail,
                mode="lines",
                name="Actual Failure Horizon (1 = RUL <= 30)",
                line=dict(color=PALETTE["dark_navy"], width=1.8, dash="dot"),
            )
        )
    fig.update_layout(
        title=f"Failure Probability Trajectory Through Cycle {selected_cycle}",
        xaxis_title="Operating Cycle",
        yaxis_title="Failure Probability",
        yaxis=dict(range=[0, 1.05]),
        hovermode="x unified",
    )
    apply_plotly_theme(fig, height=390)
    st.plotly_chart(fig, use_container_width=True)

    test_probs_df = eval_artifacts.get("test_probs")
    if test_probs_df is not None and clf_model_name in test_probs_df.columns:
        st.subheader(f"Official FD002 Test Set Diagnostics — {clf_model_name} (259 Engines)")
        y_true_test = test_probs_df["actual_failure_within_30"].to_numpy(dtype=int)
        y_prob_test = test_probs_df[clf_model_name].to_numpy(dtype=float)
        y_pred_test = (y_prob_test >= threshold).astype(int)
        cm = confusion_matrix(y_true_test, y_pred_test, labels=[0, 1])

        col_cm, col_pr = st.columns(2)
        with col_cm:
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=["Pred: Non-Failure (0)", "Pred: Failure <=30 (1)"],
                    y=["Actual: Non-Failure (0)", "Actual: Failure <=30 (1)"],
                    colorscale=[[0, "#F4F8FD"], [0.5, "#93C5FD"], [1, "#142B4A"]],
                    text=cm,
                    texttemplate="%{text}",
                    textfont=dict(size=16),
                    showscale=False,
                )
            )
            fig_cm.update_layout(
                title=f"Test Confusion Matrix (Threshold = {threshold:.2f})",
                yaxis=dict(autorange="reversed"),
            )
            apply_plotly_theme(fig_cm, height=360)
            st.plotly_chart(fig_cm, use_container_width=True)

        with col_pr:
            prec, rec, _ = precision_recall_curve(y_true_test, y_prob_test)
            pr_auc = average_precision_score(y_true_test, y_prob_test)
            fig_pr = go.Figure()
            fig_pr.add_trace(
                go.Scatter(
                    x=rec,
                    y=prec,
                    mode="lines",
                    name=f"{clf_model_name} (PR-AUC = {pr_auc:.4f})",
                    line=dict(color=PALETTE["primary_blue"], width=2.8),
                    fill="tozeroy",
                    fillcolor="rgba(37, 99, 235, 0.10)",
                )
            )
            fig_pr.update_layout(
                title=f"Test Precision-Recall Curve (PR-AUC = {pr_auc:.4f})",
                xaxis_title="Recall",
                yaxis_title="Precision",
                xaxis=dict(range=[0, 1.02]),
                yaxis=dict(range=[0, 1.05]),
            )
            apply_plotly_theme(fig_pr, height=360)
            st.plotly_chart(fig_pr, use_container_width=True)

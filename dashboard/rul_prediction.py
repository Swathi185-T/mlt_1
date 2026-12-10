"""RUL Prediction visualization and comparison page."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import HEALTH_COLORS, render_health_badge
from dashboard.styles import PALETTE, apply_plotly_theme, render_html, render_section_heading


def render_rul_prediction_page(
    engine_id: int,
    selected_cycle: int,
    preds_df: pd.DataFrame,
    true_rul_series: pd.Series | None,
    reg_model_name: str,
    rul_cap: int = 125,
) -> None:
    render_section_heading(
        f"Remaining Useful Life (RUL) Estimation — Unit {engine_id}",
        f"Model: {reg_model_name} | Causal Trajectory Through Cycle {selected_cycle}",
    )

    latest = preds_df.iloc[-1]
    pred_rul = float(latest["predicted_rul"])
    status = str(latest["health_status"])
    accent = HEALTH_COLORS[status]["accent"]

    col1, col2, col3 = st.columns([1.7, 1.1, 1.2])
    with col1:
        render_html(
            f"""
            <div class="aero-card" style="border-left:6px solid {PALETTE['primary_blue']};padding:1.25rem 1.4rem;">
                <div style="font-size:0.84rem;font-weight:600;color:{PALETTE['text_secondary']};text-transform:uppercase;letter-spacing:0.04em;">
                    Predicted Remaining Useful Life ({reg_model_name})
                </div>
                <div style="font-size:2.75rem;font-weight:800;color:{PALETTE['dark_navy']};line-height:1.15;margin-top:0.25rem;">
                    {pred_rul:.1f} <span style="font-size:1.15rem;font-weight:600;color:{accent};">cycles</span>
                </div>
                <div style="font-size:0.86rem;color:{PALETTE['text_secondary']};margin-top:0.35rem;">
                    Selected Cycle: <b>{selected_cycle}</b> &nbsp;|&nbsp; Health Category: <b style="color:{accent};">{status}</b>
                </div>
            </div>
            """
        )
    with col2:
        if true_rul_series is not None:
            actual_uncapped = float(true_rul_series.iloc[-1])
            actual_capped = min(actual_uncapped, float(rul_cap))
            st.metric("Actual RUL (Capped <=125)", f"{actual_capped:.1f} cycles")
            st.metric("Actual RUL (Uncapped)", f"{actual_uncapped:.1f} cycles")
    with col3:
        render_health_badge(status)
        if true_rul_series is not None:
            err = pred_rul - min(float(true_rul_series.iloc[-1]), float(rul_cap))
            st.metric("Prediction Error (Pred - Actual)", f"{err:+.1f} cycles")

    st.subheader(f"RUL Trend Chart (Cycles 1 to {selected_cycle})")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=preds_df["cycle"],
            y=preds_df["predicted_rul"],
            mode="lines",
            name=f"Predicted RUL ({reg_model_name})",
            line=dict(color=PALETTE["primary_blue"], width=3),
        )
    )
    if true_rul_series is not None:
        fig.add_trace(
            go.Scatter(
                x=preds_df["cycle"],
                y=true_rul_series.clip(upper=rul_cap),
                mode="lines",
                name="Actual Capped RUL (Ground Truth)",
                line=dict(color=PALETTE["dark_navy"], width=2, dash="dash"),
            )
        )
    fig.add_hline(y=80, line_dash="dot", line_color=PALETTE["warning"], annotation_text="Warning Threshold (80)")
    fig.add_hline(y=30, line_dash="dot", line_color=PALETTE["critical"], annotation_text="Critical Threshold (30)")
    fig.update_layout(
        xaxis_title="Operating Cycle",
        yaxis_title="Remaining Useful Life (cycles)",
        hovermode="x unified",
    )
    apply_plotly_theme(fig, height=430)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Historical RUL Estimates Table"):
        hist_tbl = preds_df[["cycle", "operating_condition", "predicted_rul", "health_status"]].copy()
        if true_rul_series is not None:
            hist_tbl["actual_rul_capped"] = true_rul_series.clip(upper=rul_cap).values
        st.dataframe(hist_tbl.sort_values("cycle", ascending=False), use_container_width=True, hide_index=True)

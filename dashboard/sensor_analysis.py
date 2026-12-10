"""Sensor Monitoring & Rolling Degradation Analysis page."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.styles import CHART_PALETTE, PALETTE, apply_plotly_theme, render_section_heading


def render_sensor_analysis_page(
    engine_id: int,
    selected_cycle: int,
    raw_history: pd.DataFrame,
    feat_df: pd.DataFrame,
    retained_sensors: list[str],
) -> None:
    render_section_heading(
        f"Sensor Monitoring & Regime-Normalized Trends — Unit {engine_id}",
        f"Causal rolling statistics, OLS slopes, and deltas computed through Cycle {selected_cycle}.",
    )

    default_sensor = "sensor_11" if "sensor_11" in retained_sensors else retained_sensors[0]
    col_sel1, col_sel2 = st.columns([2, 2])
    with col_sel1:
        sensor = st.selectbox(
            "Select Sensor Channel",
            options=retained_sensors,
            index=retained_sensors.index(default_sensor),
        )
    with col_sel2:
        window = st.radio("Rolling Window (cycles)", options=[5, 10, 30], horizontal=True, index=1)

    sub = feat_df.sort_values("cycle")
    latest_feat = sub.iloc[-1]
    latest_raw = raw_history.sort_values("cycle").iloc[-1]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Raw {sensor} (Cycle {selected_cycle})", f"{float(latest_raw[sensor]):.4f}")
    m2.metric("Normalized Z-Score", f"{float(latest_feat[sensor]):+.3f}")
    m3.metric(f"Rolling Mean ({window}c)", f"{float(latest_feat.get(f'{sensor}_roll_mean_{window}', latest_feat[sensor])):+.3f}")
    m4.metric(f"Rolling Slope ({window}c)", f"{float(latest_feat.get(f'{sensor}_roll_slope_{window}', 0.0)):+.4f}")

    fig = make_subplots(
        rows=2,
        cols=2,
        horizontal_spacing=0.10,
        vertical_spacing=0.14,
        subplot_titles=(
            f"{sensor}: Normalized & {window}c Mean",
            f"{sensor}: {window}c Rolling Std",
            f"{sensor}: {window}c Rolling Slope",
            f"{sensor}: Deltas (1c & 5c)",
        ),
    )

    fig.add_trace(
        go.Scatter(x=sub["cycle"], y=sub[sensor], name="Normalized Raw", line=dict(color=CHART_PALETTE[4], width=1.5)),
        row=1,
        col=1,
    )
    rm_col = f"{sensor}_roll_mean_{window}"
    if rm_col in sub.columns:
        fig.add_trace(
            go.Scatter(x=sub["cycle"], y=sub[rm_col], name=f"Roll Mean {window}", line=dict(color=PALETTE["primary_blue"], width=2.5)),
            row=1,
            col=1,
        )

    rs_col = f"{sensor}_roll_std_{window}"
    if rs_col in sub.columns:
        fig.add_trace(
            go.Scatter(x=sub["cycle"], y=sub[rs_col], name=f"Roll Std {window}", line=dict(color=PALETTE["dark_navy"], width=2)),
            row=1,
            col=2,
        )

    sl_col = f"{sensor}_roll_slope_{window}"
    if sl_col in sub.columns:
        fig.add_trace(
            go.Scatter(x=sub["cycle"], y=sub[sl_col], name=f"Roll Slope {window}", line=dict(color=PALETTE["secondary_blue"], width=2)),
            row=2,
            col=1,
        )

    for (k, color) in [(1, PALETTE["primary_blue"]), (5, PALETTE["dark_navy"])]:
        d_col = f"{sensor}_delta_{k}"
        if d_col in sub.columns:
            fig.add_trace(
                go.Scatter(x=sub["cycle"], y=sub[d_col], name=f"Delta {k}", line=dict(color=color, width=1.8)),
                row=2,
                col=2,
            )

    fig.update_layout(hovermode="x unified", title_text=f"Causal Sensor Analytics Through Cycle {selected_cycle}")
    apply_plotly_theme(fig, height=600)
    st.plotly_chart(fig, use_container_width=True)

    fig_op = go.Figure(
        data=go.Scatter(
            x=sub["cycle"],
            y=sub["operating_condition"],
            mode="markers+lines",
            marker=dict(size=6, color=PALETTE["primary_blue"]),
            line=dict(color=PALETTE["secondary_blue"], width=1.2),
            name="Operating Condition",
        )
    )
    fig_op.update_layout(
        title="Operating Condition Regime Sequence (FD002 6-Regime Flight Profile)",
        xaxis_title="Operating Cycle",
        yaxis_title="Regime ID (0–5)",
    )
    apply_plotly_theme(fig_op, height=290)
    st.plotly_chart(fig_op, use_container_width=True)

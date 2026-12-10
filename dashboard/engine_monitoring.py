"""Engine Selection & Operating History page."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.styles import CHART_PALETTE, apply_plotly_theme, render_section_heading


def render_engine_monitoring_page(
    engine_id: int,
    selected_cycle: int,
    raw_history: pd.DataFrame,
    feat_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    retained_sensors: list[str],
) -> None:
    render_section_heading(
        f"Engine Selection & Operating History — Unit {engine_id}",
        f"Showing strictly causal telemetry from Cycle 1 through Cycle {selected_cycle} (zero future readings used).",
    )

    latest_pred = preds_df.iloc[-1]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observed Cycles Loaded", f"{len(raw_history)}")
    c2.metric("Current Operating Regime", f"Regime {int(latest_pred['operating_condition'])}")
    c3.metric("Distinct Regimes Visited", f"{preds_df['operating_condition'].nunique()} / 6")
    c4.metric("Active Sensor Channels", f"{len(retained_sensors)} / 21")

    st.subheader("Historical Sensor Degradation Trends (Regime-Normalized)")
    default_sensors = [s for s in ["sensor_4", "sensor_11", "sensor_17", "sensor_2"] if s in retained_sensors]
    if not default_sensors:
        default_sensors = retained_sensors[:3]

    chosen_sensors = st.multiselect(
        "Select Sensors to Plot Across Operating Cycles",
        options=retained_sensors,
        default=default_sensors[:3],
    )

    if chosen_sensors:
        fig = go.Figure()
        for idx, s in enumerate(chosen_sensors):
            color = CHART_PALETTE[idx % len(CHART_PALETTE)]
            fig.add_trace(
                go.Scatter(
                    x=feat_df["cycle"],
                    y=feat_df[s],
                    mode="lines",
                    name=f"{s} (normalized)",
                    line=dict(color=color, width=2),
                )
            )
        fig.update_layout(
            title=f"Unit {engine_id} Regime-Normalized Sensor History (Cycles 1–{selected_cycle})",
            xaxis_title="Operating Cycle",
            yaxis_title="Regime-Normalized Z-Score",
            hovermode="x unified",
        )
        apply_plotly_theme(fig, height=380)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Select one or more sensors above to view historical degradation trends.")

    st.subheader(f"Current Operational Settings & Sensor Readings (Cycle {selected_cycle})")
    settings_cols = ["unit_id", "cycle", "setting_1", "setting_2", "setting_3"]
    st.dataframe(raw_history.iloc[[-1]][settings_cols + retained_sensors], use_container_width=True, hide_index=True)

    st.subheader("Engine Degradation History")
    merged = raw_history[["unit_id", "cycle", "setting_1", "setting_2", "setting_3"]].merge(
        preds_df[["cycle", "operating_condition", "predicted_rul", "failure_probability", "health_status"]],
        on="cycle",
        how="left",
    )
    merged["predicted_rul"] = merged["predicted_rul"].round(2)
    merged["failure_probability"] = (merged["failure_probability"] * 100).round(2)
    merged = merged.rename(columns={"failure_probability": "failure_prob (%)"})
    st.dataframe(merged.sort_values("cycle", ascending=False), use_container_width=True, hide_index=True)

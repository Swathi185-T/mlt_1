"""Maintenance Alerts & Engineering Decision Support page."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from dashboard.components import render_health_badge
from dashboard.styles import render_section_heading


def render_maintenance_alerts_page(
    engine_id: int,
    selected_cycle: int,
    preds_df: pd.DataFrame,
    threshold: float,
    eval_artifacts: dict[str, Any],
    feat_df: pd.DataFrame,
    retained_sensors: list[str],
) -> None:
    render_section_heading(
        f"Predictive Maintenance Alerts — Unit {engine_id}",
        f"Model-generated decision support at Cycle {selected_cycle}.",
    )

    st.warning(
        "**DECISION-SUPPORT DISCLAIMER:** All alerts, risk categories, and inspection priorities below are "
        "**model-generated decision support** derived from simulated NASA C-MAPSS FD002 telemetry and are "
        "**NOT certified aviation maintenance instructions** or airworthiness directives."
    )

    latest = preds_df.iloc[-1]
    pred_rul = float(latest["predicted_rul"])
    fail_prob = float(latest["failure_probability"])
    status = str(latest["health_status"])
    fail_flag = fail_prob >= threshold

    render_health_badge(status)
    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    # Logical consistency between RUL health category and 30-cycle binary classifier
    if status == "Critical" or (fail_flag and pred_rul <= 45):
        priority = "HIGH / IMMEDIATE INSPECTION"
        action_text = (
            f"Predicted RUL ({pred_rul:.1f} cycles) and/or 30-cycle failure probability ({fail_prob:.1%} >= {threshold:.2f}) "
            "indicate imminent degradation risk. Schedule priority borescope inspection and high-pressure module diagnostics."
        )
    elif status == "Warning" or fail_flag:
        priority = "MODERATE / SCHEDULED MAINTENANCE WINDOW"
        action_text = (
            f"Engine is in the warning band (predicted RUL = {pred_rul:.1f} cycles; failure probability = {fail_prob:.1%}). "
            "Increase telemetry monitoring cadence and prepare maintenance slot before RUL drops below 30 cycles."
        )
    else:
        priority = "LOW / ROUTINE MONITORING"
        action_text = (
            f"Predicted RUL ({pred_rul:.1f} cycles > 80) and failure probability ({fail_prob:.1%} < {threshold:.2f}) "
            "remain within nominal operating limits."
        )

    c1, c2, c3 = st.columns(3)
    c1.metric("Engine ID", f"Unit {engine_id}")
    c2.metric("Predicted RUL", f"{pred_rul:.1f} cycles")
    c3.metric("Failure Probability", f"{fail_prob * 100:.1f}%")

    c4, c5 = st.columns(2)
    c4.metric("Health Status", status)
    c5.metric("30-Cycle Failure Alert", "YES" if fail_flag else "NO")

    st.subheader("Maintenance Priority & Alert Explanation")
    if status == "Critical":
        st.error(f"**Priority:** {priority}\n\n{action_text}")
    elif status == "Warning" or fail_flag:
        st.warning(f"**Priority:** {priority}\n\n{action_text}")
    else:
        st.info(f"**Priority:** {priority}\n\n{action_text}")

    st.subheader("Important Sensor Changes & Global SHAP Context")
    latest_feats = feat_df.iloc[-1]
    sensor_deviations = pd.DataFrame(
        {
            "sensor": retained_sensors,
            "normalized_z_value": [round(float(latest_feats[s]), 4) for s in retained_sensors],
            "abs_deviation": [round(abs(float(latest_feats[s])), 4) for s in retained_sensors],
            "roll_mean_10": [round(float(latest_feats.get(f"{s}_roll_mean_10", latest_feats[s])), 4) for s in retained_sensors],
            "roll_slope_10": [round(float(latest_feats.get(f"{s}_roll_slope_10", 0.0)), 4) for s in retained_sensors],
            "delta_5": [round(float(latest_feats.get(f"{s}_delta_5", 0.0)), 4) for s in retained_sensors],
        }
    ).sort_values("abs_deviation", ascending=False)

    if "shap_reg_sensor" in eval_artifacts:
        shap_s = eval_artifacts["shap_reg_sensor"].rename(columns={"mean_abs_shap": "global_shap_importance"})
        sensor_deviations = sensor_deviations.merge(shap_s, on="sensor", how="left")

    st.dataframe(sensor_deviations.head(10), use_container_width=True, hide_index=True)

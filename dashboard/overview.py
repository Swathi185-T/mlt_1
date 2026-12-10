"""Overview page for the Turbofan Engine Health Intelligence System."""

from __future__ import annotations

from typing import Any

import streamlit as st

from dashboard.components import render_health_badge
from dashboard.styles import PALETTE, render_html, render_section_heading


def render_overview_page(
    engine_id: int,
    selected_cycle: int,
    split_name: str,
    preds_df: Any,
    eval_artifacts: dict[str, Any],
    train_engine_count: int,
    test_engine_count: int,
    reg_model_name: str,
    clf_model_name: str,
) -> None:
    render_section_heading(
        "Fleet & Engine Overview",
        "Real-time causal health telemetry, RUL estimation, and verified benchmark performance on NASA C-MAPSS FD002.",
    )

    latest = preds_df.iloc[-1]
    pred_rul = float(latest["predicted_rul"])
    fail_prob = float(latest["failure_probability"])
    status = str(latest["health_status"])
    fail_flag = int(latest["failure_within_30_cycles_pred"])
    regime_id = int(latest["operating_condition"])

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Training Engines", f"{train_engine_count}")
    c2.metric("Total Test Engines", f"{test_engine_count}")
    c3.metric("Selected Engine", f"Unit {engine_id} ({'Test' if split_name.startswith('Test') else 'Train'})")

    k1, k2, k3 = st.columns(3)
    k1.metric("Current Operating Cycle", f"Cycle {selected_cycle} (Regime {regime_id})")
    k2.metric("Predicted RUL", f"{pred_rul:.1f} cycles")
    k3.metric("Failure Probability (<=30 cyc)", f"{fail_prob * 100:.1f}% ({'ALERT' if fail_flag == 1 else 'NOMINAL'})")

    status_desc = {
        "Healthy": "Predicted RUL > 80 cycles — Engine operating within nominal degradation bounds.",
        "Warning": "30 <= Predicted RUL <= 80 cycles — Progressive degradation detected; plan maintenance window.",
        "Critical": "Predicted RUL < 30 cycles — Imminent failure horizon reached; prioritize inspection.",
    }.get(status, "")
    render_health_badge(status, subtitle=status_desc)

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        eval_sum = eval_artifacts.get("eval_summary", {})
        best_reg = eval_sum.get("best_regression_model", reg_model_name)
        best_clf = eval_sum.get("best_classification_model", clf_model_name)
        reg_m = eval_sum.get("best_regression_test_metrics_capped", {})
        clf_m = eval_sum.get("best_classification_test_metrics", {})

        render_html(
            f"""
            <div class="aero-card">
                <div style="font-weight:700;color:{PALETTE['dark_navy']};margin-bottom:0.5rem;">
                    Verified Official Test Performance (259 Engines)
                </div>
                <div style="font-size:0.9rem;line-height:1.6;color:{PALETTE['text_primary']};">
                    <b>Best RUL Regressor:</b> <code>{best_reg}</code><br/>
                    • RMSE: <b>{reg_m.get('rmse', 0):.3f}</b> &nbsp;|&nbsp;
                      MAE: <b>{reg_m.get('mae', 0):.3f}</b> &nbsp;|&nbsp;
                      R²: <b>{reg_m.get('r2', 0):.4f}</b> &nbsp;|&nbsp;
                      NASA Score: <b>{reg_m.get('nasa_score_total', 0):.2f}</b><br/><br/>
                    <b>Best Failure Classifier:</b> <code>{best_clf}</code> (CV Threshold: <code>{clf_m.get('threshold', 0.45):.2f}</code>)<br/>
                    • Accuracy: <b>{clf_m.get('accuracy', 0)*100:.2f}%</b> &nbsp;|&nbsp;
                      Precision: <b>{clf_m.get('precision', 0)*100:.2f}%</b> &nbsp;|&nbsp;
                      Recall: <b>{clf_m.get('recall', 0)*100:.2f}%</b> &nbsp;|&nbsp;
                      PR-AUC: <b>{clf_m.get('pr_auc', 0):.4f}</b>
                </div>
            </div>
            """
        )

    with col_b:
        val_info = eval_artifacts.get("dataset_validation", {}).get("validation", {})
        render_html(
            f"""
            <div class="aero-card">
                <div style="font-weight:700;color:{PALETTE['dark_navy']};margin-bottom:0.5rem;">
                    Dataset & Pipeline Architecture Summary
                </div>
                <div style="font-size:0.9rem;line-height:1.6;color:{PALETTE['text_primary']};">
                    • <b>Dataset:</b> NASA C-MAPSS FD002 ({val_info.get('train_rows', 53759):,} train rows, {val_info.get('test_rows', 33991):,} test rows)<br/>
                    • <b>Operating Conditions:</b> {val_info.get('distinct_rounded_operating_regimes', 6)} flight regimes (altitude, Mach, TRA)<br/>
                    • <b>Preprocessing:</b> 17 informative sensors retained (4 constant-within-regime dropped), per-regime StandardScaler<br/>
                    • <b>Causal Features:</b> 273 rolling mean/std/slope, lag, and delta features → 35 RFE-selected features<br/>
                    • <b>Health Rules:</b> Healthy (&gt;80), Warning (30–80), Critical (&lt;30)
                </div>
            </div>
            """
        )

"""Turbofan Engine Health Intelligence System — Main Streamlit Application."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.about_project import render_about_project_page
from dashboard.components import (
    compute_true_rul_series,
    get_datasets,
    get_evaluation_artifacts,
    get_predictor,
)
from dashboard.engine_monitoring import render_engine_monitoring_page
from dashboard.explainability import render_explainability_page
from dashboard.failure_prediction import render_failure_prediction_page
from dashboard.maintenance_alerts import render_maintenance_alerts_page
from dashboard.model_comparison import render_model_comparison_page
from dashboard.overview import render_overview_page
from dashboard.rul_prediction import render_rul_prediction_page
from dashboard.sensor_analysis import render_sensor_analysis_page
from dashboard.styles import inject_global_css, render_top_header
from src.utils.paths import load_configs

st.set_page_config(
    page_title="Turbofan Engine Health Intelligence System",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_ITEMS = [
    "🏠 Overview",
    "✈️ Engine Selection & History",
    "📈 RUL Prediction",
    "⚠️ Failure Prediction",
    "🛰️ Sensor Monitoring",
    "📊 Model Comparison",
    "🔍 Explainable AI",
    "🛠️ Maintenance Alerts",
    "📘 About Project",
]


def main() -> None:
    inject_global_css()

    try:
        predictor = get_predictor()
        train_df, test_df, rul_df = get_datasets()
        eval_artifacts = get_evaluation_artifacts()
        main_cfg = load_configs(PROJECT_ROOT)["main"]
    except FileNotFoundError as exc:
        st.error(
            f"Required project artifact or dataset file is missing: {exc}\n\n"
            "Run `python scripts/run_pipeline.py` to generate all processed data and trained models."
        )
        st.stop()
    except Exception as exc:
        st.error(f"Initialization error: {exc}")
        st.stop()

    train_engine_count = int(train_df["unit_id"].nunique())
    test_engine_count = int(test_df["unit_id"].nunique())

    render_top_header(
        train_engines=train_engine_count,
        test_engines=test_engine_count,
        reg_model_count=len(predictor.reg_models),
        clf_model_count=len(predictor.clf_models),
    )

    with st.sidebar:
        st.header("Navigation")
        page = st.radio("Select Module", options=NAV_ITEMS, label_visibility="collapsed")

        st.divider()
        st.header("Engine & Cycle Controls")
        split_name = st.selectbox(
            "Dataset Split",
            options=["Test (Held-out FD002)", "Train (FD002 Run-to-Failure)"],
        )
        active_df = test_df if split_name.startswith("Test") else train_df
        unit_ids = sorted(active_df["unit_id"].unique().tolist())

        engine_id = st.selectbox("Engine ID (`unit_id`)", options=unit_ids, index=0)
        full_engine_df = active_df[active_df["unit_id"] == engine_id].sort_values("cycle").reset_index(drop=True)
        max_cycle = int(full_engine_df["cycle"].max())
        min_cycle = int(full_engine_df["cycle"].min())

        if max_cycle <= min_cycle:
            selected_cycle = max_cycle
            st.info(f"Only 1 cycle ({max_cycle}) available for Engine {engine_id}.")
        else:
            selected_cycle = st.slider(
                "Current Operating Cycle",
                min_value=min_cycle,
                max_value=max_cycle,
                value=max_cycle,
                help="Strictly causal: uses only readings from Cycle 1 up to the selected cycle.",
            )

        st.divider()
        st.header("Model Selection")
        reg_options = sorted(predictor.reg_models.keys())
        default_reg_idx = reg_options.index(predictor.default_reg_model) if predictor.default_reg_model in reg_options else 0
        reg_model_name = st.selectbox("RUL Regression Model", options=reg_options, index=default_reg_idx)

        clf_options = sorted(predictor.clf_models.keys())
        default_clf_idx = clf_options.index(predictor.default_clf_model) if predictor.default_clf_model in clf_options else 0
        clf_model_name = st.selectbox("Failure Classification Model", options=clf_options, index=default_clf_idx)

        default_th = float(predictor.thresholds.get(clf_model_name, 0.5))
        threshold = st.slider(
            "Failure Probability Threshold",
            min_value=0.10,
            max_value=0.90,
            value=round(default_th, 2),
            step=0.05,
        )

    # Strictly causal slice: NEVER use future sensor readings past selected_cycle
    raw_history = full_engine_df[full_engine_df["cycle"] <= selected_cycle].copy()
    if raw_history.empty:
        st.error("Invalid cycle selection: no sensor history available.")
        st.stop()

    try:
        feat_df, X_reg, X_clf = predictor.transform_history(raw_history)
        preds_df = predictor.predict_engine_trajectory(
            raw_history,
            reg_model_name=reg_model_name,
            clf_model_name=clf_model_name,
            threshold=threshold,
        )
        true_rul_series = compute_true_rul_series(raw_history, split_name, rul_df, full_engine_df)
    except Exception as exc:
        st.error(f"Inference pipeline failed for Engine {engine_id} at Cycle {selected_cycle}: {exc}")
        st.stop()

    retained_sensors = list(predictor.preprocessor.retained_sensors_)
    rul_cap = int(main_cfg["rul"]["cap"])

    if page == NAV_ITEMS[0]:
        render_overview_page(
            engine_id=engine_id,
            selected_cycle=selected_cycle,
            split_name=split_name,
            preds_df=preds_df,
            eval_artifacts=eval_artifacts,
            train_engine_count=train_engine_count,
            test_engine_count=test_engine_count,
            reg_model_name=reg_model_name,
            clf_model_name=clf_model_name,
        )
    elif page == NAV_ITEMS[1]:
        render_engine_monitoring_page(
            engine_id=engine_id,
            selected_cycle=selected_cycle,
            raw_history=raw_history,
            feat_df=feat_df,
            preds_df=preds_df,
            retained_sensors=retained_sensors,
        )
    elif page == NAV_ITEMS[2]:
        render_rul_prediction_page(
            engine_id=engine_id,
            selected_cycle=selected_cycle,
            preds_df=preds_df,
            true_rul_series=true_rul_series,
            reg_model_name=reg_model_name,
            rul_cap=rul_cap,
        )
    elif page == NAV_ITEMS[3]:
        render_failure_prediction_page(
            engine_id=engine_id,
            selected_cycle=selected_cycle,
            preds_df=preds_df,
            clf_model_name=clf_model_name,
            threshold=threshold,
            true_rul_series=true_rul_series,
            eval_artifacts=eval_artifacts,
        )
    elif page == NAV_ITEMS[4]:
        render_sensor_analysis_page(
            engine_id=engine_id,
            selected_cycle=selected_cycle,
            raw_history=raw_history,
            feat_df=feat_df,
            retained_sensors=retained_sensors,
        )
    elif page == NAV_ITEMS[5]:
        render_model_comparison_page(eval_artifacts=eval_artifacts)
    elif page == NAV_ITEMS[6]:
        render_explainability_page(
            engine_id=engine_id,
            selected_cycle=selected_cycle,
            predictor=predictor,
            X_reg_row=X_reg,
            X_clf_row=X_clf,
            preds_df=preds_df,
            reg_model_name=reg_model_name,
            clf_model_name=clf_model_name,
            eval_artifacts=eval_artifacts,
        )
    elif page == NAV_ITEMS[7]:
        render_maintenance_alerts_page(
            engine_id=engine_id,
            selected_cycle=selected_cycle,
            preds_df=preds_df,
            threshold=threshold,
            eval_artifacts=eval_artifacts,
            feat_df=feat_df,
            retained_sensors=retained_sensors,
        )
    elif page == NAV_ITEMS[8]:
        render_about_project_page(eval_artifacts=eval_artifacts)


if __name__ == "__main__":
    main()

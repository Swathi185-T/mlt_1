"""Official test-set evaluation and comparison across all regression & classification models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.classification_metrics import (
    evaluate_classification,
    sweep_classification_thresholds,
)
from src.evaluation.regression_metrics import evaluate_regression
from src.utils.artifact_manager import load_joblib, load_json, save_json
from src.utils.logging_config import get_logger
from src.utils.paths import resolve_path
from src.visualization.evaluation_plots import (
    plot_class_imbalance_and_thresholds,
    plot_model_comparisons_and_diagnostics,
)

logger = get_logger(__name__)


def run_evaluation(
    main_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    root: Path,
) -> dict[str, Any]:
    """Evaluate all saved models on the official held-out FD002 test set."""
    processed_dir = resolve_path(main_cfg["paths"]["data_processed"], root)
    models_dir = resolve_path(main_cfg["paths"]["models_dir"], root)
    prep_dir = models_dir / "preprocessing"
    reg_dir = models_dir / "regression"
    clf_dir = models_dir / "classification"
    tables_dir = resolve_path(main_cfg["paths"]["tables_dir"], root)
    reports_dir = resolve_path(main_cfg["paths"]["reports_dir"], root)
    preds_dir = resolve_path(main_cfg["paths"]["predictions_dir"], root)
    fig_dir = resolve_path(main_cfg["paths"]["figures_dir"], root) / "evaluation"

    test_feat = pd.read_parquet(processed_dir / "test_features.parquet")
    train_feat = pd.read_parquet(processed_dir / "train_features.parquet")
    fe = load_joblib(prep_dir / "fd002_feature_engineer.joblib")
    reg_selector = load_joblib(prep_dir / "feature_selector_regression.joblib")
    clf_selector = load_joblib(prep_dir / "feature_selector_classification.joblib")
    manifest = load_json(reports_dir / "training_manifest.json")

    feature_cols = list(fe.feature_columns_)
    # Official evaluation uses the last observed cycle of each of the 259 test engines
    test_last = test_feat.sort_values(["unit_id", "cycle"]).groupby("unit_id", sort=True).tail(1).reset_index(drop=True)

    X_test_reg_last = reg_selector.transform(test_last[feature_cols])
    X_test_clf_last = clf_selector.transform(test_last[feature_cols])
    X_test_reg_all = reg_selector.transform(test_feat[feature_cols])
    X_test_clf_all = clf_selector.transform(test_feat[feature_cols])

    y_last_capped = test_last["RUL_capped"].to_numpy(dtype=float)
    y_last_uncapped = test_last["RUL"].to_numpy(dtype=float)
    y_last_clf = test_last["failure_within_30_cycles"].to_numpy(dtype=int)

    y_all_capped = test_feat["RUL_capped"].to_numpy(dtype=float)
    y_all_clf = test_feat["failure_within_30_cycles"].to_numpy(dtype=int)

    # Regression evaluation
    reg_rows_last = []
    reg_rows_uncapped = []
    reg_rows_all = []
    reg_preds_last: dict[str, np.ndarray] = {}

    for model_path in sorted(reg_dir.glob("*.joblib")):
        name = model_path.stem
        est = load_joblib(model_path)
        p_last = np.clip(est.predict(X_test_reg_last), 0.0, None)
        p_all = np.clip(est.predict(X_test_reg_all), 0.0, None)
        reg_preds_last[name] = p_last

        m_capped = evaluate_regression(y_last_capped, p_last)
        m_uncapped = evaluate_regression(y_last_uncapped, p_last)
        m_all = evaluate_regression(y_all_capped, p_all)

        reg_rows_last.append({"model": name, **m_capped})
        reg_rows_uncapped.append({"model": name, **m_uncapped})
        reg_rows_all.append({"model": name, **m_all})

    reg_test_df = pd.DataFrame(reg_rows_last).sort_values("rmse").reset_index(drop=True)
    reg_uncapped_df = pd.DataFrame(reg_rows_uncapped).sort_values("rmse").reset_index(drop=True)
    reg_all_df = pd.DataFrame(reg_rows_all).sort_values("rmse").reset_index(drop=True)

    reg_test_df.to_csv(tables_dir / "regression_test_comparison.csv", index=False)
    reg_uncapped_df.to_csv(tables_dir / "regression_test_uncapped_comparison.csv", index=False)
    reg_all_df.to_csv(tables_dir / "regression_test_all_cycles_comparison.csv", index=False)

    # Classification evaluation using CV-derived optimal thresholds (no test tuning!)
    opt_thresholds = manifest.get("optimal_thresholds", {})
    clf_rows_last = []
    clf_rows_all = []
    clf_probs_last: dict[str, np.ndarray] = {}

    for model_path in sorted(clf_dir.glob("*.joblib")):
        name = model_path.stem
        est = load_joblib(model_path)
        th = float(opt_thresholds.get(name, 0.5))
        prob_last = est.predict_proba(X_test_clf_last)[:, 1]
        prob_all = est.predict_proba(X_test_clf_all)[:, 1]
        clf_probs_last[name] = prob_last

        m_last = evaluate_classification(y_last_clf, prob_last, threshold=th)
        m_all = evaluate_classification(y_all_clf, prob_all, threshold=th)
        clf_rows_last.append({"model": name, **{k: v for k, v in m_last.items() if k != "confusion_matrix"}})
        clf_rows_all.append({"model": name, **{k: v for k, v in m_all.items() if k != "confusion_matrix"}})

    clf_test_df = pd.DataFrame(clf_rows_last).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    clf_all_df = pd.DataFrame(clf_rows_all).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    clf_test_df.to_csv(tables_dir / "classification_test_comparison.csv", index=False)
    clf_all_df.to_csv(tables_dir / "classification_test_all_cycles_comparison.csv", index=False)

    best_reg_name = str(reg_test_df.iloc[0]["model"])
    best_clf_name = str(clf_test_df.iloc[0]["model"])
    best_th = float(opt_thresholds.get(best_clf_name, 0.5))

    # Save test predictions for all 259 engines
    test_pred_table = pd.DataFrame(
        {
            "unit_id": test_last["unit_id"],
            "last_observed_cycle": test_last["cycle"],
            "actual_rul_uncapped": y_last_uncapped,
            "actual_rul_capped": y_last_capped,
            "actual_failure_within_30": y_last_clf,
            "predicted_rul_best": reg_preds_last[best_reg_name],
            "failure_prob_best": clf_probs_last[best_clf_name],
            "predicted_failure_best": (clf_probs_last[best_clf_name] >= best_th).astype(int),
        }
    )
    test_pred_table.to_csv(preds_dir / "test_last_cycle_predictions.csv", index=False)

    # Save per-model test predictions/probabilities for dashboard confusion matrix & PR curves
    pd.DataFrame(
        {
            "unit_id": test_last["unit_id"],
            "actual_rul_capped": y_last_capped,
            "actual_rul_uncapped": y_last_uncapped,
            **reg_preds_last,
        }
    ).to_csv(preds_dir / "test_last_cycle_regression_predictions.csv", index=False)

    pd.DataFrame(
        {
            "unit_id": test_last["unit_id"],
            "actual_failure_within_30": y_last_clf,
            **clf_probs_last,
        }
    ).to_csv(preds_dir / "test_last_cycle_probabilities.csv", index=False)

    # Generate Step 8 & 9 visualizations
    oof_clf_df = pd.read_parquet(preds_dir / "oof_classification_predictions.parquet")
    th_grid = model_cfg["classification"]["threshold_grid"]
    _, th_records = sweep_classification_thresholds(
        oof_clf_df["failure_within_30_cycles"].to_numpy(dtype=int),
        oof_clf_df[best_clf_name].to_numpy(dtype=float),
        min_thresh=float(th_grid["min"]),
        max_thresh=float(th_grid["max"]),
        step=float(th_grid["step"]),
        min_target_recall=float(model_cfg["classification"].get("min_target_recall", 0.85)),
    )
    pd.DataFrame([{k: v for k, v in r.items() if k != "confusion_matrix"} for r in th_records]).to_csv(
        tables_dir / "threshold_sweep_results.csv", index=False
    )

    plot_class_imbalance_and_thresholds(
        y_train_clf=train_feat["failure_within_30_cycles"].to_numpy(dtype=int),
        oof_probs=oof_clf_df[best_clf_name].to_numpy(dtype=float),
        threshold_records=th_records,
        optimal_threshold=best_th,
        best_clf_name=best_clf_name,
        output_dir=fig_dir,
    )

    reg_cv_folds = pd.read_csv(tables_dir / "regression_cv_folds.csv")
    clf_cv_folds = pd.read_csv(tables_dir / "classification_cv_folds.csv")
    plot_model_comparisons_and_diagnostics(
        reg_test_df=reg_test_df,
        clf_test_df=clf_test_df,
        reg_cv_folds=reg_cv_folds,
        clf_cv_folds=clf_cv_folds,
        y_test_rul_capped=y_last_capped,
        best_reg_preds=reg_preds_last[best_reg_name],
        best_reg_name=best_reg_name,
        y_test_clf=y_last_clf,
        test_probs_map=clf_probs_last,
        best_clf_name=best_clf_name,
        best_threshold=best_th,
        output_dir=fig_dir,
    )

    eval_summary = {
        "best_regression_model": best_reg_name,
        "best_regression_test_metrics_capped": reg_test_df.iloc[0].to_dict(),
        "best_regression_test_metrics_uncapped": reg_uncapped_df[reg_uncapped_df["model"] == best_reg_name].iloc[0].to_dict(),
        "best_classification_model": best_clf_name,
        "best_classification_threshold": best_th,
        "best_classification_test_metrics": clf_test_df.iloc[0].to_dict(),
    }
    save_json(eval_summary, reports_dir / "evaluation_summary.json")
    logger.info(
        "Evaluation complete. Best Test Regression: %s (RMSE=%.3f, NASA=%.1f) | Best Test Classification: %s (PR-AUC=%.3f, Recall=%.3f)",
        best_reg_name,
        float(reg_test_df.iloc[0]["rmse"]),
        float(reg_test_df.iloc[0]["nasa_score_total"]),
        best_clf_name,
        float(clf_test_df.iloc[0]["pr_auc"]),
        float(clf_test_df.iloc[0]["recall"]),
    )
    return eval_summary

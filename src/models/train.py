"""Training, GroupKFold cross-validation, threshold tuning, and ablation study runner."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.load_data import load_fd002_raw
from src.evaluation.classification_metrics import (
    evaluate_classification,
    sweep_classification_thresholds,
)
from src.evaluation.regression_metrics import evaluate_regression
from src.features.feature_pipeline import FD002FeatureEngineer
from src.models.classification_models import build_classification_model
from src.models.regression_models import build_regression_model
from src.models.stacking_models import GroupStackingClassifier, GroupStackingRegressor
from src.models.tuning import tune_classification_models, tune_regression_models
from src.preprocessing.preprocessing_pipeline import FD002Preprocessor
from src.preprocessing.rul_labeling import add_test_rul_labels, add_training_rul_labels
from src.selection.feature_selector import FoldFeatureSelector
from src.utils.artifact_manager import load_joblib, load_json, save_joblib, save_json
from src.utils.logging_config import get_logger
from src.utils.paths import resolve_path
from src.validation.group_split import create_group_kfold_splits
from src.validation.leakage_checks import (
    assert_no_engine_overlap,
    assert_no_target_leakage_in_features,
)

logger = get_logger(__name__)


def _fit_predict_regression_cv(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    model_params: dict[str, dict[str, Any]],
    main_cfg: dict[str, Any],
    feature_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    fs_method: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Run leakage-safe 5-fold GroupKFold CV for all enabled regression models."""
    seed = int(main_cfg["project"]["random_seed"])
    n_jobs = int(model_cfg["training"].get("n_jobs", -1))
    stack_cfg = model_cfg["regression"]["stacking"]

    y_all = train_df["RUL_capped"].to_numpy(dtype=float)
    groups_all = train_df["unit_id"].to_numpy()

    enabled_models = [name for name, c in model_cfg["regression"]["models"].items() if c.get("enabled", False)]
    all_model_names = list(enabled_models) + (["stacking"] if stack_cfg.get("enabled", False) else [])

    oof_preds: dict[str, np.ndarray] = {m: np.zeros(len(train_df), dtype=float) for m in all_model_names}
    fold_records: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        logger.info("Regression CV fold %d/%d started...", fold_idx + 1, len(splits))
        assert_no_engine_overlap(train_df.iloc[tr_idx], train_df.iloc[va_idx])
        X_tr_raw = train_df.iloc[tr_idx][feature_cols]
        y_tr = y_all[tr_idx]
        g_tr = groups_all[tr_idx]
        X_va_raw = train_df.iloc[va_idx][feature_cols]
        y_va = y_all[va_idx]

        selector = FoldFeatureSelector.from_config("regression", feature_cfg, method_override=fs_method, random_state=seed)
        X_tr = selector.fit_transform(X_tr_raw, y_tr)
        X_va = selector.transform(X_va_raw)

        for name in enabled_models:
            t0 = time.perf_counter()
            est = build_regression_model(name, model_params.get(name, {}), random_state=seed, n_jobs=n_jobs)
            est.fit(X_tr, y_tr)
            train_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            preds = np.clip(est.predict(X_va), 0.0, None)
            infer_time = time.perf_counter() - t1

            oof_preds[name][va_idx] = preds
            metrics = evaluate_regression(y_va, preds)
            logger.info("  [Reg Fold %d] %-14s RMSE=%.3f (%.2fs)", fold_idx + 1, name, metrics["rmse"], train_time)
            fold_records.append(
                {
                    "fold": fold_idx,
                    "model": name,
                    "n_features": X_tr.shape[1],
                    "train_time_s": round(train_time, 3),
                    "infer_time_s": round(infer_time, 4),
                    **metrics,
                }
            )

        if stack_cfg.get("enabled", False):
            base_specs = [(b, model_params.get(b, {})) for b in stack_cfg["base_models"] if b in enabled_models]
            t0 = time.perf_counter()
            stacker = GroupStackingRegressor(
                base_specs=base_specs,
                meta_alpha=float(stack_cfg["meta_params"].get("alpha", 10.0)),
                cv_splits=int(stack_cfg.get("cv_splits", 5)),
                random_state=seed,
                n_jobs=n_jobs,
            )
            stacker.fit(X_tr, y_tr, groups=g_tr)
            train_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            preds = np.clip(stacker.predict(X_va), 0.0, None)
            infer_time = time.perf_counter() - t1

            oof_preds["stacking"][va_idx] = preds
            metrics = evaluate_regression(y_va, preds)
            fold_records.append(
                {
                    "fold": fold_idx,
                    "model": "stacking",
                    "n_features": X_tr.shape[1],
                    "train_time_s": round(train_time, 3),
                    "infer_time_s": round(infer_time, 4),
                    **metrics,
                }
            )

    fold_df = pd.DataFrame(fold_records)
    summary_rows = []
    for name in all_model_names:
        sub = fold_df[fold_df["model"] == name]
        oof_m = evaluate_regression(y_all, oof_preds[name])
        summary_rows.append(
            {
                "model": name,
                "cv_rmse_mean": float(sub["rmse"].mean()),
                "cv_rmse_std": float(sub["rmse"].std()),
                "cv_mae_mean": float(sub["mae"].mean()),
                "cv_r2_mean": float(sub["r2"].mean()),
                "oof_rmse": oof_m["rmse"],
                "oof_mae": oof_m["mae"],
                "oof_r2": oof_m["r2"],
                "oof_nasa_score_total": oof_m["nasa_score_total"],
                "mean_train_time_s": float(sub["train_time_s"].mean()),
            }
        )
    summary_df = pd.DataFrame(summary_rows).sort_values("oof_rmse").reset_index(drop=True)
    return fold_df, summary_df, oof_preds


def _fit_predict_classification_cv(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    model_params: dict[str, dict[str, Any]],
    main_cfg: dict[str, Any],
    feature_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    fs_method: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], dict[str, float]]:
    """Run leakage-safe 5-fold GroupKFold CV for all enabled classification models."""
    seed = int(main_cfg["project"]["random_seed"])
    n_jobs = int(model_cfg["training"].get("n_jobs", -1))
    clf_section = model_cfg["classification"]
    stack_cfg = clf_section["stacking"]
    th_grid = clf_section["threshold_grid"]
    min_recall = float(clf_section.get("min_target_recall", 0.85))

    y_all = train_df["failure_within_30_cycles"].to_numpy(dtype=int)
    groups_all = train_df["unit_id"].to_numpy()

    enabled_models = [name for name, c in clf_section["models"].items() if c.get("enabled", False)]
    all_model_names = list(enabled_models) + (["stacking"] if stack_cfg.get("enabled", False) else [])

    oof_probs: dict[str, np.ndarray] = {m: np.zeros(len(train_df), dtype=float) for m in all_model_names}
    fold_records: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        logger.info("Classification CV fold %d/%d started...", fold_idx + 1, len(splits))
        assert_no_engine_overlap(train_df.iloc[tr_idx], train_df.iloc[va_idx])
        X_tr_raw = train_df.iloc[tr_idx][feature_cols]
        y_tr = y_all[tr_idx]
        g_tr = groups_all[tr_idx]
        X_va_raw = train_df.iloc[va_idx][feature_cols]
        y_va = y_all[va_idx]

        selector = FoldFeatureSelector.from_config("classification", feature_cfg, method_override=fs_method, random_state=seed)
        X_tr = selector.fit_transform(X_tr_raw, y_tr)
        X_va = selector.transform(X_va_raw)

        for name in enabled_models:
            t0 = time.perf_counter()
            est = build_classification_model(name, model_params.get(name, {}), y_train=y_tr, random_state=seed, n_jobs=n_jobs)
            est.fit(X_tr, y_tr)
            train_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            probs = est.predict_proba(X_va)[:, 1]
            infer_time = time.perf_counter() - t1

            oof_probs[name][va_idx] = probs
            metrics = evaluate_classification(y_va, probs, threshold=0.5)
            logger.info("  [Clf Fold %d] %-19s PR-AUC=%.3f (%.2fs)", fold_idx + 1, name, metrics["pr_auc"], train_time)
            fold_records.append(
                {
                    "fold": fold_idx,
                    "model": name,
                    "n_features": X_tr.shape[1],
                    "train_time_s": round(train_time, 3),
                    "infer_time_s": round(infer_time, 4),
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "f2": metrics["f2"],
                    "roc_auc": metrics["roc_auc"],
                    "pr_auc": metrics["pr_auc"],
                }
            )

        if stack_cfg.get("enabled", False):
            base_specs = [(b, model_params.get(b, {})) for b in stack_cfg["base_models"] if b in enabled_models]
            t0 = time.perf_counter()
            stacker = GroupStackingClassifier(
                base_specs=base_specs,
                meta_C=float(stack_cfg["meta_params"].get("C", 1.0)),
                cv_splits=int(stack_cfg.get("cv_splits", 5)),
                random_state=seed,
                n_jobs=n_jobs,
            )
            stacker.fit(X_tr, y_tr, groups=g_tr)
            train_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            probs = stacker.predict_proba(X_va)[:, 1]
            infer_time = time.perf_counter() - t1

            oof_probs["stacking"][va_idx] = probs
            metrics = evaluate_classification(y_va, probs, threshold=0.5)
            fold_records.append(
                {
                    "fold": fold_idx,
                    "model": "stacking",
                    "n_features": X_tr.shape[1],
                    "train_time_s": round(train_time, 3),
                    "infer_time_s": round(infer_time, 4),
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "f2": metrics["f2"],
                    "roc_auc": metrics["roc_auc"],
                    "pr_auc": metrics["pr_auc"],
                }
            )

    fold_df = pd.DataFrame(fold_records)
    summary_rows = []
    best_thresholds: dict[str, float] = {}
    for name in all_model_names:
        best_th, _ = sweep_classification_thresholds(
            y_all,
            oof_probs[name],
            min_thresh=float(th_grid["min"]),
            max_thresh=float(th_grid["max"]),
            step=float(th_grid["step"]),
            min_target_recall=min_recall,
        )
        best_thresholds[name] = best_th
        m_def = evaluate_classification(y_all, oof_probs[name], threshold=0.5)
        m_opt = evaluate_classification(y_all, oof_probs[name], threshold=best_th)
        sub = fold_df[fold_df["model"] == name]
        summary_rows.append(
            {
                "model": name,
                "optimal_threshold": best_th,
                "oof_roc_auc": m_opt["roc_auc"],
                "oof_pr_auc": m_opt["pr_auc"],
                "oof_f1_at_0.5": m_def["f1"],
                "oof_recall_at_0.5": m_def["recall"],
                "oof_precision_at_opt": m_opt["precision"],
                "oof_recall_at_opt": m_opt["recall"],
                "oof_f1_at_opt": m_opt["f1"],
                "oof_f2_at_opt": m_opt["f2"],
                "oof_accuracy_at_opt": m_opt["accuracy"],
                "mean_train_time_s": float(sub["train_time_s"].mean()),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("oof_pr_auc", ascending=False).reset_index(drop=True)
    return fold_df, summary_df, oof_probs, best_thresholds


def run_ablation_experiments(
    train_feat: pd.DataFrame,
    raw_sensor_cols: list[str],
    all_feature_cols: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    main_cfg: dict[str, Any],
    feature_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    tables_dir: Path,
) -> pd.DataFrame:
    """Execute Experiments 1, 2, and 4 using identical GroupKFold splits."""
    seed = int(main_cfg["project"]["random_seed"])
    n_jobs = int(model_cfg["training"].get("n_jobs", -1))
    y_all = train_feat["RUL_capped"].to_numpy(dtype=float)

    ablation_rows: list[dict[str, Any]] = []

    # Experiment 1: Raw sensors vs Engineered features (LightGBM & Ridge)
    for exp_label, cols_subset, fs_mode in [
        ("Exp1_Raw_Normalized_Sensors_Only", raw_sensor_cols, "all"),
        ("Exp1_Engineered_Rolling_Lag_Slope_Delta", all_feature_cols, "rfe_after_corr"),
    ]:
        for m_name in ["ridge", "lightgbm"]:
            params = dict(model_cfg["regression"]["models"][m_name].get("params", {}))
            oof = np.zeros(len(train_feat), dtype=float)
            for tr_idx, va_idx in splits:
                sel = FoldFeatureSelector.from_config("regression", feature_cfg, method_override=fs_mode, random_state=seed)
                X_tr = sel.fit_transform(train_feat.iloc[tr_idx][cols_subset], y_all[tr_idx])
                X_va = sel.transform(train_feat.iloc[va_idx][cols_subset])
                est = build_regression_model(m_name, params, random_state=seed, n_jobs=n_jobs)
                est.fit(X_tr, y_all[tr_idx])
                oof[va_idx] = np.clip(est.predict(X_va), 0.0, None)
            m = evaluate_regression(y_all, oof)
            ablation_rows.append({"experiment": exp_label, "variant": m_name, "n_features": X_tr.shape[1], **m})

    # Experiment 2: Normalization approaches (StandardScaler vs MinMaxScaler within operating conditions)
    raw_train, _, _ = load_fd002_raw(main_cfg)
    raw_train = add_training_rul_labels(
        raw_train,
        rul_cap=int(main_cfg["rul"]["cap"]),
        failure_horizon=int(main_cfg["rul"]["failure_horizon_cycles"]),
    )
    for scaler_name in feature_cfg["preprocessing"]["candidate_scalers"]:
        oof = np.zeros(len(raw_train), dtype=float)
        for tr_idx, va_idx in splits:
            prep = FD002Preprocessor.from_configs(main_cfg, feature_cfg, scaler_override=scaler_name)
            tr_p = prep.fit_transform(raw_train.iloc[tr_idx])
            va_p = prep.transform(raw_train.iloc[va_idx])
            fe = FD002FeatureEngineer.from_config(prep.retained_sensors_, feature_cfg)
            tr_f = fe.transform(tr_p)
            va_f = fe.transform(va_p)
            cols = fe.feature_columns_
            est = build_regression_model("lightgbm", model_cfg["regression"]["models"]["lightgbm"]["params"], random_state=seed, n_jobs=n_jobs)
            est.fit(tr_f[cols], tr_f["RUL_capped"].to_numpy(dtype=float))
            oof[va_idx] = np.clip(est.predict(va_f[cols]), 0.0, None)
        m = evaluate_regression(raw_train["RUL_capped"].to_numpy(dtype=float), oof)
        ablation_rows.append({"experiment": "Exp2_Normalization_Comparison", "variant": f"LightGBM_{scaler_name}", "n_features": len(cols), **m})

    # Experiment 4: Feature Selection Methods (All, Correlation, Mutual Info, RFE, PCA)
    for fs_method in ["all", "correlation", "mutual_info", "rfe_after_corr", "pca"]:
        oof = np.zeros(len(train_feat), dtype=float)
        feat_count = 0
        for tr_idx, va_idx in splits:
            sel = FoldFeatureSelector.from_config("regression", feature_cfg, method_override=fs_method, random_state=seed)
            X_tr = sel.fit_transform(train_feat.iloc[tr_idx][all_feature_cols], y_all[tr_idx])
            X_va = sel.transform(train_feat.iloc[va_idx][all_feature_cols])
            feat_count = X_tr.shape[1]
            est = build_regression_model("lightgbm", model_cfg["regression"]["models"]["lightgbm"]["params"], random_state=seed, n_jobs=n_jobs)
            est.fit(X_tr, y_all[tr_idx])
            oof[va_idx] = np.clip(est.predict(X_va), 0.0, None)
        m = evaluate_regression(y_all, oof)
        ablation_rows.append({"experiment": "Exp4_Feature_Selection_Methods", "variant": fs_method, "n_features": feat_count, **m})

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(tables_dir / "ablation_experiments.csv", index=False)
    logger.info("Saved ablation study results (%d rows) to %s", len(ablation_df), tables_dir / "ablation_experiments.csv")
    return ablation_df


def run_training_pipeline(
    main_cfg: dict[str, Any],
    feature_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    root: Path,
) -> dict[str, Any]:
    """Execute full Step 6, 7, 8 training, tuning, CV evaluation, and final model saving."""
    processed_dir = resolve_path(main_cfg["paths"]["data_processed"], root)
    models_dir = resolve_path(main_cfg["paths"]["models_dir"], root)
    prep_dir = models_dir / "preprocessing"
    reg_dir = models_dir / "regression"
    clf_dir = models_dir / "classification"
    tables_dir = resolve_path(main_cfg["paths"]["tables_dir"], root)
    reports_dir = resolve_path(main_cfg["paths"]["reports_dir"], root)

    train_feat = pd.read_parquet(processed_dir / "train_features.parquet")
    fe = load_joblib(prep_dir / "fd002_feature_engineer.joblib")
    preprocessor = load_joblib(prep_dir / "fd002_preprocessor.joblib")
    feature_cols = list(fe.feature_columns_)
    assert_no_target_leakage_in_features(feature_cols)

    seed = int(main_cfg["project"]["random_seed"])
    n_splits = int(main_cfg["validation"]["n_splits"])
    n_jobs = int(model_cfg["training"].get("n_jobs", -1))

    splits = create_group_kfold_splits(train_feat, n_splits=n_splits, group_col="unit_id")

    # Class imbalance statistics (Step 8)
    y_clf_all = train_feat["failure_within_30_cycles"].to_numpy(dtype=int)
    pos_count = int(np.sum(y_clf_all == 1))
    neg_count = int(np.sum(y_clf_all == 0))
    imbalance_stats = {
        "total_samples": int(len(y_clf_all)),
        "positive_failure_within_30": pos_count,
        "negative_non_failure": neg_count,
        "positive_ratio": float(pos_count / len(y_clf_all)),
        "negative_to_positive_ratio": float(neg_count / max(pos_count, 1)),
        "per_engine_positive_cycles_mean": float(train_feat.groupby("unit_id")["failure_within_30_cycles"].sum().mean()),
    }
    save_json(imbalance_stats, reports_dir / "class_imbalance_summary.json")

    # Fit selectors on full training data for tuning & final model training
    y_reg_all = train_feat["RUL_capped"].to_numpy(dtype=float)
    groups_all = train_feat["unit_id"].to_numpy()

    reg_selector_full = FoldFeatureSelector.from_config("regression", feature_cfg, random_state=seed)
    X_reg_full = reg_selector_full.fit_transform(train_feat[feature_cols], y_reg_all)

    clf_selector_full = FoldFeatureSelector.from_config("classification", feature_cfg, random_state=seed)
    X_clf_full = clf_selector_full.fit_transform(train_feat[feature_cols], y_clf_all)

    save_joblib(reg_selector_full, prep_dir / "feature_selector_regression.joblib")
    save_joblib(clf_selector_full, prep_dir / "feature_selector_classification.joblib")
    save_json(
        {
            "regression_selected_features": reg_selector_full.output_columns_,
            "classification_selected_features": clf_selector_full.output_columns_,
        },
        prep_dir / "selected_features.json",
    )

    # Hyperparameter tuning (strictly GroupKFold on training engines only)
    tuned_path = reports_dir / "tuned_hyperparameters.json"
    if model_cfg["training"].get("reuse_saved_tuning", False) and tuned_path.exists():
        logger.info("Reusing saved tuned hyperparameters from %s", tuned_path)
        saved_tuned = load_json(tuned_path)
        reg_best_params = saved_tuned["regression"]
        clf_best_params = saved_tuned["classification"]
    elif model_cfg["training"].get("tune_hyperparameters", True):
        reg_best_params, reg_tuning_logs = tune_regression_models(X_reg_full, y_reg_all, groups_all, model_cfg, random_state=seed)
        clf_best_params, clf_tuning_logs = tune_classification_models(X_clf_full, y_clf_all, groups_all, model_cfg, random_state=seed)
        pd.DataFrame(reg_tuning_logs + clf_tuning_logs).to_csv(tables_dir / "hyperparameter_tuning_results.csv", index=False)
    else:
        reg_best_params = {m: dict(c.get("params", {})) for m, c in model_cfg["regression"]["models"].items()}
        clf_best_params = {m: dict(c.get("params", {})) for m, c in model_cfg["classification"]["models"].items()}

    save_json({"regression": reg_best_params, "classification": clf_best_params}, reports_dir / "tuned_hyperparameters.json")

    # 5-Fold Leakage-Safe Cross-Validation
    reg_fold_df, reg_cv_summary, reg_oof = _fit_predict_regression_cv(
        train_feat, feature_cols, splits, reg_best_params, main_cfg, feature_cfg, model_cfg
    )
    clf_fold_df, clf_cv_summary, clf_oof, best_thresholds = _fit_predict_classification_cv(
        train_feat, feature_cols, splits, clf_best_params, main_cfg, feature_cfg, model_cfg
    )

    reg_fold_df.to_csv(tables_dir / "regression_cv_folds.csv", index=False)
    reg_cv_summary.to_csv(tables_dir / "regression_cv_summary.csv", index=False)
    clf_fold_df.to_csv(tables_dir / "classification_cv_folds.csv", index=False)
    clf_cv_summary.to_csv(tables_dir / "classification_cv_summary.csv", index=False)

    # Train final models on 100% of training data and persist
    enabled_reg = [m for m, c in model_cfg["regression"]["models"].items() if c.get("enabled", False)]
    for name in enabled_reg:
        est = build_regression_model(name, reg_best_params.get(name, {}), random_state=seed, n_jobs=n_jobs)
        est.fit(X_reg_full, y_reg_all)
        save_joblib(est, reg_dir / f"{name}.joblib")

    if model_cfg["regression"]["stacking"].get("enabled", False):
        stack_cfg = model_cfg["regression"]["stacking"]
        base_specs = [(b, reg_best_params.get(b, {})) for b in stack_cfg["base_models"] if b in enabled_reg]
        stack_reg = GroupStackingRegressor(
            base_specs=base_specs,
            meta_alpha=float(stack_cfg["meta_params"].get("alpha", 10.0)),
            cv_splits=int(stack_cfg.get("cv_splits", 5)),
            random_state=seed,
            n_jobs=n_jobs,
        )
        stack_reg.fit(X_reg_full, y_reg_all, groups=groups_all)
        save_joblib(stack_reg, reg_dir / "stacking.joblib")

    enabled_clf = [m for m, c in model_cfg["classification"]["models"].items() if c.get("enabled", False)]
    for name in enabled_clf:
        est = build_classification_model(name, clf_best_params.get(name, {}), y_train=y_clf_all, random_state=seed, n_jobs=n_jobs)
        est.fit(X_clf_full, y_clf_all)
        save_joblib(est, clf_dir / f"{name}.joblib")

    if model_cfg["classification"]["stacking"].get("enabled", False):
        stack_cfg = model_cfg["classification"]["stacking"]
        base_specs = [(b, clf_best_params.get(b, {})) for b in stack_cfg["base_models"] if b in enabled_clf]
        stack_clf = GroupStackingClassifier(
            base_specs=base_specs,
            meta_C=float(stack_cfg["meta_params"].get("C", 1.0)),
            cv_splits=int(stack_cfg.get("cv_splits", 5)),
            random_state=seed,
            n_jobs=n_jobs,
        )
        stack_clf.fit(X_clf_full, y_clf_all, groups=groups_all)
        save_joblib(stack_clf, clf_dir / "stacking.joblib")

    best_reg_model = str(reg_cv_summary.iloc[0]["model"])
    best_clf_model = str(clf_cv_summary.iloc[0]["model"])

    training_manifest = {
        "best_regression_model_cv": best_reg_model,
        "best_classification_model_cv": best_clf_model,
        "optimal_thresholds": best_thresholds,
        "best_classification_threshold": best_thresholds[best_clf_model],
        "regression_models_saved": enabled_reg + (["stacking"] if model_cfg["regression"]["stacking"].get("enabled", False) else []),
        "classification_models_saved": enabled_clf + (["stacking"] if model_cfg["classification"]["stacking"].get("enabled", False) else []),
    }
    save_json(training_manifest, reports_dir / "training_manifest.json")

    # Save OOF predictions for threshold/PR visualization
    oof_reg_df = pd.DataFrame({"unit_id": train_feat["unit_id"], "cycle": train_feat["cycle"], "RUL_capped": y_reg_all, **reg_oof})
    oof_clf_df = pd.DataFrame({"unit_id": train_feat["unit_id"], "cycle": train_feat["cycle"], "failure_within_30_cycles": y_clf_all, **clf_oof})
    oof_reg_df.to_parquet(resolve_path(main_cfg["paths"]["predictions_dir"], root) / "oof_regression_predictions.parquet", index=False)
    oof_clf_df.to_parquet(resolve_path(main_cfg["paths"]["predictions_dir"], root) / "oof_classification_predictions.parquet", index=False)

    # Run Ablation Experiments (Exp 1, 2, 4)
    raw_sensor_plus_op = list(preprocessor.retained_sensors_) + ["operating_condition"]
    run_ablation_experiments(
        train_feat=train_feat,
        raw_sensor_cols=raw_sensor_plus_op,
        all_feature_cols=feature_cols,
        splits=splits,
        main_cfg=main_cfg,
        feature_cfg=feature_cfg,
        model_cfg=model_cfg,
        tables_dir=tables_dir,
    )

    logger.info(
        "Training complete. Best CV Regression: %s (OOF RMSE=%.3f) | Best CV Classification: %s (OOF PR-AUC=%.3f, opt_th=%.2f)",
        best_reg_model,
        float(reg_cv_summary.iloc[0]["oof_rmse"]),
        best_clf_model,
        float(clf_cv_summary.iloc[0]["oof_pr_auc"]),
        best_thresholds[best_clf_model],
    )
    return training_manifest

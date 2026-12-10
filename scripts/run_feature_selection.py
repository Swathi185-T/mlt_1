"""CLI script to run Step 5 (Fold-Safe Feature Selection Analysis)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.selection.correlation_filter import CorrelationFilter
from src.selection.feature_selector import FoldFeatureSelector
from src.selection.mutual_information import MutualInformationSelector
from src.selection.rfe_selection import RFESelector
from src.utils.artifact_manager import load_joblib, save_json
from src.utils.logging_config import get_logger
from src.utils.paths import ensure_directories, load_configs, resolve_path
from src.validation.group_split import build_fold_assignment_table, create_group_kfold_splits

logger = get_logger("scripts.run_feature_selection")


def main() -> None:
    configs = load_configs(PROJECT_ROOT)
    main_cfg = configs["main"]
    feature_cfg = configs["features"]
    ensure_directories(main_cfg, PROJECT_ROOT)

    processed_dir = resolve_path(main_cfg["paths"]["data_processed"], PROJECT_ROOT)
    prep_dir = resolve_path(main_cfg["paths"]["models_dir"], PROJECT_ROOT) / "preprocessing"
    tables_dir = resolve_path(main_cfg["paths"]["tables_dir"], PROJECT_ROOT)
    reports_dir = resolve_path(main_cfg["paths"]["reports_dir"], PROJECT_ROOT)
    fig_dir = resolve_path(main_cfg["paths"]["figures_dir"], PROJECT_ROOT) / "features"

    train_feat = pd.read_parquet(processed_dir / "train_features.parquet")
    fe = load_joblib(prep_dir / "fd002_feature_engineer.joblib")
    feature_cols = list(fe.feature_columns_)

    n_splits = int(main_cfg["validation"]["n_splits"])
    seed = int(main_cfg["project"]["random_seed"])
    splits = create_group_kfold_splits(train_feat, n_splits=n_splits, group_col="unit_id")
    fold_table = build_fold_assignment_table(train_feat, splits, group_col="unit_id")
    fold_table.to_csv(tables_dir / "group_kfold_assignments.csv", index=False)

    # Evaluate fold-wise feature selection stability across all 5 training folds
    fold_records = []
    mi_scores_folds = []
    selected_counts: dict[str, int] = {}

    for fold_idx, (tr_idx, _) in enumerate(splits):
        X_tr = train_feat.iloc[tr_idx][feature_cols]
        y_reg = train_feat.iloc[tr_idx]["RUL_capped"]

        corr_f = CorrelationFilter(threshold=float(feature_cfg["feature_selection"]["correlation_threshold"])).fit(X_tr, y_reg)
        X_corr = corr_f.transform(X_tr)

        mi_sel = MutualInformationSelector(
            task="regression",
            top_k=int(feature_cfg["feature_selection"]["mi_top_k"]),
            random_state=seed,
        ).fit(X_corr, y_reg)
        mi_scores_folds.append(mi_sel.scores_.rename(f"fold_{fold_idx}"))

        rfe_sel = RFESelector(
            task="regression",
            n_features_to_select=int(feature_cfg["feature_selection"]["rfe_n_features"]),
            step=int(feature_cfg["feature_selection"]["rfe_step"]),
            random_state=seed,
        ).fit(X_corr, y_reg)

        pca_sel = FoldFeatureSelector.from_config("regression", feature_cfg, method_override="pca", random_state=seed).fit(X_tr, y_reg)

        for feat in rfe_sel.selected_features_:
            selected_counts[feat] = selected_counts.get(feat, 0) + 1

        fold_records.append(
            {
                "fold": fold_idx,
                "initial_features": len(feature_cols),
                "after_corr_filter": len(corr_f.selected_features_),
                "mi_selected": len(mi_sel.selected_features_),
                "rfe_selected": len(rfe_sel.selected_features_),
                "pca_components_95pct": len(pca_sel.output_columns_),
            }
        )

    summary_df = pd.DataFrame(fold_records)
    summary_df.to_csv(tables_dir / "feature_selection_fold_counts.csv", index=False)

    mi_df = pd.concat(mi_scores_folds, axis=1)
    mi_df["mean_mi"] = mi_df.mean(axis=1)
    mi_df["rfe_fold_frequency"] = [selected_counts.get(idx, 0) for idx in mi_df.index]
    mi_df = mi_df.sort_values(["rfe_fold_frequency", "mean_mi"], ascending=False)
    mi_df.to_csv(tables_dir / "feature_importance_rankings.csv")

    # Plot top 20 features by Mutual Information (averaged across training folds)
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 7))
    mi_df["mean_mi"].head(20).sort_values().plot(kind="barh", ax=ax, color="#2ca02c")
    ax.set_title("Top 20 Features by Mean Mutual Information Across Training Folds")
    ax.set_xlabel("Mutual Information Score")
    fig.tight_layout()
    fig.savefig(fig_dir / "feature_selection_mi_top20.png", dpi=150)
    plt.close(fig)

    stable_features = mi_df[mi_df["rfe_fold_frequency"] >= 3].index.tolist()
    report = {
        "fold_counts": fold_records,
        "top_20_by_mi": mi_df["mean_mi"].head(20).round(5).to_dict(),
        "rfe_stable_features_ge_3_folds": stable_features,
        "note": "Actual model training performs feature selection strictly inside each training fold.",
    }
    save_json(report, reports_dir / "feature_selection_report.json")
    logger.info(
        "Feature selection analysis complete. Initial=%d, AfterCorr~%d, RFE=%d, Stable(>=3 folds)=%d",
        len(feature_cols),
        int(summary_df["after_corr_filter"].mean()),
        int(summary_df["rfe_selected"].mean()),
        len(stable_features),
    )


if __name__ == "__main__":
    main()

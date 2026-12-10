"""CLI script to run Step 3 (Data Preprocessing) and generate preprocessing visualizations."""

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

from src.data.load_data import load_fd002_raw
from src.preprocessing.preprocessing_pipeline import FD002Preprocessor
from src.preprocessing.rul_labeling import add_test_rul_labels, add_training_rul_labels
from src.utils.artifact_manager import save_joblib, save_json
from src.utils.logging_config import get_logger
from src.utils.paths import ensure_directories, load_configs, resolve_path

logger = get_logger("scripts.run_preprocessing")


def plot_preprocessing_effects(
    raw_train: pd.DataFrame,
    proc_train: pd.DataFrame,
    retained_sensors: list[str],
    output_dir: Path,
) -> None:
    """Create visualizations showing operating regimes and normalization effects."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Operating condition counts
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts = proc_train["operating_condition"].value_counts().sort_index()
    counts.plot(kind="bar", ax=ax, color="#1f77b4")
    ax.set_title("Identified Operating Condition Counts (FD002 Training Set)")
    ax.set_xlabel("Operating Condition ID")
    ax.set_ylabel("Number of Cycles")
    fig.tight_layout()
    fig.savefig(output_dir / "operating_condition_counts.png", dpi=150)
    plt.close(fig)

    # 2. Before vs after regime normalization for a representative informative sensor
    sample_sensor = "sensor_11" if "sensor_11" in retained_sensors else retained_sensors[0]
    unit_sample = raw_train["unit_id"].isin([1, 2, 3])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for uid in [1, 2, 3]:
        m = raw_train["unit_id"] == uid
        axes[0].plot(raw_train.loc[m, "cycle"], raw_train.loc[m, sample_sensor], label=f"Engine {uid}")
        axes[1].plot(proc_train.loc[m, "cycle"], proc_train.loc[m, sample_sensor], label=f"Engine {uid}")
    axes[0].set_title(f"Raw {sample_sensor} (Mixed Operating Regimes)")
    axes[0].set_xlabel("Cycle")
    axes[0].legend(fontsize=8)
    axes[1].set_title(f"Regime-Normalized {sample_sensor} (Clear Degradation Trend)")
    axes[1].set_xlabel("Cycle")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "normalization_before_after.png", dpi=150)
    plt.close(fig)


def main() -> None:
    configs = load_configs(PROJECT_ROOT)
    main_cfg = configs["main"]
    feature_cfg = configs["features"]
    ensure_directories(main_cfg, PROJECT_ROOT)

    interim_dir = resolve_path(main_cfg["paths"]["data_interim"], PROJECT_ROOT)
    train_rul_path = interim_dir / "train_rul.parquet"
    test_rul_path = interim_dir / "test_rul.parquet"

    if train_rul_path.exists() and test_rul_path.exists():
        train_df = pd.read_parquet(train_rul_path)
        test_df = pd.read_parquet(test_rul_path)
    else:
        raw_train, raw_test, rul_df = load_fd002_raw(main_cfg)
        cap = int(main_cfg["rul"]["cap"])
        horizon = int(main_cfg["rul"]["failure_horizon_cycles"])
        train_df = add_training_rul_labels(raw_train, rul_cap=cap, failure_horizon=horizon)
        test_df = add_test_rul_labels(raw_test, rul_df, rul_cap=cap, failure_horizon=horizon)

    preprocessor = FD002Preprocessor.from_configs(main_cfg, feature_cfg)
    train_proc = preprocessor.fit_transform(train_df)
    test_proc = preprocessor.transform(test_df)

    processed_dir = resolve_path(main_cfg["paths"]["data_processed"], PROJECT_ROOT)
    train_proc.to_parquet(processed_dir / "train_preprocessed.parquet", index=False)
    test_proc.to_parquet(processed_dir / "test_preprocessed.parquet", index=False)

    prep_models_dir = resolve_path(main_cfg["paths"]["models_dir"], PROJECT_ROOT) / "preprocessing"
    save_joblib(preprocessor, prep_models_dir / "fd002_preprocessor.joblib")

    prep_summary = {
        "scaler_type": preprocessor.scaler_type,
        "retained_sensors": preprocessor.retained_sensors_,
        "removed_sensors": preprocessor.removed_sensors_,
        "sensor_diagnostics": preprocessor.sensor_filter.diagnostics_,
        "operating_regimes": preprocessor.regime_identifier.regime_summary_,
        "train_shape": list(train_proc.shape),
        "test_shape": list(test_proc.shape),
    }
    save_json(prep_summary, prep_models_dir / "preprocessing_config.json")
    save_json(prep_summary, resolve_path(main_cfg["paths"]["reports_dir"], PROJECT_ROOT) / "preprocessing_summary.json")

    fig_dir = resolve_path(main_cfg["paths"]["figures_dir"], PROJECT_ROOT) / "features"
    plot_preprocessing_effects(train_df, train_proc, preprocessor.retained_sensors_, fig_dir)

    logger.info(
        "Preprocessing complete. Retained sensors (%d): %s | Removed (%d): %s | Regimes: %d",
        len(preprocessor.retained_sensors_),
        preprocessor.retained_sensors_,
        len(preprocessor.removed_sensors_),
        preprocessor.removed_sensors_,
        len(preprocessor.regime_identifier.regime_summary_),
    )


if __name__ == "__main__":
    main()

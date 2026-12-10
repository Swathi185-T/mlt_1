"""CLI script to run Step 4 (Feature Engineering)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.features.feature_pipeline import FD002FeatureEngineer
from src.utils.artifact_manager import load_joblib, save_joblib, save_json
from src.utils.logging_config import get_logger
from src.utils.paths import ensure_directories, load_configs, resolve_path
from src.visualization.feature_plots import plot_feature_engineering_comparison

logger = get_logger("scripts.run_feature_engineering")


def main() -> None:
    configs = load_configs(PROJECT_ROOT)
    main_cfg = configs["main"]
    feature_cfg = configs["features"]
    ensure_directories(main_cfg, PROJECT_ROOT)

    processed_dir = resolve_path(main_cfg["paths"]["data_processed"], PROJECT_ROOT)
    prep_dir = resolve_path(main_cfg["paths"]["models_dir"], PROJECT_ROOT) / "preprocessing"

    train_proc = pd.read_parquet(processed_dir / "train_preprocessed.parquet")
    test_proc = pd.read_parquet(processed_dir / "test_preprocessed.parquet")
    preprocessor = load_joblib(prep_dir / "fd002_preprocessor.joblib")

    fe = FD002FeatureEngineer.from_config(preprocessor.retained_sensors_, feature_cfg)
    train_feat = fe.transform(train_proc)
    test_feat = fe.transform(test_proc)

    train_feat.to_parquet(processed_dir / "train_features.parquet", index=False)
    test_feat.to_parquet(processed_dir / "test_features.parquet", index=False)

    save_joblib(fe, prep_dir / "fd002_feature_engineer.joblib")
    save_json(fe.feature_dictionary_, prep_dir / "feature_dictionary.json")
    save_json(
        {
            "num_features": len(fe.feature_columns_),
            "feature_columns": fe.feature_columns_,
            "config": feature_cfg["feature_engineering"],
        },
        prep_dir / "feature_config_snapshot.json",
    )

    sample_sensor = "sensor_11" if "sensor_11" in preprocessor.retained_sensors_ else preprocessor.retained_sensors_[0]
    fig_dir = resolve_path(main_cfg["paths"]["figures_dir"], PROJECT_ROOT) / "features"
    plot_feature_engineering_comparison(train_feat, sample_sensor, fig_dir)

    logger.info(
        "Feature engineering complete: train=%s, test=%s, total_features=%d",
        train_feat.shape,
        test_feat.shape,
        len(fe.feature_columns_),
    )


if __name__ == "__main__":
    main()

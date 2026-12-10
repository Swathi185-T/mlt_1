"""CLI script to run Step 1 (EDA) and Step 2 (RUL Labeling)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import load_fd002_raw
from src.preprocessing.rul_labeling import (
    add_test_rul_labels,
    add_training_rul_labels,
    plot_rul_distributions,
)
from src.utils.logging_config import get_logger
from src.utils.paths import ensure_directories, load_configs, resolve_path
from src.visualization.eda_plots import run_eda

logger = get_logger("scripts.run_eda")


def main() -> None:
    configs = load_configs(PROJECT_ROOT)
    main_cfg = configs["main"]
    feature_cfg = configs["features"]
    ensure_directories(main_cfg, PROJECT_ROOT)

    # Step 1: EDA
    summary = run_eda(main_cfg, feature_cfg)
    logger.info(
        "EDA complete: train=%s, test=%s, regimes=%d",
        summary["train_shape"],
        summary["test_shape"],
        len(summary["operating_regime_counts"]),
    )

    # Step 2: RUL Labeling
    train_df, test_df, rul_df = load_fd002_raw(main_cfg)
    rul_cap = int(main_cfg["rul"]["cap"])
    horizon = int(main_cfg["rul"]["failure_horizon_cycles"])

    train_labeled = add_training_rul_labels(train_df, rul_cap=rul_cap, failure_horizon=horizon)
    test_labeled = add_test_rul_labels(test_df, rul_df, rul_cap=rul_cap, failure_horizon=horizon)

    interim_dir = resolve_path(main_cfg["paths"]["data_interim"], PROJECT_ROOT)
    train_labeled.to_parquet(interim_dir / "train_rul.parquet", index=False)
    test_labeled.to_parquet(interim_dir / "test_rul.parquet", index=False)

    fig_dir = resolve_path(main_cfg["paths"]["figures_dir"], PROJECT_ROOT) / "eda"
    plot_rul_distributions(train_labeled, test_labeled, fig_dir)
    logger.info("Saved RUL-labeled datasets to %s", interim_dir)


if __name__ == "__main__":
    main()

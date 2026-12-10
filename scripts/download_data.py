"""CLI script to download and validate the NASA C-MAPSS FD002 dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.download_dataset import download_fd002_dataset
from src.data.load_data import load_fd002_raw
from src.data.validate_data import validate_fd002_dataset
from src.utils.artifact_manager import save_json
from src.utils.logging_config import get_logger
from src.utils.paths import ensure_directories, load_configs, resolve_path

logger = get_logger("scripts.download_data")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify NASA C-MAPSS FD002 dataset.")
    parser.add_argument("--force", action="store_true", help="Re-download dataset even if files exist.")
    args = parser.parse_args()

    configs = load_configs(PROJECT_ROOT)
    main_cfg = configs["main"]
    ensure_directories(main_cfg, PROJECT_ROOT)

    download_meta = download_fd002_dataset(main_cfg, force=args.force)
    train_df, test_df, rul_df = load_fd002_raw(main_cfg)
    validation_report = validate_fd002_dataset(train_df, test_df, rul_df, main_cfg, strict=True)

    reports_dir = resolve_path(main_cfg["paths"]["reports_dir"], PROJECT_ROOT)
    save_json(
        {"download": download_meta, "validation": validation_report},
        reports_dir / "dataset_validation.json",
    )
    logger.info("Dataset download and verification complete. Validation passed: %s", validation_report["all_checks_passed"])


if __name__ == "__main__":
    main()

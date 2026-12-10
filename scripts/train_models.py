"""CLI script to run Steps 6, 7, 8 (Model Training, Tuning, GroupKFold CV, Threshold Tuning, Ablations)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.train import run_training_pipeline
from src.utils.artifact_manager import record_reproducibility_manifest
from src.utils.logging_config import get_logger
from src.utils.paths import ensure_directories, load_configs, resolve_path

logger = get_logger("scripts.train_models")


def main() -> None:
    configs = load_configs(PROJECT_ROOT)
    main_cfg = configs["main"]
    feature_cfg = configs["features"]
    model_cfg = configs["models"]
    ensure_directories(main_cfg, PROJECT_ROOT)

    manifest = run_training_pipeline(main_cfg, feature_cfg, model_cfg, PROJECT_ROOT)

    reports_dir = resolve_path(main_cfg["paths"]["reports_dir"], PROJECT_ROOT)
    record_reproducibility_manifest(
        reports_dir / "reproducibility_manifest.json",
        config=configs,
        extra={"training_manifest": manifest},
    )
    logger.info("All models trained and reproducibility manifest saved.")


if __name__ == "__main__":
    main()

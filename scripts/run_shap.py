"""CLI script to run Step 10 (SHAP Explainability Analysis)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability.shap_visualizations import run_shap_analysis
from src.utils.paths import ensure_directories, load_configs


def main() -> None:
    configs = load_configs(PROJECT_ROOT)
    main_cfg = configs["main"]
    model_cfg = configs["models"]
    ensure_directories(main_cfg, PROJECT_ROOT)
    run_shap_analysis(main_cfg, model_cfg, PROJECT_ROOT)


if __name__ == "__main__":
    main()

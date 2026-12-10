"""End-to-end pipeline orchestrator executing Steps 0 through 10 cleanly."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_step(script_rel: str) -> None:
    script_path = PROJECT_ROOT / script_rel
    print(f"\n=== Running {script_rel} ===")
    res = subprocess.run([sys.executable, str(script_path)], cwd=str(PROJECT_ROOT), check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Pipeline step failed: {script_rel} (exit code {res.returncode})")


def main() -> None:
    steps = [
        "scripts/download_data.py",
        "scripts/run_eda.py",
        "scripts/run_preprocessing.py",
        "scripts/run_feature_engineering.py",
        "scripts/run_feature_selection.py",
        "scripts/train_models.py",
        "scripts/evaluate_models.py",
        "scripts/run_shap.py",
    ]
    for step in steps:
        _run_step(step)
    print("\n=== Complete pipeline finished successfully ===")


if __name__ == "__main__":
    main()

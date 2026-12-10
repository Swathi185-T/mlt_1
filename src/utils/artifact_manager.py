"""Artifact serialization and metadata tracking utilities."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import joblib


def save_joblib(obj: Any, path: str | Path) -> Path:
    """Persist a Python object or scikit-learn/XGBoost/LightGBM artifact with joblib."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, p)
    return p


def load_joblib(path: str | Path) -> Any:
    """Load a joblib-serialized artifact."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Artifact not found: {p}")
    return joblib.load(p)


def save_json(data: Any, path: Path) -> Path:
    """Save JSON-serializable metadata or results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
    return path


def load_json(path: Path) -> Any:
    """Load JSON metadata or results."""
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def df_to_markdown(df: Any) -> str:
    """Format a pandas DataFrame as a GitHub-flavored Markdown table without extra dependencies."""
    columns = [str(df.index.name or "index")] + [str(c) for c in df.columns]
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [header, separator]
    for idx, row in df.iterrows():
        vals = [str(idx)] + [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row.tolist()]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join(rows)


def record_reproducibility_manifest(
    output_path: Path,
    config: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a reproducibility manifest with package versions, seed, and configuration."""
    import platform
    import importlib.metadata as metadata

    tracked_packages = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "xgboost",
        "lightgbm",
        "shap",
        "optuna",
        "matplotlib",
        "seaborn",
        "plotly",
        "streamlit",
        "PyYAML",
        "joblib",
        "pytest",
    ]
    versions: dict[str, str] = {}
    for pkg in tracked_packages:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": versions,
        "config": config,
        "extra": extra or {},
    }
    return save_json(manifest, output_path)

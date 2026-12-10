"""Project path resolution and YAML configuration loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml


def get_project_root() -> Path:
    """Return the root directory of the project."""
    return Path(__file__).resolve().parents[2]


def resolve_path(relative_or_abs: str | Path, root: Path | None = None) -> Path:
    """Resolve a path relative to the project root if not already absolute."""
    path = Path(relative_or_abs)
    if path.is_absolute():
        return path
    base = root if root is not None else get_project_root()
    return (base / path).resolve()


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


def load_configs(root: Path | None = None) -> dict[str, Any]:
    """Load main, feature, and model configurations."""
    base = root if root is not None else get_project_root()
    return {
        "main": load_yaml(base / "configs" / "config.yaml"),
        "features": load_yaml(base / "configs" / "feature_config.yaml"),
        "models": load_yaml(base / "configs" / "model_config.yaml"),
    }


def ensure_directories(cfg: dict[str, Any], root: Path | None = None) -> dict[str, Path]:
    """Ensure all configured directories exist and return their resolved Paths."""
    base = root if root is not None else get_project_root()
    paths_cfg = cfg.get("paths", {})
    resolved: dict[str, Path] = {}
    for key, rel in paths_cfg.items():
        p = resolve_path(rel, base)
        p.mkdir(parents=True, exist_ok=True)
        resolved[key] = p

    # Ensure standard subdirectories
    subdirs = [
        resolved.get("models_dir", base / "models") / "regression",
        resolved.get("models_dir", base / "models") / "classification",
        resolved.get("models_dir", base / "models") / "preprocessing",
        resolved.get("figures_dir", base / "outputs" / "figures") / "eda",
        resolved.get("figures_dir", base / "outputs" / "figures") / "features",
        resolved.get("figures_dir", base / "outputs" / "figures") / "evaluation",
        resolved.get("figures_dir", base / "outputs" / "figures") / "shap",
    ]
    for sd in subdirs:
        sd.mkdir(parents=True, exist_ok=True)
    return resolved

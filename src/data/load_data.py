"""Load NASA C-MAPSS FD002 raw text files with canonical column schema."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.logging_config import get_logger
from src.utils.paths import load_configs, resolve_path

logger = get_logger(__name__)


def get_column_names(cfg: dict[str, Any] | None = None) -> list[str]:
    """Return the canonical 26 column names for NASA C-MAPSS data."""
    if cfg is None:
        cfg = load_configs()["main"]
    cols_cfg = cfg["dataset"]["columns"]
    return [cols_cfg["id_col"], cols_cfg["cycle_col"], *cols_cfg["settings"], *cols_cfg["sensors"]]


def _read_cmapss_table(file_path: Path, columns: list[str]) -> pd.DataFrame:
    """Read a whitespace-delimited C-MAPSS file without trailing empty columns."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    df = pd.read_csv(file_path, sep=r"\s+", header=None, engine="python")
    # Drop completely empty trailing columns caused by trailing spaces in NASA files
    df = df.dropna(axis=1, how="all")
    if df.shape[1] != len(columns):
        raise ValueError(
            f"Expected {len(columns)} columns in {file_path.name}, found {df.shape[1]}."
        )
    df.columns = columns
    df["unit_id"] = df["unit_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def load_fd002_raw(cfg: dict[str, Any] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train_FD002.txt, test_FD002.txt, and RUL_FD002.txt.

    Returns:
        train_df: Training sensor trajectories.
        test_df: Truncated test sensor trajectories.
        rul_df: DataFrame with columns ['unit_id', 'RUL_at_last_cycle'].
    """
    if cfg is None:
        cfg = load_configs()["main"]

    raw_dir = resolve_path(cfg["paths"]["data_raw"])
    req = cfg["dataset"]["required_files"]
    columns = get_column_names(cfg)

    train_path = raw_dir / req["train"]
    test_path = raw_dir / req["test"]
    rul_path = raw_dir / req["rul"]

    train_df = _read_cmapss_table(train_path, columns)
    test_df = _read_cmapss_table(test_path, columns)

    if not rul_path.exists():
        raise FileNotFoundError(f"Test RUL file not found: {rul_path}")
    rul_values = pd.read_csv(rul_path, sep=r"\s+", header=None, engine="python").dropna(axis=1, how="all")
    if rul_values.shape[1] != 1:
        raise ValueError(f"Expected 1 column in {rul_path.name}, found {rul_values.shape[1]}.")

    test_unit_ids = sorted(test_df["unit_id"].unique().tolist())
    if len(rul_values) != len(test_unit_ids):
        raise ValueError(
            f"Mismatch between RUL_FD002 rows ({len(rul_values)}) and test engines ({len(test_unit_ids)})."
        )

    rul_df = pd.DataFrame(
        {
            "unit_id": test_unit_ids,
            "RUL_at_last_cycle": rul_values.iloc[:, 0].astype(int).values,
        }
    )

    logger.info(
        "Loaded FD002 raw data: train=%s, test=%s, rul=%s",
        train_df.shape,
        test_df.shape,
        rul_df.shape,
    )
    return train_df, test_df, rul_df

"""Comprehensive dataset integrity and schema verification for NASA C-MAPSS FD002."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.load_data import get_column_names, load_fd002_raw
from src.utils.logging_config import get_logger
from src.utils.paths import load_configs

logger = get_logger(__name__)


def _check_cycle_sequences(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Verify cycle ordering, uniqueness per engine, and 1-based contiguous sequences."""
    non_monotonic_units: list[int] = []
    non_contiguous_units: list[int] = []
    non_one_based_units: list[int] = []

    for unit_id, grp in df.groupby("unit_id", sort=False):
        cycles = grp["cycle"].to_numpy()
        if not np.all(np.diff(cycles) > 0):
            non_monotonic_units.append(int(unit_id))
        if cycles[0] != 1:
            non_one_based_units.append(int(unit_id))
        if not np.array_equal(cycles, np.arange(1, len(cycles) + 1)):
            non_contiguous_units.append(int(unit_id))

    return {
        "split": name,
        "non_monotonic_units": non_monotonic_units,
        "non_one_based_units": non_one_based_units,
        "non_contiguous_units": non_contiguous_units,
        "cycles_valid": (
            len(non_monotonic_units) == 0
            and len(non_one_based_units) == 0
            and len(non_contiguous_units) == 0
        ),
    }


def validate_fd002_dataset(
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    rul_df: pd.DataFrame | None = None,
    cfg: dict[str, Any] | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Run all required integrity checks on the FD002 dataset."""
    if cfg is None:
        cfg = load_configs()["main"]

    if train_df is None or test_df is None or rul_df is None:
        train_df, test_df, rul_df = load_fd002_raw(cfg)

    expected = cfg["dataset"]["expected"]
    expected_cols = get_column_names(cfg)

    train_engines = int(train_df["unit_id"].nunique())
    test_engines = int(test_df["unit_id"].nunique())
    train_missing = int(train_df.isna().sum().sum())
    test_missing = int(test_df.isna().sum().sum())
    rul_missing = int(rul_df.isna().sum().sum())
    train_dups = int(train_df.duplicated().sum())
    test_dups = int(test_df.duplicated().sum())

    train_cycle_check = _check_cycle_sequences(train_df, "train")
    test_cycle_check = _check_cycle_sequences(test_df, "test")

    # Inspect operating condition cluster patterns via rounded settings
    rounded_settings = train_df[["setting_1", "setting_2", "setting_3"]].copy()
    rounded_settings["setting_1_r"] = rounded_settings["setting_1"].round(0)
    rounded_settings["setting_2_r"] = rounded_settings["setting_2"].round(2)
    rounded_settings["setting_3_r"] = rounded_settings["setting_3"].round(0)
    distinct_regimes = int(
        rounded_settings[["setting_1_r", "setting_2_r", "setting_3_r"]].drop_duplicates().shape[0]
    )

    report = {
        "columns_match": list(train_df.columns) == expected_cols and list(test_df.columns) == expected_cols,
        "num_columns": int(train_df.shape[1]),
        "train_rows": int(train_df.shape[0]),
        "test_rows": int(test_df.shape[0]),
        "train_engines": train_engines,
        "expected_train_engines": int(expected["train_engines"]),
        "test_engines": test_engines,
        "expected_test_engines": int(expected["test_engines"]),
        "rul_rows": int(len(rul_df)),
        "rul_min": int(rul_df["RUL_at_last_cycle"].min()),
        "rul_max": int(rul_df["RUL_at_last_cycle"].max()),
        "train_missing_values": train_missing,
        "test_missing_values": test_missing,
        "rul_missing_values": rul_missing,
        "train_duplicate_rows": train_dups,
        "test_duplicate_rows": test_dups,
        "train_cycle_check": train_cycle_check,
        "test_cycle_check": test_cycle_check,
        "distinct_rounded_operating_regimes": distinct_regimes,
        "expected_operating_conditions": int(expected["operating_conditions"]),
    }

    checks_passed = (
        report["columns_match"]
        and train_engines == expected["train_engines"]
        and test_engines == expected["test_engines"]
        and len(rul_df) == test_engines
        and train_missing == 0
        and test_missing == 0
        and rul_missing == 0
        and train_dups == 0
        and test_dups == 0
        and train_cycle_check["cycles_valid"]
        and test_cycle_check["cycles_valid"]
        and int((rul_df["RUL_at_last_cycle"] < 0).sum()) == 0
    )
    report["all_checks_passed"] = bool(checks_passed)

    logger.info("Validation summary: %s", report)
    if strict and not checks_passed:
        raise ValueError(f"FD002 dataset validation failed: {report}")
    return report

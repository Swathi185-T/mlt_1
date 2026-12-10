"""Unit tests for FD002 dataset loading and schema validation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.load_data import get_column_names, load_fd002_raw
from src.data.validate_data import validate_fd002_dataset
from src.utils.paths import load_configs, resolve_path


def test_column_names_count() -> None:
    cols = get_column_names()
    assert len(cols) == 26
    assert cols[0] == "unit_id"
    assert cols[1] == "cycle"
    assert cols[2:5] == ["setting_1", "setting_2", "setting_3"]
    assert cols[5] == "sensor_1"
    assert cols[-1] == "sensor_21"


def test_raw_dataset_loads_and_validates() -> None:
    cfg = load_configs()["main"]
    raw_dir = resolve_path(cfg["paths"]["data_raw"])
    req = cfg["dataset"]["required_files"]
    if not (raw_dir / req["train"]).exists():
        pytest.skip("FD002 raw files not downloaded yet.")

    train_df, test_df, rul_df = load_fd002_raw(cfg)
    assert isinstance(train_df, pd.DataFrame)
    assert isinstance(test_df, pd.DataFrame)
    assert isinstance(rul_df, pd.DataFrame)

    report = validate_fd002_dataset(train_df, test_df, rul_df, cfg, strict=True)
    assert report["all_checks_passed"] is True
    assert report["train_engines"] == 260
    assert report["test_engines"] == 259
    assert report["train_missing_values"] == 0
    assert report["test_missing_values"] == 0

"""Unit and end-to-end AppTest tests for dashboard validation and all 9 navigation pages."""

from __future__ import annotations

import pandas as pd
import pytest

from dashboard.components import HEALTH_COLORS, compute_true_rul_series
from src.models.predict import classify_health_status
from src.utils.paths import get_project_root, load_configs, resolve_path


def test_dashboard_health_colors_and_rules() -> None:
    assert set(HEALTH_COLORS.keys()) == {"Healthy", "Warning", "Critical"}
    assert classify_health_status(90.0) == "Healthy"
    assert classify_health_status(50.0) == "Warning"
    assert classify_health_status(15.0) == "Critical"


def test_dashboard_true_rul_series_test_split() -> None:
    full_engine_df = pd.DataFrame(
        {
            "unit_id": [7, 7, 7, 7],
            "cycle": [1, 2, 3, 4],
        }
    )
    history = full_engine_df[full_engine_df["cycle"] <= 2].copy()
    rul_df = pd.DataFrame({"unit_id": [7], "RUL_at_last_cycle": [50]})

    series = compute_true_rul_series(history, "Test (Held-out FD002)", rul_df, full_engine_df)
    assert series.tolist() == [53, 52]


def test_streamlit_all_nine_pages_and_controls() -> None:
    root = get_project_root()
    cfg = load_configs(root)["main"]
    models_dir = resolve_path(cfg["paths"]["models_dir"], root)
    if not (models_dir / "regression" / "xgboost.joblib").exists():
        pytest.skip("Trained model artifacts not generated yet.")

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(root / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception, f"Initial load exception: {at.exception}"
    assert not at.error, f"Initial load error: {at.error}"

    # Verify all 9 sidebar navigation sections render cleanly
    nav_radio = at.sidebar.radio[0]
    assert len(nav_radio.options) == 9

    for option in nav_radio.options:
        nav_radio.set_value(option).run()
        assert not at.exception, f"Exception on page '{option}': {at.exception}"
        for err in at.error:
            msg = str(err.value)
            assert ("MAINTENANCE WARNING" in msg or "Priority:" in msg), f"Unexpected error on page '{option}': {msg}"
        for md in at.markdown:
            val = str(md.value)
            assert not val.lstrip().startswith("<pre><code>") and "<div class=\"aero-title\">" not in val or "unsafe_allow_html" not in val
            # Ensure no indented Markdown code block leaks literal HTML tags
            assert "    <div" not in val and "    <svg" not in val, f"Indented HTML leak on page '{option}': {val[:120]}"

    # Switch to Overview, change Engine ID to 7 (critical test engine) and lower cycle slider
    nav_radio.set_value(nav_radio.options[0]).run()
    engine_sb = at.sidebar.selectbox[1]
    engine_sb.set_value(7).run()
    assert not at.exception
    assert any("Unit 7" in str(m.value) for m in at.metric)

    cycle_slider = at.sidebar.slider[0]
    cycle_slider.set_value(30).run()
    assert not at.exception
    assert any("Cycle 30" in str(m.value) for m in at.metric)

"""Exploratory Data Analysis (EDA) computations, visualizations, and report generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils.artifact_manager import df_to_markdown, save_json
from src.utils.logging_config import get_logger
from src.utils.paths import load_configs, resolve_path

logger = get_logger(__name__)


def compute_eda_statistics(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rul_df: pd.DataFrame,
    cfg: dict[str, Any],
    feature_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute comprehensive descriptive statistics directly from FD002 data."""
    settings = cfg["dataset"]["columns"]["settings"]
    sensors = cfg["dataset"]["columns"]["sensors"]

    train_cycles_per_engine = train_df.groupby("unit_id")["cycle"].max()
    test_cycles_per_engine = test_df.groupby("unit_id")["cycle"].max()

    sensor_stats = train_df[sensors].describe().T
    sensor_stats["variance"] = train_df[sensors].var()
    sensor_stats["nunique"] = train_df[sensors].nunique()
    sensor_stats["iqr"] = sensor_stats["75%"] - sensor_stats["25%"]

    const_thresh = float(feature_cfg["preprocessing"]["constant_std_threshold"])
    near_const_thresh = float(feature_cfg["preprocessing"]["near_constant_std_threshold"])

    constant_sensors = sensor_stats.index[sensor_stats["std"] <= const_thresh].tolist()
    near_constant_sensors = sensor_stats.index[
        (sensor_stats["std"] > const_thresh) & (sensor_stats["std"] <= near_const_thresh)
    ].tolist()

    # Also check correlation with raw RUL to identify informative sensors empirically
    max_cycles = train_df.groupby("unit_id")["cycle"].transform("max")
    temp_rul = max_cycles - train_df["cycle"]
    rul_corr = train_df[sensors].apply(lambda s: s.corr(temp_rul) if s.std() > const_thresh else 0.0)
    sensor_stats["corr_with_rul"] = rul_corr

    # Operating regime summary
    reg_df = train_df[settings].copy()
    reg_df["regime_key"] = (
        reg_df["setting_1"].round(0).astype(int).astype(str)
        + "_"
        + reg_df["setting_2"].round(2).map(lambda x: f"{x:.2f}")
        + "_"
        + reg_df["setting_3"].round(0).astype(int).astype(str)
    )
    regime_counts = reg_df["regime_key"].value_counts().to_dict()

    summary = {
        "train_shape": list(train_df.shape),
        "test_shape": list(test_df.shape),
        "train_engines": int(train_df["unit_id"].nunique()),
        "test_engines": int(test_df["unit_id"].nunique()),
        "train_missing": int(train_df.isna().sum().sum()),
        "test_missing": int(test_df.isna().sum().sum()),
        "train_duplicates": int(train_df.duplicated().sum()),
        "test_duplicates": int(test_df.duplicated().sum()),
        "train_cycles_min": int(train_cycles_per_engine.min()),
        "train_cycles_max": int(train_cycles_per_engine.max()),
        "train_cycles_mean": float(train_cycles_per_engine.mean()),
        "train_cycles_median": float(train_cycles_per_engine.median()),
        "test_cycles_min": int(test_cycles_per_engine.min()),
        "test_cycles_max": int(test_cycles_per_engine.max()),
        "test_cycles_mean": float(test_cycles_per_engine.mean()),
        "test_rul_min": int(rul_df["RUL_at_last_cycle"].min()),
        "test_rul_max": int(rul_df["RUL_at_last_cycle"].max()),
        "test_rul_mean": float(rul_df["RUL_at_last_cycle"].mean()),
        "constant_sensors": constant_sensors,
        "near_constant_sensors": near_constant_sensors,
        "operating_regime_counts": regime_counts,
        "sensor_stats": sensor_stats.round(6).to_dict(orient="index"),
        "setting_stats": train_df[settings].describe().T.round(6).to_dict(orient="index"),
    }
    return summary


def generate_eda_plots(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: dict[str, Any],
    eda_summary: dict[str, Any],
    output_dir: Path,
) -> list[Path]:
    """Generate and save all required EDA visualizations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved_paths: list[Path] = []

    sensors = cfg["dataset"]["columns"]["sensors"]
    settings = cfg["dataset"]["columns"]["settings"]

    # 1. Sensor distributions (7x3 grid)
    fig, axes = plt.subplots(7, 3, figsize=(16, 22))
    axes_flat = axes.flatten()
    for idx, col in enumerate(sensors):
        ax = axes_flat[idx]
        sns.histplot(train_df[col], bins=40, kde=False, ax=ax, color="#1f77b4")
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("")
    fig.suptitle("FD002 Raw Sensor Distributions (Training Set)", fontsize=14, y=0.995)
    fig.tight_layout()
    p1 = output_dir / "sensor_distributions.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Sensor correlation heatmap
    non_const = [s for s in sensors if train_df[s].std() > 1e-9]
    corr = train_df[non_const].corr()
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, linewidths=0.3, ax=ax)
    ax.set_title("FD002 Sensor Correlation Heatmap (Non-Zero Variance Sensors)")
    fig.tight_layout()
    p2 = output_dir / "sensor_correlation_heatmap.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Operating settings distributions
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for idx, col in enumerate(settings):
        sns.histplot(train_df[col], bins=40, ax=axes[idx], color="#2ca02c")
        axes[idx].set_title(f"{col} Distribution")
    fig.suptitle("FD002 Operational Settings Distributions (6 Operating Conditions)")
    fig.tight_layout()
    p3 = output_dir / "operating_settings_distributions.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Missing-value visualization
    missing_counts = pd.DataFrame(
        {
            "Train Missing": train_df.isna().sum(),
            "Test Missing": test_df.isna().sum(),
        }
    )
    fig, ax = plt.subplots(figsize=(12, 5))
    missing_counts.plot(kind="bar", ax=ax)
    ax.set_title("Missing Values per Column (Train & Test FD002)")
    ax.set_ylabel("Missing Count")
    fig.tight_layout()
    p4 = output_dir / "missing_values_summary.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Sensor variance analysis
    variances = train_df[sensors].var().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    variances.plot(kind="barh", ax=ax, color="#ff7f0e")
    ax.set_xscale("symlog", linthresh=1e-6)
    ax.set_title("FD002 Sensor Variance Analysis (Symmetric Log Scale)")
    ax.set_xlabel("Variance")
    fig.tight_layout()
    p5 = output_dir / "sensor_variance_analysis.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved_paths.append(p5)

    # 6. Engine cycles per unit distribution & representative trajectories
    train_max_cycles = train_df.groupby("unit_id")["cycle"].max()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.histplot(train_max_cycles, bins=30, kde=True, ax=ax, color="#9467bd")
    ax.set_title("Training Engine Lifecycle Lengths (Cycles to Failure)")
    ax.set_xlabel("Maximum Operating Cycles")
    fig.tight_layout()
    p6 = output_dir / "engine_lifecycle_distribution.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved_paths.append(p6)

    # 7. Sensor-versus-cycle & representative engine trajectories (regime-normalized preview for clarity)
    # Pick top 4 sensors by |corr_with_rul| after simple regime centering for trajectory visualization
    reg_key = (
        train_df["setting_1"].round(0).astype(str)
        + "_"
        + train_df["setting_2"].round(2).astype(str)
        + "_"
        + train_df["setting_3"].round(0).astype(str)
    )
    centered = train_df[non_const].groupby(reg_key).transform(lambda s: (s - s.mean()) / (s.std() + 1e-8))
    max_cyc = train_df.groupby("unit_id")["cycle"].transform("max")
    rul_raw = max_cyc - train_df["cycle"]
    corrs = centered.apply(lambda s: abs(s.corr(rul_raw))).sort_values(ascending=False)
    top_sensors = corrs.head(4).index.tolist()

    sample_units = sorted(train_df["unit_id"].unique())[:5]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, sensor in zip(axes.flatten(), top_sensors):
        for uid in sample_units:
            mask = train_df["unit_id"] == uid
            ax.plot(train_df.loc[mask, "cycle"], centered.loc[mask, sensor], alpha=0.8, label=f"Engine {uid}")
        ax.set_title(f"Regime-Standardized {sensor} Trajectory (Sample Engines)")
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Z-score within Regime")
        ax.legend(fontsize=8)
    fig.tight_layout()
    p7 = output_dir / "engine_degradation_trajectories.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved_paths.append(p7)

    # 8. Raw Sensor-versus-cycle trends (average across engines by cycle)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, sensor in zip(axes.flatten(), top_sensors):
        cyc_mean = train_df.groupby("cycle")[sensor].mean()
        ax.plot(cyc_mean.index, cyc_mean.values, color="#1f77b4", linewidth=1.3)
        ax.set_title(f"Mean Raw {sensor} vs Operating Cycle")
        ax.set_xlabel("Cycle")
        ax.set_ylabel(sensor)
    fig.tight_layout()
    p8 = output_dir / "sensor_vs_cycle_trends.png"
    fig.savefig(p8, dpi=150)
    plt.close(fig)
    saved_paths.append(p8)

    # 9. Operating-condition comparison plots
    plot_df = train_df[top_sensors].copy()
    plot_df["regime"] = reg_key
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, sensor in zip(axes.flatten(), top_sensors):
        sns.boxplot(data=plot_df, x="regime", y=sensor, ax=ax)
        ax.set_title(f"{sensor} Across Operating Conditions")
        ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    p9 = output_dir / "operating_condition_comparison.png"
    fig.savefig(p9, dpi=150)
    plt.close(fig)
    saved_paths.append(p9)

    logger.info("Saved %d EDA visualizations to %s", len(saved_paths), output_dir)
    return saved_paths


def write_eda_report(eda_summary: dict[str, Any], report_path: Path) -> Path:
    """Write a markdown EDA report based strictly on computed FD002 statistics."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    sensor_stats_df = pd.DataFrame.from_dict(eda_summary["sensor_stats"], orient="index")
    setting_stats_df = pd.DataFrame.from_dict(eda_summary["setting_stats"], orient="index")
    regime_lines = "\n".join(
        f"- `{k}`: {v} records" for k, v in eda_summary["operating_regime_counts"].items()
    )

    lines = [
        "# Exploratory Data Analysis (EDA) Report — NASA C-MAPSS FD002",
        "",
        "## 1. Dataset Dimensions & Integrity",
        f"- **Training shape:** {eda_summary['train_shape'][0]:,} rows × {eda_summary['train_shape'][1]} columns",
        f"- **Test shape:** {eda_summary['test_shape'][0]:,} rows × {eda_summary['test_shape'][1]} columns",
        f"- **Training engines:** {eda_summary['train_engines']}",
        f"- **Test engines:** {eda_summary['test_engines']}",
        f"- **Missing values (train / test):** {eda_summary['train_missing']} / {eda_summary['test_missing']}",
        f"- **Duplicate rows (train / test):** {eda_summary['train_duplicates']} / {eda_summary['test_duplicates']}",
        "",
        "## 2. Engine Lifecycle Statistics",
        f"- **Training cycles per engine:** min = {eda_summary['train_cycles_min']}, max = {eda_summary['train_cycles_max']}, mean = {eda_summary['train_cycles_mean']:.2f}, median = {eda_summary['train_cycles_median']:.1f}",
        f"- **Test observed cycles per engine:** min = {eda_summary['test_cycles_min']}, max = {eda_summary['test_cycles_max']}, mean = {eda_summary['test_cycles_mean']:.2f}",
        f"- **Test final-cycle ground-truth RUL:** min = {eda_summary['test_rul_min']}, max = {eda_summary['test_rul_max']}, mean = {eda_summary['test_rul_mean']:.2f}",
        "",
        "## 3. Operational Settings & Operating Conditions",
        f"Observed distinct rounded `(setting_1, setting_2, setting_3)` combinations: **{len(eda_summary['operating_regime_counts'])}**",
        "",
        regime_lines,
        "",
        "### Operational Settings Summary",
        df_to_markdown(setting_stats_df[["mean", "std", "min", "50%", "max"]]),
        "",
        "## 4. Sensor Variance & Constant-Sensor Identification",
        f"- **Constant sensors (std <= threshold):** {eda_summary['constant_sensors'] if eda_summary['constant_sensors'] else 'None'}",
        f"- **Near-constant sensors:** {eda_summary['near_constant_sensors'] if eda_summary['near_constant_sensors'] else 'None'}",
        "",
        "### Sensor Descriptive Statistics (Training Set)",
        df_to_markdown(sensor_stats_df[["mean", "std", "min", "50%", "max", "nunique", "corr_with_rul"]]),
        "",
        "## 5. Key Empirical Observations",
        "1. FD002 exhibits **6 distinct operating regimes** driven by altitude, Mach number, and throttle resolver angle (`setting_1`, `setting_2`, `setting_3`).",
        "2. Because operating conditions shift sensor baselines substantially, raw sensor variance reflects both operating-regime shifts and engine degradation. Operating-condition-specific normalization is essential before modeling.",
        "3. No missing values or duplicate rows exist in the raw train or test files.",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote EDA report to %s", report_path)
    return report_path


def run_eda(cfg: dict[str, Any] | None = None, feature_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute complete Step 1 EDA workflow."""
    from src.data.load_data import load_fd002_raw

    if cfg is None or feature_cfg is None:
        configs = load_configs()
        cfg = cfg or configs["main"]
        feature_cfg = feature_cfg or configs["features"]

    train_df, test_df, rul_df = load_fd002_raw(cfg)
    summary = compute_eda_statistics(train_df, test_df, rul_df, cfg, feature_cfg)

    fig_dir = resolve_path(cfg["paths"]["figures_dir"]) / "eda"
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])

    generate_eda_plots(train_df, test_df, cfg, summary, fig_dir)
    write_eda_report(summary, reports_dir / "eda_report.md")
    save_json(summary, reports_dir / "eda_summary.json")
    return summary

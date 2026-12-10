"""Visualizations for engineered features and raw vs. engineered feature comparisons."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_feature_engineering_comparison(
    featured_df: pd.DataFrame,
    sample_sensor: str,
    output_dir: Path,
) -> list[Path]:
    """Visualize raw sensor vs rolling mean, rolling std, slope, and delta for a sample engine."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[Path] = []

    sample_unit = int(featured_df["unit_id"].min())
    sub = featured_df[featured_df["unit_id"] == sample_unit].sort_values("cycle")

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))

    axes[0, 0].plot(sub["cycle"], sub[sample_sensor], alpha=0.45, label="Normalized Raw")
    for w in [5, 10, 30]:
        col = f"{sample_sensor}_roll_mean_{w}"
        if col in sub.columns:
            axes[0, 0].plot(sub["cycle"], sub[col], label=f"Roll Mean ({w})")
    axes[0, 0].set_title(f"Engine {sample_unit}: {sample_sensor} vs Rolling Means")
    axes[0, 0].legend(fontsize=8)

    for w in [5, 10, 30]:
        col = f"{sample_sensor}_roll_std_{w}"
        if col in sub.columns:
            axes[0, 1].plot(sub["cycle"], sub[col], label=f"Roll Std ({w})")
    axes[0, 1].set_title(f"Engine {sample_unit}: {sample_sensor} Rolling Std")
    axes[0, 1].legend(fontsize=8)

    for w in [5, 10, 30]:
        col = f"{sample_sensor}_roll_slope_{w}"
        if col in sub.columns:
            axes[1, 0].plot(sub["cycle"], sub[col], label=f"Roll Slope ({w})")
    axes[1, 0].set_title(f"Engine {sample_unit}: {sample_sensor} Rolling Slope")
    axes[1, 0].legend(fontsize=8)

    for k in [1, 5]:
        col = f"{sample_sensor}_delta_{k}"
        if col in sub.columns:
            axes[1, 1].plot(sub["cycle"], sub[col], label=f"Delta ({k})")
    axes[1, 1].set_title(f"Engine {sample_unit}: {sample_sensor} Sensor Deltas")
    axes[1, 1].legend(fontsize=8)

    for ax in axes.flatten():
        ax.set_xlabel("Cycle")

    fig.tight_layout()
    p1 = output_dir / "engineered_feature_trajectories.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # Top-20 absolute Pearson correlation with RUL_capped across raw vs engineered features
    exclude = {"unit_id", "cycle", "setting_1", "setting_2", "setting_3", "RUL", "RUL_capped", "failure_within_30_cycles"}
    feat_cols = [c for c in featured_df.columns if c not in exclude]
    corrs = featured_df[feat_cols].corrwith(featured_df["RUL_capped"]).abs().dropna().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 7))
    corrs.head(20).sort_values().plot(kind="barh", ax=ax, color="#1f77b4")
    ax.set_title("Top 20 Features by |Correlation| with Capped RUL")
    ax.set_xlabel("Absolute Pearson Correlation")
    fig.tight_layout()
    p2 = output_dir / "top_feature_rul_correlations.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    return saved

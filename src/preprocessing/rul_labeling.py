"""Remaining Useful Life (RUL) labeling and failure-horizon target construction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def add_training_rul_labels(
    train_df: pd.DataFrame,
    rul_cap: int = 125,
    failure_horizon: int = 30,
) -> pd.DataFrame:
    """Compute original RUL, capped RUL, and failure-within-horizon binary label for training data.

    Formula:
        RUL = MaxCycle(unit_id) - cycle
        RUL_capped = min(RUL, rul_cap)
        failure_within_30_cycles = 1 if RUL <= failure_horizon else 0
    """
    df = train_df.copy()
    max_cycle = df.groupby("unit_id")["cycle"].transform("max")
    df["RUL"] = (max_cycle - df["cycle"]).astype(int)
    df["RUL_capped"] = df["RUL"].clip(upper=rul_cap).astype(int)
    df["failure_within_30_cycles"] = (df["RUL"] <= failure_horizon).astype(int)
    return df


def add_test_rul_labels(
    test_df: pd.DataFrame,
    rul_df: pd.DataFrame,
    rul_cap: int = 125,
    failure_horizon: int = 30,
) -> pd.DataFrame:
    """Reconstruct true RUL for every test cycle using RUL_FD002.txt.

    Formula:
        RUL_at_cycle = RUL_at_last_observed_cycle + (Last Observed Cycle - Current Cycle)
    Never assumes the last observed test cycle is failure!
    """
    df = test_df.copy()
    last_cycles = df.groupby("unit_id")["cycle"].transform("max")
    rul_map = rul_df.set_index("unit_id")["RUL_at_last_cycle"]
    if df["unit_id"].map(rul_map).isna().any():
        missing_ids = df.loc[df["unit_id"].map(rul_map).isna(), "unit_id"].unique().tolist()
        raise ValueError(f"Missing ground-truth final RUL for test unit_ids: {missing_ids}")

    final_rul = df["unit_id"].map(rul_map).astype(int)
    df["RUL"] = (final_rul + (last_cycles - df["cycle"])).astype(int)
    df["RUL_capped"] = df["RUL"].clip(upper=rul_cap).astype(int)
    df["failure_within_30_cycles"] = (df["RUL"] <= failure_horizon).astype(int)
    return df


def plot_rul_distributions(
    train_labeled: pd.DataFrame,
    test_labeled: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    """Generate RUL histogram, capped vs uncapped comparison, and engine-wise RUL curves."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[Path] = []

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(train_labeled["RUL"], bins=40, ax=axes[0], color="#1f77b4")
    axes[0].set_title("Training Uncapped RUL Distribution")
    axes[0].set_xlabel("RUL (cycles)")

    sns.histplot(train_labeled["RUL_capped"], bins=35, ax=axes[1], color="#2ca02c")
    axes[1].set_title("Training Piecewise-Linear Capped RUL Distribution (Cap = 125)")
    axes[1].set_xlabel("RUL_capped (cycles)")

    fig.tight_layout()
    p1 = output_dir / "rul_distribution_histogram.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # Engine-wise RUL plots for sample engines
    sample_units = sorted(train_labeled["unit_id"].unique())[:6]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for uid in sample_units:
        sub = train_labeled[train_labeled["unit_id"] == uid].sort_values("cycle")
        ax.plot(sub["cycle"], sub["RUL_capped"], label=f"Train Engine {uid} (Capped)")
        ax.plot(sub["cycle"], sub["RUL"], linestyle="--", alpha=0.4)
    ax.axhline(30, color="red", linestyle=":", label="Failure Horizon (30 cycles)")
    ax.axhline(80, color="orange", linestyle=":", label="Warning Threshold (80 cycles)")
    ax.set_title("Engine-wise RUL Trajectories (Solid: Capped, Dashed: Uncapped)")
    ax.set_xlabel("Operating Cycle")
    ax.set_ylabel("Remaining Useful Life (cycles)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    p2 = output_dir / "engine_wise_rul_trajectories.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # Test final-cycle RUL distribution
    test_last = test_labeled.sort_values("cycle").groupby("unit_id").tail(1)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.histplot(test_last["RUL"], bins=30, ax=ax, color="#9467bd")
    ax.axvline(30, color="red", linestyle="--", label="Failure Horizon (30 cycles)")
    ax.set_title("Official Test Set Final-Observed-Cycle True RUL Distribution")
    ax.set_xlabel("True RUL at Final Observed Cycle")
    ax.legend()
    fig.tight_layout()
    p3 = output_dir / "test_final_rul_distribution.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    logger.info("Saved %d RUL labeling plots to %s", len(saved), output_dir)
    return saved

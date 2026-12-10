"""Evaluation and class-imbalance visualizations (Steps 8, 9, and Experiments 3-7)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, confusion_matrix


def plot_class_imbalance_and_thresholds(
    y_train_clf: np.ndarray,
    oof_probs: np.ndarray,
    threshold_records: list[dict[str, Any]],
    optimal_threshold: float,
    best_clf_name: str,
    output_dir: Path,
) -> list[Path]:
    """Generate Step 8 plots: class distribution and threshold trade-off curves."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[Path] = []

    # 1. Class distribution plot
    counts = pd.Series(y_train_clf).value_counts().sort_index()
    labels = ["Non-Failure (RUL > 30)", "Failure <= 30 Cycles"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, [counts.get(0, 0), counts.get(1, 0)], color=["#2ca02c", "#d62728"])
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{int(b.get_height()):,}", ha="center", va="bottom")
    ax.set_title("Training Set Class Distribution (Failure Within 30 Operating Cycles)")
    ax.set_ylabel("Number of Engine Cycles")
    fig.tight_layout()
    p1 = output_dir / "class_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Threshold comparison curve (Precision, Recall, F1, F2)
    th_df = pd.DataFrame(threshold_records)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(th_df["threshold"], th_df["precision"], marker="o", label="Precision")
    ax.plot(th_df["threshold"], th_df["recall"], marker="s", label="Recall")
    ax.plot(th_df["threshold"], th_df["f1"], marker="^", label="F1-Score")
    ax.plot(th_df["threshold"], th_df["f2"], marker="d", label="F2-Score (Recall-weighted)")
    ax.axvline(optimal_threshold, color="black", linestyle="--", label=f"Selected Threshold = {optimal_threshold:.2f}")
    ax.set_title(f"Classification Threshold Tuning Trade-Off ({best_clf_name} OOF CV)")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    p2 = output_dir / "threshold_tuning_tradeoff.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    return saved


def plot_model_comparisons_and_diagnostics(
    reg_test_df: pd.DataFrame,
    clf_test_df: pd.DataFrame,
    reg_cv_folds: pd.DataFrame,
    clf_cv_folds: pd.DataFrame,
    y_test_rul_capped: np.ndarray,
    best_reg_preds: np.ndarray,
    best_reg_name: str,
    y_test_clf: np.ndarray,
    test_probs_map: dict[str, np.ndarray],
    best_clf_name: str,
    best_threshold: float,
    output_dir: Path,
) -> list[Path]:
    """Generate Step 9 comparison charts, PR/ROC curves, confusion matrices, and fold plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[Path] = []

    # 1. Regression comparison chart
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    reg_sorted = reg_test_df.sort_values("rmse")
    sns.barplot(data=reg_sorted, x="rmse", y="model", ax=axes[0], color="#1f77b4")
    axes[0].set_title("Test RMSE (Lower is Better)")
    sns.barplot(data=reg_sorted, x="mae", y="model", ax=axes[1], color="#2ca02c")
    axes[1].set_title("Test MAE (Lower is Better)")
    sns.barplot(data=reg_sorted, x="nasa_score_total", y="model", ax=axes[2], color="#ff7f0e")
    axes[2].set_title("Test NASA Score (Lower is Better)")
    axes[2].set_xscale("log")
    fig.suptitle("Regression Model Comparison on Official FD002 Test Set (259 Engines)")
    fig.tight_layout()
    p1 = output_dir / "regression_model_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Classification comparison chart
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    clf_sorted = clf_test_df.sort_values("pr_auc", ascending=False)
    sns.barplot(data=clf_sorted, x="pr_auc", y="model", ax=axes[0], color="#9467bd")
    axes[0].set_title("Test PR-AUC (Higher is Better)")
    sns.barplot(data=clf_sorted, x="roc_auc", y="model", ax=axes[1], color="#1f77b4")
    axes[1].set_title("Test ROC-AUC (Higher is Better)")
    sns.barplot(data=clf_sorted, x="recall", y="model", ax=axes[2], color="#d62728")
    axes[2].set_title("Test Recall (Higher is Better)")
    fig.suptitle("Failure Classification Comparison on Official FD002 Test Set (259 Engines)")
    fig.tight_layout()
    p2 = output_dir / "classification_model_comparison.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Predicted vs Actual RUL scatter
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_test_rul_capped, best_reg_preds, alpha=0.65, edgecolors="k", linewidth=0.4)
    lims = [0, max(float(np.max(y_test_rul_capped)), float(np.max(best_reg_preds))) + 5]
    axes[0].plot(lims, lims, "r--", label="Ideal Prediction")
    axes[0].set_xlabel("Actual Capped RUL")
    axes[0].set_ylabel("Predicted RUL")
    axes[0].set_title(f"Predicted vs Actual RUL ({best_reg_name})")
    axes[0].legend()

    errors = best_reg_preds - y_test_rul_capped
    sns.histplot(errors, bins=25, kde=True, ax=axes[1], color="#1f77b4")
    axes[1].axvline(0, color="red", linestyle="--")
    axes[1].set_xlabel("Prediction Error (Predicted - Actual)")
    axes[1].set_title("RUL Prediction Error Distribution")
    fig.tight_layout()
    p3 = output_dir / "predicted_vs_actual_rul_test.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Precision-Recall and ROC curves across models
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for m_name, probs in test_probs_map.items():
        PrecisionRecallDisplay.from_predictions(y_test_clf, probs, name=m_name, ax=axes[0])
        RocCurveDisplay.from_predictions(y_test_clf, probs, name=m_name, ax=axes[1])
    axes[0].set_title("Precision-Recall Curve (Official FD002 Test Set)")
    axes[1].set_title("ROC Curve (Official FD002 Test Set)")
    fig.tight_layout()
    p4 = output_dir / "precision_recall_and_roc_curves.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. Confusion Matrices (Baseline Logistic Regression vs Best Model)
    compare_names = []
    if "logistic_regression" in test_probs_map:
        compare_names.append("logistic_regression")
    if best_clf_name not in compare_names:
        compare_names.append(best_clf_name)
    if "stacking" in test_probs_map and "stacking" not in compare_names:
        compare_names.append("stacking")

    fig, axes = plt.subplots(1, len(compare_names), figsize=(5.5 * len(compare_names), 4.8))
    if len(compare_names) == 1:
        axes = [axes]
    for ax, m_name in zip(axes, compare_names):
        th = best_threshold if m_name == best_clf_name else 0.5
        preds = (test_probs_map[m_name] >= th).astype(int)
        cm = confusion_matrix(y_test_clf, preds, labels=[0, 1])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Healthy/Warn", "Fail <=30"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{m_name} (th={th:.2f})")
    fig.tight_layout()
    p5 = output_dir / "confusion_matrices.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    # 6. Fold-wise performance (Experiment 7)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    sns.lineplot(data=reg_cv_folds, x="fold", y="rmse", hue="model", marker="o", ax=axes[0])
    axes[0].set_title("GroupKFold RMSE Across Engine Folds")
    axes[0].set_xlabel("Fold")
    axes[0].set_ylabel("RMSE")

    sns.lineplot(data=clf_cv_folds, x="fold", y="pr_auc", hue="model", marker="o", ax=axes[1])
    axes[1].set_title("GroupKFold PR-AUC Across Engine Folds")
    axes[1].set_xlabel("Fold")
    axes[1].set_ylabel("PR-AUC")
    fig.tight_layout()
    p6 = output_dir / "fold_wise_performance.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6)

    return saved

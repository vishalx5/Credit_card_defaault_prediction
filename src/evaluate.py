"""
Evaluation metrics and visualization helpers for binary default risk classification.

Prioritizes Default-class (1) Recall, Precision, F1-score, ROC-AUC, and
Precision-Recall AUC alongside Confusion Matrices rather than relying on Accuracy alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    model_name: str = "Model",
) -> dict[str, Any]:
    """Compute all required binary classification metrics at a given probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "Model": model_name,
        "Threshold": round(float(threshold), 3),
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1_Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, y_prob)), 4),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def find_optimal_threshold(
    y_true: pd.Series | np.ndarray,
    y_oof_prob: np.ndarray,
    min_precision: float = 0.40,
) -> tuple[float, pd.DataFrame]:
    """Select the probability threshold maximizing F1 on out-of-fold training probabilities.

    Enforces a minimum precision floor so Recall gains do not cause excessive false alarms.
    """
    thresholds = np.round(np.arange(0.20, 0.76, 0.02), 2)
    rows = []
    for thr in thresholds:
        y_pred = (y_oof_prob >= thr).astype(int)
        rows.append(
            {
                "Threshold": float(thr),
                "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "F1_Score": float(f1_score(y_true, y_pred, zero_division=0)),
                "Accuracy": float(accuracy_score(y_true, y_pred)),
            }
        )
    sweep_df = pd.DataFrame(rows)
    eligible = sweep_df[sweep_df["Precision"] >= min_precision]
    pool = eligible if not eligible.empty else sweep_df
    best_row = pool.sort_values(by=["F1_Score", "Recall"], ascending=False).iloc[0]
    return float(best_row["Threshold"]), sweep_df


def save_model_comparison_plots(
    comparison_df: pd.DataFrame,
    probs_dict: dict[str, np.ndarray],
    y_test: pd.Series | np.ndarray,
    figures_dir: Path,
) -> None:
    """Save bar comparison, ROC/PR curves, and confusion matrix plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Metric comparison bar chart
    melted = comparison_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC", "PR_AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(12, 5.5))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model", ax=ax)
    ax.set_title("Model Performance Comparison Across Key Evaluation Metrics")
    ax.set_ylim(0, 1.0)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(figures_dir / "11_model_comparison_metrics.png")
    plt.close(fig)

    # 2. ROC & Precision-Recall curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for name, probs in probs_dict.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_val = roc_auc_score(y_test, probs)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC = {roc_val:.3f})", linewidth=1.8)

        prec, rec, _ = precision_recall_curve(y_test, probs)
        pr_val = average_precision_score(y_test, probs)
        axes[1].plot(rec, prec, label=f"{name} (AP = {pr_val:.3f})", linewidth=1.8)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(fontsize=8.5)

    baseline_pos = float(np.mean(y_test))
    axes[1].axhline(baseline_pos, color="k", linestyle="--", alpha=0.5, label=f"Baseline ({baseline_pos:.2f})")
    axes[1].set_title("Precision-Recall Curves (Default Class)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "12_roc_and_pr_curves.png")
    plt.close(fig)

    # 3. Confusion matrices grid (up to 4 baseline models)
    n_models = len(comparison_df)
    cols = 2
    rows = int(np.ceil(n_models / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10.5, 4.3 * rows))
    axes_flat = np.array(axes).ravel()
    for idx, (_, row) in enumerate(comparison_df.iterrows()):
        cm = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred: No Default", "Pred: Default"],
            yticklabels=["Actual: No Default", "Actual: Default"],
            ax=axes_flat[idx],
        )
        axes_flat[idx].set_title(f"{row['Model']} (Thr={row['Threshold']})")
    for j in range(n_models, len(axes_flat)):
        axes_flat[j].axis("off")
    fig.tight_layout()
    fig.savefig(figures_dir / "13_confusion_matrices.png")
    plt.close(fig)

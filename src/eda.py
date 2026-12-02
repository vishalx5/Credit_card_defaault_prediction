"""
Exploratory Data Analysis (EDA) script for the UCI Credit Card Default dataset.

Generates publication-quality visualizations for every required feature group and
saves them under ``reports/figures/`` along with a JSON summary of observed EDA
statistics so notebooks and reports cite verified numbers only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for reliable file export
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    BILL_AMT_COLS,
    FIGURES_DIR,
    PAY_AMT_COLS,
    PAY_STATUS_COLS,
    RAW_TARGET_COL,
    REPORTS_DIR,
)
from src.data_loader import load_raw_dataset

sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 11


def _clean_for_eda(df: pd.DataFrame) -> pd.DataFrame:
    """Create a readable copy of the raw data with human-friendly labels for plots."""
    eda_df = df.copy()
    eda_df["Target_Label"] = eda_df[RAW_TARGET_COL].map({0: "No Default (0)", 1: "Default (1)"})
    eda_df["Gender_Label"] = eda_df["SEX"].map({1: "Male", 2: "Female"})
    eda_df["Education_Clean"] = eda_df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    eda_df["Education_Label"] = eda_df["Education_Clean"].map(
        {1: "Graduate School", 2: "University", 3: "High School", 4: "Others"}
    )
    eda_df["Marriage_Clean"] = eda_df["MARRIAGE"].replace({0: 3})
    eda_df["Marriage_Label"] = eda_df["Marriage_Clean"].map(
        {1: "Married", 2: "Single", 3: "Others"}
    )
    return eda_df


def run_eda(figures_dir: Path = FIGURES_DIR, reports_dir: Path = REPORTS_DIR) -> dict[str, Any]:
    """Run full EDA, save 10 figures, and return/save observed EDA metrics."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_dataset()
    df = _clean_for_eda(raw_df)
    summary: dict[str, Any] = {}

    # 1. Default vs Non-Default Distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df[RAW_TARGET_COL].value_counts().sort_index()
    bars = ax.bar(["No Default (0)", "Default (1)"], counts.values, color=["#2a9d8f", "#e76f51"])
    for bar, count in zip(bars, counts.values):
        pct = count / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 300,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_title("Target Variable Distribution: Default vs. Non-Default")
    ax.set_ylabel("Number of Customers")
    ax.set_ylim(0, counts.max() * 1.18)
    fig.tight_layout()
    fig.savefig(figures_dir / "01_target_distribution.png")
    plt.close(fig)

    summary["target_distribution"] = {
        "no_default_count": int(counts.loc[0]),
        "default_count": int(counts.loc[1]),
        "default_rate_pct": round(float(counts.loc[1] / len(df) * 100), 2),
    }

    # 2. Gender Distribution & Default Rate
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.countplot(data=df, x="Gender_Label", hue="Target_Label", ax=axes[0], palette=["#2a9d8f", "#e76f51"])
    axes[0].set_title("Customer Count by Gender & Default Status")
    axes[0].set_xlabel("Gender")
    axes[0].set_ylabel("Count")

    gender_rate = df.groupby("Gender_Label")[RAW_TARGET_COL].mean().mul(100).round(2)
    sns.barplot(x=gender_rate.index, y=gender_rate.values, ax=axes[1], color="#457b9d")
    for idx, val in enumerate(gender_rate.values):
        axes[1].text(idx, val + 0.5, f"{val:.2f}%", ha="center", fontweight="bold")
    axes[1].set_title("Default Rate (%) by Gender")
    axes[1].set_xlabel("Gender")
    axes[1].set_ylabel("Default Rate (%)")
    axes[1].set_ylim(0, gender_rate.max() * 1.2)
    fig.tight_layout()
    fig.savefig(figures_dir / "02_gender_distribution.png")
    plt.close(fig)
    summary["gender_default_rate_pct"] = gender_rate.to_dict()

    # 3. Age Distribution by Default Status
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.histplot(
        data=df,
        x="AGE",
        hue="Target_Label",
        bins=30,
        kde=True,
        stat="density",
        common_norm=False,
        palette=["#2a9d8f", "#e76f51"],
        ax=ax,
    )
    ax.set_title("Age Density Distribution by Default Status")
    ax.set_xlabel("Age (Years)")
    ax.set_ylabel("Density")
    fig.tight_layout()
    fig.savefig(figures_dir / "03_age_distribution.png")
    plt.close(fig)
    summary["age_mean_by_target"] = df.groupby(RAW_TARGET_COL)["AGE"].mean().round(2).to_dict()

    # 4. Education and Marital Status vs Default Rate
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    edu_order = ["Graduate School", "University", "High School", "Others"]
    edu_rate = df.groupby("Education_Label")[RAW_TARGET_COL].mean().reindex(edu_order).mul(100).round(2)
    sns.barplot(x=edu_rate.index, y=edu_rate.values, ax=axes[0], color="#457b9d")
    for idx, val in enumerate(edu_rate.values):
        axes[0].text(idx, val + 0.5, f"{val:.2f}%", ha="center", fontweight="bold")
    axes[0].set_title("Default Rate (%) by Education Level")
    axes[0].set_xlabel("Education (Undocumented 0,5,6 grouped into Others)")
    axes[0].set_ylabel("Default Rate (%)")
    axes[0].set_ylim(0, edu_rate.max() * 1.2)
    axes[0].tick_params(axis="x", rotation=12)

    mar_order = ["Married", "Single", "Others"]
    mar_rate = df.groupby("Marriage_Label")[RAW_TARGET_COL].mean().reindex(mar_order).mul(100).round(2)
    sns.barplot(x=mar_rate.index, y=mar_rate.values, ax=axes[1], color="#6d597a")
    for idx, val in enumerate(mar_rate.values):
        axes[1].text(idx, val + 0.5, f"{val:.2f}%", ha="center", fontweight="bold")
    axes[1].set_title("Default Rate (%) by Marital Status")
    axes[1].set_xlabel("Marital Status (Undocumented 0 grouped into Others)")
    axes[1].set_ylabel("Default Rate (%)")
    axes[1].set_ylim(0, mar_rate.max() * 1.2)
    fig.tight_layout()
    fig.savefig(figures_dir / "04_education_marriage_default.png")
    plt.close(fig)
    summary["education_default_rate_pct"] = edu_rate.to_dict()
    summary["marriage_default_rate_pct"] = mar_rate.to_dict()

    # 5. Credit Limit (LIMIT_BAL) Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(
        data=df,
        x="LIMIT_BAL",
        hue="Target_Label",
        bins=35,
        kde=True,
        stat="density",
        common_norm=False,
        palette=["#2a9d8f", "#e76f51"],
        ax=axes[0],
    )
    axes[0].set_title("Credit Limit Density by Default Status")
    axes[0].set_xlabel("Credit Limit (NT$)")

    sns.boxplot(data=df, x="Target_Label", y="LIMIT_BAL", palette=["#2a9d8f", "#e76f51"], ax=axes[1])
    axes[1].set_title("Credit Limit Boxplot by Default Status")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Credit Limit (NT$)")
    fig.tight_layout()
    fig.savefig(figures_dir / "05_credit_limit_distribution.png")
    plt.close(fig)
    summary["limit_bal_median_by_target"] = df.groupby(RAW_TARGET_COL)["LIMIT_BAL"].median().to_dict()
    summary["limit_bal_mean_by_target"] = df.groupby(RAW_TARGET_COL)["LIMIT_BAL"].mean().round(2).to_dict()

    # 6. Payment Status Analysis (PAY_0 .. PAY_6)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    pay0_rate = df.groupby("PAY_0")[RAW_TARGET_COL].agg(["count", "mean"])
    pay0_rate["rate_pct"] = (pay0_rate["mean"] * 100).round(2)
    sns.barplot(x=pay0_rate.index.astype(str), y=pay0_rate["rate_pct"], ax=axes[0], color="#e76f51")
    for idx, val in enumerate(pay0_rate["rate_pct"].values):
        axes[0].text(idx, val + 1.2, f"{val:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_title("Default Rate (%) by Most Recent Repayment Status (PAY_0)")
    axes[0].set_xlabel("PAY_0 (-2=No Use, -1=Paid Full, 0=Revolving, >=1=Months Delayed)")
    axes[0].set_ylabel("Default Rate (%)")
    axes[0].set_ylim(0, 105)

    # Trend across 6 months: default rate when any delay (>=1) vs no delay (<=0)
    monthly_delay_rates = []
    for col in PAY_STATUS_COLS:
        delayed = df[df[col] >= 1][RAW_TARGET_COL].mean() * 100
        on_time = df[df[col] <= 0][RAW_TARGET_COL].mean() * 100
        monthly_delay_rates.append({"Month": col, "Delayed (>=1)": round(delayed, 2), "On-Time/No Use (<=0)": round(on_time, 2)})
    delay_df = pd.DataFrame(monthly_delay_rates)
    delay_melted = delay_df.melt(id_vars="Month", var_name="Status", value_name="Default Rate (%)")
    sns.lineplot(data=delay_melted, x="Month", y="Default Rate (%)", hue="Status", marker="o", ax=axes[1], palette=["#e76f51", "#2a9d8f"])
    axes[1].set_title("Default Rate Over 6 Months: Delayed vs. On-Time Status")
    axes[1].set_ylim(0, 80)
    fig.tight_layout()
    fig.savefig(figures_dir / "06_payment_status_analysis.png")
    plt.close(fig)
    summary["pay0_default_rate_pct"] = pay0_rate["rate_pct"].to_dict()

    # 7. Bill Amount Analysis
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    bill_means = df.groupby("Target_Label")[BILL_AMT_COLS].mean().T
    bill_means.plot(kind="line", marker="o", ax=axes[0], color=["#2a9d8f", "#e76f51"])
    axes[0].set_title("Mean Monthly Bill Amount (Sep -> Apr 2005)")
    axes[0].set_ylabel("Mean Bill Amount (NT$)")
    axes[0].set_xlabel("Statement Month")

    df["AVG_BILL_AMT"] = df[BILL_AMT_COLS].mean(axis=1)
    sns.boxplot(
        data=df,
        x="Target_Label",
        y=np.clip(df["AVG_BILL_AMT"], 0, 250000),
        palette=["#2a9d8f", "#e76f51"],
        ax=axes[1],
    )
    axes[1].set_title("Average 6-Month Bill Amount (Clipped at 250k NT$)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Average Bill Amount (NT$)")
    fig.tight_layout()
    fig.savefig(figures_dir / "07_bill_amount_analysis.png")
    plt.close(fig)

    # 8. Previous Payment Analysis
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    pay_medians = df.groupby("Target_Label")[PAY_AMT_COLS].median().T
    pay_medians.plot(kind="bar", ax=axes[0], color=["#2a9d8f", "#e76f51"])
    axes[0].set_title("Median Monthly Payment Amount by Default Status")
    axes[0].set_ylabel("Median Payment Amount (NT$)")
    axes[0].tick_params(axis="x", rotation=20)

    df["AVG_PAY_AMT_LOG"] = np.log1p(df[PAY_AMT_COLS].mean(axis=1))
    sns.histplot(
        data=df,
        x="AVG_PAY_AMT_LOG",
        hue="Target_Label",
        bins=35,
        stat="density",
        common_norm=False,
        palette=["#2a9d8f", "#e76f51"],
        ax=axes[1],
    )
    axes[1].set_title("Log(1 + Mean Payment Amount) Distribution")
    axes[1].set_xlabel("log1p(Mean Previous Payment in NT$)")
    fig.tight_layout()
    fig.savefig(figures_dir / "08_previous_payment_analysis.png")
    plt.close(fig)
    summary["pay_amt1_median_by_target"] = df.groupby(RAW_TARGET_COL)["PAY_AMT1"].median().to_dict()

    # 9. Correlation Heatmap
    corr_cols = [c for c in raw_df.columns if c != "ID"]
    corr = raw_df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.3, annot=False, ax=ax)
    ax.set_title("Feature & Target Correlation Heatmap (Pearson r)")
    fig.tight_layout()
    fig.savefig(figures_dir / "09_correlation_heatmap.png")
    plt.close(fig)

    target_corr = corr[RAW_TARGET_COL].drop(RAW_TARGET_COL).sort_values(key=abs, ascending=False)
    summary["top_target_correlations"] = target_corr.head(10).round(4).to_dict()

    # 10. Default Rate Across Important Customer Groups (Credit Limit Quartiles x Age Group)
    df["LIMIT_QUARTILE"] = pd.qcut(df["LIMIT_BAL"], q=4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"])
    df["AGE_GROUP"] = pd.cut(df["AGE"], bins=[20, 29, 39, 49, 80], labels=["21-29", "30-39", "40-49", "50+"])
    pivot = df.pivot_table(index="AGE_GROUP", columns="LIMIT_QUARTILE", values=RAW_TARGET_COL, aggfunc="mean", observed=False) * 100

    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "Default Rate (%)"})
    ax.set_title("Default Rate (%) Across Age Groups & Credit Limit Quartiles")
    ax.set_xlabel("Credit Limit Quartile")
    ax.set_ylabel("Age Group")
    fig.tight_layout()
    fig.savefig(figures_dir / "10_group_default_rates.png")
    plt.close(fig)
    summary["limit_quartile_default_rate_pct"] = (
        df.groupby("LIMIT_QUARTILE", observed=False)[RAW_TARGET_COL].mean().mul(100).round(2).to_dict()
    )

    with open(reports_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    results = run_eda()
    print("EDA complete! Saved 10 figures to reports/figures/ and summary to reports/eda_summary.json")
    print(json.dumps(results, indent=2))

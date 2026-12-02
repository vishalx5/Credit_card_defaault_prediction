"""
Data loading and initial inspection utilities for the UCI Credit Card Default dataset.

This module provides functions to read the official Excel file cleanly, validate its
structure, and compute summary diagnostics (shape, types, missing values, duplicates,
categorical anomalies, and statistical summaries).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    DEMOGRAPHIC_COLS,
    PAY_STATUS_COLS,
    RAW_DATASET_PATH,
    RAW_SHEET_NAME,
    RAW_TARGET_COL,
)


def load_raw_dataset(filepath: Path = RAW_DATASET_PATH) -> pd.DataFrame:
    """Load the official UCI Credit Card Default Excel dataset.

    Row 0 of the Excel sheet holds metadata codes (X1..X23, Y), while Row 1 holds
    the actual column headers (ID, LIMIT_BAL, ..., default payment next month).
    Using ``header=1`` loads the proper column names directly.

    Args:
        filepath: Path to ``default of credit card clients.xls``.

    Returns:
        Raw DataFrame containing all 30,000 client records and 25 columns.

    Raises:
        FileNotFoundError: If the raw dataset file does not exist.
    """
    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'. Download it from UCI first."
        )

    df = pd.read_excel(filepath, sheet_name=RAW_SHEET_NAME, header=1, engine="xlrd")
    return df


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute comprehensive structural and statistical diagnostics on the raw DataFrame.

    Args:
        df: Raw DataFrame returned by :func:`load_raw_dataset`.

    Returns:
        Dictionary summarizing shape, columns, dtypes, missing values, duplicates,
        target distribution, categorical distributions, and descriptive statistics.
    """
    feature_cols_no_id = [c for c in df.columns if c != "ID"]

    missing_counts = df.isna().sum()
    missing_nonzero = missing_counts[missing_counts > 0].to_dict()

    exact_duplicates = int(df.duplicated().sum())
    feature_duplicates_no_id = int(df.duplicated(subset=feature_cols_no_id).sum())
    duplicate_ids = int(df["ID"].duplicated().sum()) if "ID" in df.columns else 0

    target_counts = df[RAW_TARGET_COL].value_counts().sort_index().to_dict()
    target_pct = (
        (df[RAW_TARGET_COL].value_counts(normalize=True).sort_index() * 100)
        .round(2)
        .to_dict()
    )

    categorical_check = {
        col: df[col].value_counts().sort_index().to_dict()
        for col in ["SEX", "EDUCATION", "MARRIAGE"] + PAY_STATUS_COLS
        if col in df.columns
    }

    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "total_missing": int(missing_counts.sum()),
        "missing_by_column": missing_nonzero,
        "exact_duplicate_rows": exact_duplicates,
        "duplicate_ids": duplicate_ids,
        "duplicate_feature_rows_excluding_id": feature_duplicates_no_id,
        "target_counts": target_counts,
        "target_percentages": target_pct,
        "categorical_value_counts": categorical_check,
        "numeric_summary": df.describe().T,
        "demographic_cols": DEMOGRAPHIC_COLS,
    }


def print_inspection_report(df: pd.DataFrame) -> None:
    """Print a clean, readable Dataset Understanding report to stdout."""
    info = inspect_dataset(df)

    print("=" * 72)
    print("UCI CREDIT CARD DEFAULT DATASET - INITIAL INSPECTION REPORT")
    print("=" * 72)
    print(f"Shape: {info['shape'][0]:,} rows x {info['shape'][1]} columns")
    print(f"Total missing values: {info['total_missing']}")
    print(f"Exact duplicate rows (with ID): {info['exact_duplicate_rows']}")
    print(f"Duplicate IDs: {info['duplicate_ids']}")
    print(
        "Duplicate feature+target rows (excluding ID): "
        f"{info['duplicate_feature_rows_excluding_id']}"
    )

    print("\n--- Column Data Types ---")
    for col, dtype in info["dtypes"].items():
        print(f"  {col:<28} {dtype}")

    print("\n--- Target Variable Distribution ('default payment next month') ---")
    for cls, cnt in info["target_counts"].items():
        pct = info["target_percentages"][cls]
        label = "No Default (0)" if cls == 0 else "Default (1)"
        print(f"  {label:<18}: {cnt:>6,} ({pct:.2f}%)")

    print("\n--- Categorical & Repayment Status Value Counts ---")
    for col, counts in info["categorical_value_counts"].items():
        print(f"  {col}: {counts}")

    print("\n--- Statistical Summary (Selected Columns / Full Table) ---")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print(info["numeric_summary"][["count", "mean", "std", "min", "50%", "max"]].round(2))


if __name__ == "__main__":
    raw_df = load_raw_dataset()
    print_inspection_report(raw_df)

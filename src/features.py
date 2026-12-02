"""
Domain-specific feature engineering and row-level cleaning transformer.

All transformations in ``BehavioralFeatureEngineer`` are stateless (computed purely
per-row from a customer's own columns), ensuring zero data leakage between training
and testing sets inside Scikit-learn pipelines.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import BILL_AMT_COLS, ID_COL, PAY_AMT_COLS, PAY_STATUS_COLS

# Explicit list of engineered feature names for interpretability and schema tracking
ENGINEERED_FEATURE_NAMES: list[str] = [
    "DELAY_COUNT",
    "MAX_PAY_DELAY",
    "RECENT_VS_OLD_DELAY",
    "AVG_BILL_AMT",
    "AVG_PAY_AMT",
    "CREDIT_UTILIZATION",
    "AVG_UTILIZATION",
    "PAY_TO_BILL_RATIO",
    "BILL_TREND",
    "ZERO_PAY_MONTHS",
]

CATEGORICAL_FEATURES: list[str] = ["SEX", "EDUCATION", "MARRIAGE"]

BASE_NUMERIC_FEATURES: list[str] = (
    ["LIMIT_BAL", "AGE"] + PAY_STATUS_COLS + BILL_AMT_COLS + PAY_AMT_COLS
)

ALL_NUMERIC_FEATURES: list[str] = BASE_NUMERIC_FEATURES + ENGINEERED_FEATURE_NAMES


class BehavioralFeatureEngineer(BaseEstimator, TransformerMixin):
    """Clean undocumented category codes and create credit-risk behavioral features.

    Why these features help predict default:
    - ``DELAY_COUNT`` & ``MAX_PAY_DELAY``: Repeated or severe late payments directly
      reflect cash-flow stress and repayment discipline.
    - ``RECENT_VS_OLD_DELAY``: Captures whether repayment behavior is deteriorating
      (positive) or recovering (negative) from April to September.
    - ``AVG_BILL_AMT`` & ``AVG_PAY_AMT``: Summarize 6-month borrowing vs. repayment scale.
    - ``CREDIT_UTILIZATION`` & ``AVG_UTILIZATION``: High balance-to-limit ratios signal
      credit exhaustion and heightened default probability.
    - ``PAY_TO_BILL_RATIO``: Low repayment relative to billed amounts indicates debt
      accumulation rather than paydown.
    - ``BILL_TREND``: Rising statement balances over 6 months suggest growing debt load.
    - ``ZERO_PAY_MONTHS``: Frequent months with zero payment indicate missed obligations.
    """

    def __init__(self, add_engineered_features: bool = True) -> None:
        self.add_engineered_features = add_engineered_features

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "BehavioralFeatureEngineer":
        """Stateless fit; returns self to satisfy Scikit-learn's Transformer API."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Clean invalid category codes, drop ID if present, and add behavioral features."""
        df = X.copy()

        # Drop non-predictive identifier if present
        if ID_COL in df.columns:
            df = df.drop(columns=[ID_COL])

        # Group undocumented categorical codes into documented 'Others' categories
        if "EDUCATION" in df.columns:
            df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
        if "MARRIAGE" in df.columns:
            df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

        if not self.add_engineered_features:
            return df

        pay_status = df[PAY_STATUS_COLS]
        bills = df[BILL_AMT_COLS]
        pays = df[PAY_AMT_COLS]

        # 1. Payment delay patterns
        df["DELAY_COUNT"] = (pay_status >= 1).sum(axis=1)
        df["MAX_PAY_DELAY"] = pay_status.max(axis=1).clip(lower=0)
        df["RECENT_VS_OLD_DELAY"] = df["PAY_0"] - df["PAY_6"]

        # 2. Average bill and payment behavior
        df["AVG_BILL_AMT"] = bills.mean(axis=1)
        df["AVG_PAY_AMT"] = pays.mean(axis=1)

        # 3. Credit utilization (negative bill balances mean overpayment -> 0 utilization)
        safe_limit = df["LIMIT_BAL"].clip(lower=1.0)
        df["CREDIT_UTILIZATION"] = df["BILL_AMT1"].clip(lower=0.0) / safe_limit
        df["AVG_UTILIZATION"] = df["AVG_BILL_AMT"].clip(lower=0.0) / safe_limit

        # 4. Repayment history ratios and trends
        total_positive_bill = bills.clip(lower=0.0).sum(axis=1)
        total_pay = pays.clip(lower=0.0).sum(axis=1)
        df["PAY_TO_BILL_RATIO"] = np.clip(total_pay / (total_positive_bill + 1.0), 0.0, 5.0)
        df["BILL_TREND"] = df["BILL_AMT1"] - df["BILL_AMT6"]
        df["ZERO_PAY_MONTHS"] = (pays == 0).sum(axis=1)

        return df

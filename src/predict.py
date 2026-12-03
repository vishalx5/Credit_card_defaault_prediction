"""
Inference and plain-language explanation helpers for Credit Card Default Risk Prediction.

Loads the serialized Scikit-learn pipeline and metadata produced by ``src/train.py``,
returns structured prediction outputs, computes behavioral snapshot metrics, estimates
per-customer risk driver contributions, and scores batch DataFrames.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import BILL_AMT_COLS, MODELS_DIR, PAY_AMT_COLS, PAY_STATUS_COLS

REQUIRED_RAW_FEATURE_COLUMNS: list[str] = (
    ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
    + PAY_STATUS_COLS
    + BILL_AMT_COLS
    + PAY_AMT_COLS
)

# Typical non-delinquent reference profile (near dataset medians) for local sensitivity analysis
NEUTRAL_REFERENCE_PROFILE: dict[str, Any] = {
    "LIMIT_BAL": 140000,
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 2,
    "AGE": 34,
    "PAY_0": 0,
    "PAY_2": 0,
    "PAY_3": 0,
    "PAY_4": 0,
    "PAY_5": 0,
    "PAY_6": 0,
    "BILL_AMT1": 22000,
    "BILL_AMT2": 21000,
    "BILL_AMT3": 20000,
    "BILL_AMT4": 19000,
    "BILL_AMT5": 18000,
    "BILL_AMT6": 17000,
    "PAY_AMT1": 2100,
    "PAY_AMT2": 2000,
    "PAY_AMT3": 1800,
    "PAY_AMT4": 1500,
    "PAY_AMT5": 1500,
    "PAY_AMT6": 1500,
}


def load_artifacts(models_dir: Path = MODELS_DIR) -> tuple[Any, dict[str, Any]]:
    """Load the saved Scikit-learn pipeline and JSON metadata."""
    model_path = models_dir / "best_model_pipeline.joblib"
    meta_path = models_dir / "model_metadata.json"

    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run `python -m src.train` first."
        )

    pipeline = joblib.load(model_path)
    with open(meta_path, encoding="utf-8") as f:
        metadata = json.load(f)
    return pipeline, metadata


def classify_risk_tier(probability: float, metadata: dict[str, Any]) -> str:
    """Map predicted default probability into Low, Medium, or High risk."""
    tiers = metadata.get("risk_tiers", {"low_max": 0.35, "medium_max": 0.65})
    if probability < tiers["low_max"]:
        return "Low"
    if probability < tiers["medium_max"]:
        return "Medium"
    return "High"


def compute_customer_metrics(customer: dict[str, Any]) -> dict[str, float | int]:
    """Compute intuitive behavioral indicators for display alongside predictions."""
    limit_bal = max(float(customer.get("LIMIT_BAL", 1)), 1.0)
    bill_1 = max(float(customer.get("BILL_AMT1", 0)), 0.0)
    bills_pos = [max(float(customer.get(c, 0)), 0.0) for c in BILL_AMT_COLS]
    pays_pos = [max(float(customer.get(c, 0)), 0.0) for c in PAY_AMT_COLS]
    delays = [int(customer.get(c, 0)) for c in PAY_STATUS_COLS]

    avg_bill = sum(bills_pos) / 6.0
    total_bill = sum(bills_pos)
    total_pay = sum(pays_pos)
    pay_ratio = (total_pay / total_bill * 100.0) if total_bill > 0 else (100.0 if total_pay > 0 else 0.0)

    return {
        "credit_utilization_pct": round(bill_1 / limit_bal * 100.0, 1),
        "avg_utilization_pct": round(avg_bill / limit_bal * 100.0, 1),
        "pay_to_bill_ratio_pct": round(min(pay_ratio, 500.0), 1),
        "delay_count": sum(1 for d in delays if d >= 1),
        "max_delay": max(max(delays), 0),
        "zero_pay_months": sum(1 for p in pays_pos if p == 0),
        "avg_bill_amt": round(avg_bill, 0),
        "avg_pay_amt": round(sum(pays_pos) / 6.0, 0),
    }


def explain_customer_risk(customer: dict[str, Any]) -> list[str]:
    """Generate simple, human-readable explanations for key risk drivers."""
    reasons: list[str] = []
    metrics = compute_customer_metrics(customer)

    pay0 = int(customer.get("PAY_0", 0))
    delayed_months = int(metrics["delay_count"])
    max_delay = int(metrics["max_delay"])

    if pay0 >= 2:
        reasons.append(
            f"Recent payment delay of {pay0} months (`PAY_0 = {pay0}`) is the strongest warning signal for default."
        )
    elif pay0 == 1:
        reasons.append(
            "A 1-month recent payment delay (`PAY_0 = 1`) noticeably raises short-term default risk."
        )
    elif pay0 <= 0 and delayed_months == 0:
        reasons.append(
            "No payment delays across all 6 observed months (`PAY_0`–`PAY_6 <= 0`), which lowers risk."
        )

    if delayed_months >= 2:
        reasons.append(
            f"Repeated late payments occurred in {delayed_months} of the last 6 months (peak delay: {max_delay} month(s))."
        )

    util = float(metrics["credit_utilization_pct"])
    limit_bal = max(float(customer.get("LIMIT_BAL", 1)), 1.0)
    if util >= 80.0:
        reasons.append(
            f"High recent credit utilization ({util:.1f}% of the NT$ {limit_bal:,.0f} limit) indicates credit strain."
        )
    elif util <= 30.0:
        reasons.append(
            f"Healthy credit utilization ({util:.1f}% of credit limit) leaves ample borrowing headroom."
        )

    pay_ratio = float(metrics["pay_to_bill_ratio_pct"])
    if float(metrics["avg_bill_amt"]) > 0:
        if pay_ratio < 15.0:
            reasons.append(
                f"Total 6-month repayments covered only {pay_ratio:.1f}% of positive billed balances."
            )
        elif pay_ratio >= 50.0:
            reasons.append(
                f"Strong repayment ratio: 6-month payments covered {min(pay_ratio, 100.0):.1f}% of billed balances."
            )

    if limit_bal <= 50000:
        reasons.append(
            f"Lower credit limit (NT$ {limit_bal:,.0f}) is statistically associated with higher default rates in the UCI dataset."
        )

    if not reasons:
        reasons.append(
            "Customer profile shows moderate credit utilization and mixed repayment indicators."
        )

    return reasons


def compute_local_feature_contributions(
    customer_data: dict[str, Any],
    pipeline: Any | None = None,
) -> pd.DataFrame:
    """Estimate how each logical feature group shifts default probability vs. a typical baseline.

    Swaps one feature group at a time to ``NEUTRAL_REFERENCE_PROFILE`` and measures
    ``P(actual) - P(with group set to baseline)``. Positive values indicate factors
    pushing predicted risk higher; negative values indicate protective factors.
    """
    if pipeline is None:
        pipeline, _ = load_artifacts()

    feature_groups: dict[str, list[str]] = {
        "Most Recent Status (PAY_0)": ["PAY_0"],
        "Past Payment Status (PAY_2–6)": ["PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"],
        "Credit Limit (LIMIT_BAL)": ["LIMIT_BAL"],
        "Bill Statements (BILL_AMT1–6)": BILL_AMT_COLS,
        "Previous Payments (PAY_AMT1–6)": PAY_AMT_COLS,
        "Demographics (Age/Edu/Marital/Sex)": ["AGE", "EDUCATION", "MARRIAGE", "SEX"],
    }

    rows = [dict(customer_data)]
    group_names = list(feature_groups.keys())
    for g_name in group_names:
        perturbed = dict(customer_data)
        for col in feature_groups[g_name]:
            perturbed[col] = NEUTRAL_REFERENCE_PROFILE[col]
        rows.append(perturbed)

    batch_df = pd.DataFrame(rows)
    probs = pipeline.predict_proba(batch_df)[:, 1]
    actual_prob = float(probs[0])

    records = []
    for idx, g_name in enumerate(group_names, start=1):
        delta_pct = round((actual_prob - float(probs[idx])) * 100.0, 2)
        records.append(
            {
                "Factor": g_name,
                "Risk_Impact_Pct": delta_pct,
                "Direction": "Increases Risk" if delta_pct >= 0 else "Lowers Risk",
            }
        )

    return pd.DataFrame(records).sort_values(
        by="Risk_Impact_Pct", key=lambda s: s.abs(), ascending=False
    ).reset_index(drop=True)


def predict_single_customer(
    customer_data: dict[str, Any],
    pipeline: Any | None = None,
    metadata: dict[str, Any] | None = None,
    threshold_override: float | None = None,
) -> dict[str, Any]:
    """Predict default probability, binary class, risk tier, and explanation for one customer."""
    if pipeline is None or metadata is None:
        pipeline, metadata = load_artifacts()

    input_df = pd.DataFrame([customer_data])
    probability = float(pipeline.predict_proba(input_df)[:, 1][0])
    threshold = (
        float(threshold_override)
        if threshold_override is not None
        else float(metadata.get("optimal_threshold", 0.50))
    )
    predicted_class = int(probability >= threshold)
    risk_category = classify_risk_tier(probability, metadata)
    explanations = explain_customer_risk(customer_data)
    metrics = compute_customer_metrics(customer_data)

    return {
        "default_probability": round(probability, 4),
        "default_probability_pct": round(probability * 100, 2),
        "predicted_class": predicted_class,
        "predicted_label": "Default (1)" if predicted_class == 1 else "No Default (0)",
        "risk_category": risk_category,
        "threshold_used": round(threshold, 2),
        "explanations": explanations,
        "behavioral_metrics": metrics,
    }


def predict_batch_dataframe(
    df: pd.DataFrame,
    pipeline: Any | None = None,
    metadata: dict[str, Any] | None = None,
    threshold_override: float | None = None,
) -> pd.DataFrame:
    """Score a DataFrame of multiple customer rows and append risk columns."""
    if pipeline is None or metadata is None:
        pipeline, metadata = load_artifacts()

    missing_cols = [c for c in REQUIRED_RAW_FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Uploaded CSV is missing required columns: {', '.join(missing_cols)}"
        )

    threshold = (
        float(threshold_override)
        if threshold_override is not None
        else float(metadata.get("optimal_threshold", 0.50))
    )
    scored = df.copy()
    probs = pipeline.predict_proba(scored[REQUIRED_RAW_FEATURE_COLUMNS])[:, 1]

    scored["default_probability_pct"] = (probs * 100.0).round(2)
    scored["predicted_class"] = (probs >= threshold).astype(int)
    scored["predicted_label"] = scored["predicted_class"].map(
        {0: "No Default (0)", 1: "Default (1)"}
    )
    scored["risk_category"] = [classify_risk_tier(float(p), metadata) for p in probs]
    return scored

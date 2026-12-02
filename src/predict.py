"""
Inference and plain-language explanation helpers for Credit Card Default Risk Prediction.

Loads the serialized Scikit-learn pipeline and metadata produced by ``src/train.py``,
returns structured prediction outputs, and generates customer-specific explanations
suitable for the Streamlit UI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import MODELS_DIR, PAY_STATUS_COLS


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


def explain_customer_risk(customer: dict[str, Any]) -> list[str]:
    """Generate simple, human-readable explanations for key risk drivers."""
    reasons: list[str] = []

    pay0 = int(customer.get("PAY_0", 0))
    delays = [int(customer.get(col, 0)) for col in PAY_STATUS_COLS]
    delayed_months = sum(1 for d in delays if d >= 1)
    max_delay = max(delays)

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

    limit_bal = max(float(customer.get("LIMIT_BAL", 1)), 1.0)
    bill_1 = max(float(customer.get("BILL_AMT1", 0)), 0.0)
    util = bill_1 / limit_bal
    if util >= 0.80:
        reasons.append(
            f"High recent credit utilization ({util * 100:.1f}% of the NT$ {limit_bal:,.0f} limit) indicates credit strain."
        )
    elif util <= 0.30:
        reasons.append(
            f"Healthy credit utilization ({util * 100:.1f}% of credit limit) leaves ample borrowing headroom."
        )

    total_bills = sum(max(float(customer.get(f"BILL_AMT{i}", 0)), 0.0) for i in range(1, 7))
    total_pays = sum(max(float(customer.get(f"PAY_AMT{i}", 0)), 0.0) for i in range(1, 7))
    if total_bills > 0:
        pay_ratio = total_pays / total_bills
        if pay_ratio < 0.15:
            reasons.append(
                f"Total 6-month repayments covered only {pay_ratio * 100:.1f}% of positive billed balances."
            )
        elif pay_ratio >= 0.50:
            reasons.append(
                f"Strong repayment ratio: 6-month payments covered {min(pay_ratio, 1.0) * 100:.1f}% of billed balances."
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


def predict_single_customer(
    customer_data: dict[str, Any],
    pipeline: Any | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Predict default probability, binary class, risk tier, and explanation for one customer."""
    if pipeline is None or metadata is None:
        pipeline, metadata = load_artifacts()

    input_df = pd.DataFrame([customer_data])
    probability = float(pipeline.predict_proba(input_df)[:, 1][0])
    threshold = float(metadata.get("optimal_threshold", 0.50))
    predicted_class = int(probability >= threshold)
    risk_category = classify_risk_tier(probability, metadata)
    explanations = explain_customer_risk(customer_data)

    return {
        "default_probability": round(probability, 4),
        "default_probability_pct": round(probability * 100, 2),
        "predicted_class": predicted_class,
        "predicted_label": "Default (1)" if predicted_class == 1 else "No Default (0)",
        "risk_category": risk_category,
        "threshold_used": threshold,
        "explanations": explanations,
    }

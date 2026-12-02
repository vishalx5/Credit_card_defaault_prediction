"""
Interactive Streamlit Web Application for Credit Card Default Risk Prediction.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR
from src.predict import load_artifacts, predict_single_customer

st.set_page_config(
    page_title="Credit Card Default Risk Predictor",
    page_icon="💳",
    layout="wide",
)

PAY_STATUS_OPTIONS = {
    -2: "-2: No consumption",
    -1: "-1: Paid in full",
    0: "0: Revolving credit (minimum paid)",
    1: "1: Payment delay for 1 month",
    2: "2: Payment delay for 2 months",
    3: "3: Payment delay for 3 months",
    4: "4: Payment delay for 4 months",
    5: "5: Payment delay for 5 months",
    6: "6: Payment delay for 6 months",
    7: "7: Payment delay for 7 months",
    8: "8: Payment delay for 8 months",
}

EDUCATION_OPTIONS = {
    1: "1: Graduate School",
    2: "2: University",
    3: "3: High School",
    4: "4: Others",
}

MARRIAGE_OPTIONS = {
    1: "1: Married",
    2: "2: Single",
    3: "3: Others",
}

SEX_OPTIONS = {
    1: "1: Male",
    2: "2: Female",
}


@st.cache_resource
def get_model_bundle():
    return load_artifacts(MODELS_DIR)


def _apply_preset(preset_name: str) -> None:
    """Populate session state widget values for preset customer profiles."""
    presets = {
        "low": (250000, 36, -1, 12000, 12000),
        "high": (30000, 26, 2, 28000, 500),
        "balanced": (120000, 32, 0, 45000, 3000),
    }
    def_limit, def_age, def_pay, def_bill, def_pamt = presets[preset_name]
    st.session_state["ui_limit_bal"] = def_limit
    st.session_state["ui_age"] = def_age
    for key in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
        st.session_state[f"ui_{key}"] = def_pay
    for i in range(1, 7):
        st.session_state[f"ui_bill_{i}"] = def_bill
        st.session_state[f"ui_pamt_{i}"] = def_pamt


def main() -> None:
    st.title("💳 Credit Card Default Risk Prediction System")
    st.caption(
        "Built on the official UCI Machine Learning Repository dataset (Default of Credit Card Clients, N = 30,000)"
    )

    st.warning(
        "**Experimental Academic Disclaimer:** Predictions from this system are experimental "
        "and intended solely for educational/research demonstration (B.Tech CSE - AI & ML). "
        "They must **not** be used for actual lending, underwriting, or credit approval decisions "
        "without regulatory validation, calibration, and fairness auditing."
    )

    try:
        pipeline, metadata = get_model_bundle()
    except FileNotFoundError:
        st.error(
            "Trained model artifacts were not found in `models/`. Please run `python -m src.train` first."
        )
        return

    tab_predict, tab_performance, tab_eda = st.tabs(
        ["🔮 Risk Prediction", "📊 Model Evaluation & Tuning", "📈 EDA Insights"]
    )

    with tab_predict:
        st.subheader("Enter Customer Financial & Repayment Profile")

        # Quick preset buttons so users/professors can test realistic profiles immediately
        if "ui_limit_bal" not in st.session_state:
            _apply_preset("balanced")

        preset_col1, preset_col2, preset_col3 = st.columns(3)
        if preset_col1.button("Load Low-Risk Example"):
            _apply_preset("low")
        if preset_col2.button("Load High-Risk Example"):
            _apply_preset("high")
        if preset_col3.button("Reset Default Inputs"):
            _apply_preset("balanced")

        with st.form("prediction_form"):
            c1, c2, c3, c4 = st.columns(4)
            limit_bal = c1.number_input(
                "Credit Limit (NT$)",
                min_value=10000,
                max_value=1000000,
                step=10000,
                key="ui_limit_bal",
            )
            age = c2.slider("Age (Years)", min_value=21, max_value=79, key="ui_age")
            sex = c3.selectbox(
                "Gender", options=list(SEX_OPTIONS.keys()), format_func=lambda k: SEX_OPTIONS[k], index=1
            )
            education = c4.selectbox(
                "Education Level",
                options=list(EDUCATION_OPTIONS.keys()),
                format_func=lambda k: EDUCATION_OPTIONS[k],
                index=1,
            )

            c5, _ = st.columns([1, 3])
            marriage = c5.selectbox(
                "Marital Status",
                options=list(MARRIAGE_OPTIONS.keys()),
                format_func=lambda k: MARRIAGE_OPTIONS[k],
                index=1,
            )

            st.markdown("#### 6-Month Repayment Status (`PAY_0` = Most Recent Month, `PAY_6` = 6 Months Ago)")
            p_cols = st.columns(6)
            pay_keys = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
            pay_labels = ["Sep (PAY_0)", "Aug (PAY_2)", "Jul (PAY_3)", "Jun (PAY_4)", "May (PAY_5)", "Apr (PAY_6)"]
            pay_values = {}
            for col_ui, key, lbl in zip(p_cols, pay_keys, pay_labels):
                pay_values[key] = col_ui.selectbox(
                    lbl,
                    options=list(PAY_STATUS_OPTIONS.keys()),
                    format_func=lambda k: PAY_STATUS_OPTIONS[k],
                    key=f"ui_{key}",
                )

            st.markdown("#### 6-Month Statement Bill Amounts (NT$)")
            b_cols = st.columns(6)
            bill_values = {}
            for i, col_ui in enumerate(b_cols, start=1):
                bill_values[f"BILL_AMT{i}"] = col_ui.number_input(
                    f"BILL_AMT{i}",
                    min_value=-500000,
                    max_value=2000000,
                    step=1000,
                    key=f"ui_bill_{i}",
                )

            st.markdown("#### 6-Month Previous Payment Amounts (NT$)")
            pa_cols = st.columns(6)
            pay_amt_values = {}
            for i, col_ui in enumerate(pa_cols, start=1):
                pay_amt_values[f"PAY_AMT{i}"] = col_ui.number_input(
                    f"PAY_AMT{i}",
                    min_value=0,
                    max_value=2000000,
                    step=500,
                    key=f"ui_pamt_{i}",
                )

            submitted = st.form_submit_button("Predict Default Risk", type="primary", width="stretch")

        if submitted:
            customer_payload = {
                "LIMIT_BAL": limit_bal,
                "SEX": sex,
                "EDUCATION": education,
                "MARRIAGE": marriage,
                "AGE": age,
                **pay_values,
                **bill_values,
                **pay_amt_values,
            }
            result = predict_single_customer(customer_payload, pipeline=pipeline, metadata=metadata)

            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted Default Probability", f"{result['default_probability_pct']:.2f}%")
            m2.metric("Predicted Class", result["predicted_label"])
            m3.metric("Risk Category", result["risk_category"])
            m4.metric("Decision Threshold", f"{result['threshold_used']:.2f}")

            st.progress(min(max(result["default_probability"], 0.0), 1.0))

            if result["risk_category"] == "High":
                st.error(
                    f"**High Risk ({result['default_probability_pct']:.2f}%):** Elevated probability of next-month default."
                )
            elif result["risk_category"] == "Medium":
                st.warning(
                    f"**Medium Risk ({result['default_probability_pct']:.2f}%):** Moderate default probability; monitor repayment closely."
                )
            else:
                st.success(
                    f"**Low Risk ({result['default_probability_pct']:.2f}%):** Low estimated probability of default."
                )

            st.markdown("#### Why the Model Assesses This Risk")
            for reason in result["explanations"]:
                st.markdown(f"- {reason}")

    with tab_performance:
        st.subheader("Model Comparison & Improvement Results")
        st.markdown(
            f"**Selected Production Pipeline:** `{metadata['selected_model']}` | "
            f"**5-Fold CV ROC-AUC:** `{metadata['cv_roc_auc']}` | "
            f"**Optimized Threshold:** `{metadata['optimal_threshold']}`"
        )

        comp_path = REPORTS_DIR / "all_models_comparison.csv"
        if comp_path.exists():
            st.dataframe(pd.read_csv(comp_path), width="stretch")

        fig_col1, fig_col2 = st.columns(2)
        for img_name, container in [
            ("12_roc_and_pr_curves.png", fig_col1),
            ("14_before_after_improvement.png", fig_col2),
            ("15_threshold_optimization.png", fig_col1),
            ("16_feature_importance.png", fig_col2),
        ]:
            img_path = FIGURES_DIR / img_name
            if img_path.exists():
                container.image(str(img_path), width="stretch")

    with tab_eda:
        st.subheader("Exploratory Data Analysis Highlights (N = 30,000)")
        eda_charts = [
            ("01_target_distribution.png", "Target imbalance: 77.88% Non-Default vs. 22.12% Default."),
            ("06_payment_status_analysis.png", "Payment delays (PAY_0 >= 1) sharply raise default risk."),
            ("05_credit_limit_distribution.png", "Lower credit limits correlate with higher default rates."),
            ("10_group_default_rates.png", "Default rates across age groups and credit limit quartiles."),
        ]
        c_left, c_right = st.columns(2)
        for idx, (fname, caption) in enumerate(eda_charts):
            fpath = FIGURES_DIR / fname
            if fpath.exists():
                target_col = c_left if idx % 2 == 0 else c_right
                target_col.image(str(fpath), caption=caption, width="stretch")


if __name__ == "__main__":
    main()

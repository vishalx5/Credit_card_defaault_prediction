"""
Interactive Streamlit Web Application for Credit Card Default Risk Prediction.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import altair as alt
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR
from src.predict import (
    compute_local_feature_contributions,
    load_artifacts,
    predict_batch_dataframe,
    predict_single_customer,
)

st.set_page_config(
    page_title="Credit Card Default Risk Predictor",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.hero-banner {
    background: linear-gradient(120deg, #0F172A 0%, #134E4A 60%, #0F766E 100%);
    padding: 1.4rem 1.8rem;
    border-radius: 14px;
    color: #FFFFFF;
    margin-bottom: 1rem;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.12);
}
.hero-banner h1 {
    margin: 0;
    font-size: 1.9rem;
    font-weight: 700;
    color: #FFFFFF;
}
.hero-banner p {
    margin: 0.35rem 0 0 0;
    color: #CCFBF1;
    font-size: 0.96rem;
}
.risk-badge {
    padding: 0.9rem 1.2rem;
    border-radius: 10px;
    font-weight: 600;
    margin: 0.5rem 0 1rem 0;
}
.risk-low { background-color: #ECFDF5; border-left: 6px solid #10B981; color: #065F46; }
.risk-medium { background-color: #FFFBEB; border-left: 6px solid #F59E0B; color: #92400E; }
.risk-high { background-color: #FEF2F2; border-left: 6px solid #EF4444; color: #991B1B; }
</style>
"""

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
    # (limit_bal, age, pay_list [PAY_0..PAY_6], bill_list [1..6], pay_amt_list [1..6])
    presets = {
        "low": (
            250000,
            36,
            [-1, -1, -1, -1, -1, -1],
            [12000, 11500, 10800, 12500, 9800, 11000],
            [12000, 11500, 10800, 12500, 9800, 11000],
        ),
        "medium": (
            90000,
            31,
            [1, 0, 0, 0, 0, 0],
            [62000, 58000, 54000, 51000, 49000, 46000],
            [2500, 2500, 2200, 2000, 2000, 2000],
        ),
        "high": (
            30000,
            26,
            [2, 2, 2, 1, 0, 0],
            [28500, 28000, 27200, 26000, 24500, 23000],
            [0, 500, 0, 600, 700, 800],
        ),
        "balanced": (
            120000,
            32,
            [0, 0, 0, 0, 0, 0],
            [45000, 44000, 43000, 41000, 40000, 38000],
            [3000, 3000, 2800, 2500, 2500, 2500],
        ),
    }
    def_limit, def_age, pay_list, bill_list, pamt_list = presets[preset_name]
    st.session_state["ui_limit_bal"] = def_limit
    st.session_state["ui_age"] = def_age
    for key, val in zip(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"], pay_list):
        st.session_state[f"ui_{key}"] = val
    for i in range(1, 7):
        st.session_state[f"ui_bill_{i}"] = bill_list[i - 1]
        st.session_state[f"ui_pamt_{i}"] = pamt_list[i - 1]


def _render_risk_gauge(probability_pct: float, low_max: float, med_max: float, threshold: float):
    """Draw a clean horizontal segmented risk gauge with the predicted score and threshold."""
    fig, ax = plt.subplots(figsize=(8.2, 1.35))
    low_w = low_max * 100
    med_w = (med_max - low_max) * 100
    high_w = 100 - med_max * 100

    ax.barh(0, low_w, left=0, height=0.45, color="#10B981", alpha=0.85)
    ax.barh(0, med_w, left=low_w, height=0.45, color="#F59E0B", alpha=0.85)
    ax.barh(0, high_w, left=low_w + med_w, height=0.45, color="#EF4444", alpha=0.85)

    ax.text(low_w / 2, 0, "LOW", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
    ax.text(low_w + med_w / 2, 0, "MEDIUM", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
    ax.text(low_w + med_w + high_w / 2, 0, "HIGH", ha="center", va="center", color="white", fontweight="bold", fontsize=9)

    # Decision threshold marker
    thr_pct = threshold * 100
    ax.plot([thr_pct, thr_pct], [-0.32, 0.32], color="#0F172A", linestyle="--", linewidth=1.6)
    ax.text(thr_pct, -0.44, f"Threshold {thr_pct:.0f}%", ha="center", va="top", fontsize=8, color="#334155")

    # Predicted score marker
    marker = patches.RegularPolygon((probability_pct, 0.34), numVertices=3, radius=2.1, orientation=3.14159, color="#0F172A")
    ax.add_patch(marker)
    ax.text(probability_pct, 0.50, f"{probability_pct:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#0F172A")

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.65, 0.78)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    return fig


def _build_sample_portfolio_csv() -> bytes:
    """Create a realistic 6-customer sample CSV for instant Batch Scoring demos."""
    sample_rows = [
        {"LIMIT_BAL": 280000, "SEX": 2, "EDUCATION": 1, "MARRIAGE": 1, "AGE": 38, "PAY_0": -1, "PAY_2": -1, "PAY_3": -1, "PAY_4": -1, "PAY_5": -1, "PAY_6": -1, "BILL_AMT1": 15000, "BILL_AMT2": 14000, "BILL_AMT3": 13000, "BILL_AMT4": 12000, "BILL_AMT5": 11000, "BILL_AMT6": 10000, "PAY_AMT1": 15000, "PAY_AMT2": 14000, "PAY_AMT3": 13000, "PAY_AMT4": 12000, "PAY_AMT5": 11000, "PAY_AMT6": 10000},
        {"LIMIT_BAL": 30000, "SEX": 1, "EDUCATION": 3, "MARRIAGE": 2, "AGE": 25, "PAY_0": 2, "PAY_2": 2, "PAY_3": 2, "PAY_4": 1, "PAY_5": 0, "PAY_6": 0, "BILL_AMT1": 29000, "BILL_AMT2": 28500, "BILL_AMT3": 27000, "BILL_AMT4": 25000, "BILL_AMT5": 24000, "BILL_AMT6": 22000, "PAY_AMT1": 0, "PAY_AMT2": 500, "PAY_AMT3": 0, "PAY_AMT4": 500, "PAY_AMT5": 500, "PAY_AMT6": 800},
        {"LIMIT_BAL": 90000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 30, "PAY_0": 1, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0, "BILL_AMT1": 62000, "BILL_AMT2": 58000, "BILL_AMT3": 54000, "BILL_AMT4": 50000, "BILL_AMT5": 48000, "BILL_AMT6": 45000, "PAY_AMT1": 2000, "PAY_AMT2": 2200, "PAY_AMT3": 2000, "PAY_AMT4": 1800, "PAY_AMT5": 1800, "PAY_AMT6": 1500},
        {"LIMIT_BAL": 180000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 42, "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0, "BILL_AMT1": 32000, "BILL_AMT2": 30000, "BILL_AMT3": 28000, "BILL_AMT4": 26000, "BILL_AMT5": 25000, "BILL_AMT6": 24000, "PAY_AMT1": 5000, "PAY_AMT2": 5000, "PAY_AMT3": 4500, "PAY_AMT4": 4000, "PAY_AMT5": 4000, "PAY_AMT6": 4000},
        {"LIMIT_BAL": 50000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 28, "PAY_0": 3, "PAY_2": 2, "PAY_3": 2, "PAY_4": 2, "PAY_5": 0, "PAY_6": 0, "BILL_AMT1": 48000, "BILL_AMT2": 47000, "BILL_AMT3": 46000, "BILL_AMT4": 45000, "BILL_AMT5": 43000, "BILL_AMT6": 40000, "PAY_AMT1": 0, "PAY_AMT2": 0, "PAY_AMT3": 1000, "PAY_AMT4": 1000, "PAY_AMT5": 1500, "PAY_AMT6": 1500},
        {"LIMIT_BAL": 400000, "SEX": 2, "EDUCATION": 1, "MARRIAGE": 1, "AGE": 45, "PAY_0": -2, "PAY_2": -2, "PAY_3": -1, "PAY_4": -1, "PAY_5": -1, "PAY_6": -2, "BILL_AMT1": 8000, "BILL_AMT2": 5000, "BILL_AMT3": 12000, "BILL_AMT4": 9000, "BILL_AMT5": 6000, "BILL_AMT6": 0, "PAY_AMT1": 8000, "PAY_AMT2": 5000, "PAY_AMT3": 12000, "PAY_AMT4": 9000, "PAY_AMT5": 6000, "PAY_AMT6": 0},
    ]
    return pd.DataFrame(sample_rows).to_csv(index=False).encode("utf-8")


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero-banner">
            <h1>💳 Credit Card Default Risk Prediction</h1>
            <p>End-to-End Machine Learning Risk Scoring &amp; Explainability System &bull; UCI Dataset (N = 30,000)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        pipeline, metadata = get_model_bundle()
    except FileNotFoundError:
        st.error(
            "Trained model artifacts were not found in `models/`. Please run `python -m src.train` first."
        )
        return

    default_thr = float(metadata.get("optimal_threshold", 0.54))
    tm = metadata["test_metrics"]

    # Sidebar: Model card + Interactive threshold override + Disclaimer
    with st.sidebar:
        st.header("⚙️ Model & Policy Controls")
        st.info(
            f"**Active Model:** {metadata['selected_model']}\n\n"
            f"- **5-Fold CV ROC-AUC:** `{metadata['cv_roc_auc']}`\n"
            f"- **Test ROC-AUC:** `{tm['ROC_AUC']}`\n"
            f"- **Test PR-AUC:** `{tm['PR_AUC']}`\n"
            f"- **Test Default Recall:** `{tm['Recall']}`"
        )
        active_threshold = st.slider(
            "Decision Threshold Override",
            min_value=0.20,
            max_value=0.74,
            value=default_thr,
            step=0.02,
            help="Lower threshold catches more defaulters (higher Recall) with more false alarms.",
        )
        st.caption(f"Tuned default threshold: `{default_thr:.2f}`")
        st.divider()
        st.warning(
            "**Experimental Use Only:** Academic B.Tech AI & ML demonstration. "
            "Not suitable for real credit underwriting without regulatory validation and bias auditing."
        )

    tab_predict, tab_batch, tab_policy, tab_performance, tab_eda = st.tabs(
        [
            "🔮 Risk Prediction",
            "📂 Batch Portfolio Scoring",
            "⚖️ Policy Simulator",
            "📊 Model Benchmarks",
            "📈 EDA Insights",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Single Customer Prediction + Gauge + Trend + Local Drivers
    # ------------------------------------------------------------------
    with tab_predict:
        st.subheader("Customer Financial & Repayment Profile")

        if "ui_limit_bal" not in st.session_state:
            _apply_preset("balanced")

        p1, p2, p3, p4 = st.columns(4)
        if p1.button("🟢 Load Low-Risk Example", width="stretch"):
            _apply_preset("low")
        if p2.button("🟡 Load Medium-Risk Example", width="stretch"):
            _apply_preset("medium")
        if p3.button("🔴 Load High-Risk Example", width="stretch"):
            _apply_preset("high")
        if p4.button("↺ Reset Default Inputs", width="stretch"):
            _apply_preset("balanced")

        with st.form("prediction_form"):
            c1, c2, c3, c4, c5 = st.columns(5)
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
            marriage = c5.selectbox(
                "Marital Status",
                options=list(MARRIAGE_OPTIONS.keys()),
                format_func=lambda k: MARRIAGE_OPTIONS[k],
                index=1,
            )

            st.markdown("#### 6-Month Repayment Status (`PAY_0` = Sep, `PAY_6` = Apr)")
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
            result = predict_single_customer(
                customer_payload,
                pipeline=pipeline,
                metadata=metadata,
                threshold_override=active_threshold,
            )
            bm = result["behavioral_metrics"]
            tiers = metadata["risk_tiers"]

            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted Default Probability", f"{result['default_probability_pct']:.2f}%")
            m2.metric("Predicted Class", result["predicted_label"])
            m3.metric("Risk Category", result["risk_category"])
            m4.metric("Decision Threshold", f"{result['threshold_used']:.2f}")

            gauge_fig = _render_risk_gauge(
                result["default_probability_pct"],
                tiers["low_max"],
                tiers["medium_max"],
                active_threshold,
            )
            st.pyplot(gauge_fig, width="stretch")
            plt.close(gauge_fig)

            tier_cls = result["risk_category"].lower()
            tier_msg = {
                "low": f"LOW RISK ({result['default_probability_pct']:.2f}%): Strong repayment profile with low estimated next-month default probability.",
                "medium": f"MEDIUM RISK ({result['default_probability_pct']:.2f}%): Moderate warning signals; monitor credit utilization and upcoming payments.",
                "high": f"HIGH RISK ({result['default_probability_pct']:.2f}%): Elevated default probability driven by recent delinquency or high credit strain.",
            }[tier_cls]
            st.markdown(f'<div class="risk-badge risk-{tier_cls}">{tier_msg}</div>', unsafe_allow_html=True)

            # Behavioral snapshot metrics
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Latest Credit Utilization", f"{bm['credit_utilization_pct']:.1f}%")
            b2.metric("6-Month Pay-to-Bill Ratio", f"{bm['pay_to_bill_ratio_pct']:.1f}%")
            b3.metric("Delayed Months (Last 6m)", f"{bm['delay_count']} / 6")
            b4.metric("Zero-Payment Months", f"{bm['zero_pay_months']} / 6")

            # Visuals: 6-Month Bill vs Payment Trend + Per-Customer Risk Drivers
            chart_left, chart_right = st.columns(2)

            with chart_left:
                st.markdown("##### 6-Month Bill vs. Payment Trend (Apr → Sep)")
                months_chrono = ["Apr", "May", "Jun", "Jul", "Aug", "Sep"]
                trend_df = pd.DataFrame(
                    {
                        "Month": months_chrono * 2,
                        "Order": list(range(6)) * 2,
                        "Type": ["Bill Statement"] * 6 + ["Previous Payment"] * 6,
                        "Amount (NT$)": [
                            bill_values[f"BILL_AMT{i}"] for i in range(6, 0, -1)
                        ]
                        + [pay_amt_values[f"PAY_AMT{i}"] for i in range(6, 0, -1)],
                    }
                )
                trend_chart = (
                    alt.Chart(trend_df)
                    .mark_line(point=True, strokeWidth=2.5)
                    .encode(
                        x=alt.X("Month:N", sort=months_chrono, title="Billing Month"),
                        y=alt.Y("Amount (NT$):Q", title="Amount (NT$)"),
                        color=alt.Color(
                            "Type:N",
                            scale=alt.Scale(
                                domain=["Bill Statement", "Previous Payment"],
                                range=["#EF4444", "#0F766E"],
                            ),
                        ),
                        tooltip=["Month", "Type", "Amount (NT$)"],
                    )
                    .properties(height=280)
                )
                st.altair_chart(trend_chart, width="stretch")

            with chart_right:
                st.markdown("##### What Pushed This Customer's Risk Up or Down?")
                contrib_df = compute_local_feature_contributions(customer_payload, pipeline=pipeline)
                contrib_chart = (
                    alt.Chart(contrib_df)
                    .mark_bar()
                    .encode(
                        x=alt.X("Risk_Impact_Pct:Q", title="Probability Shift vs. Typical Profile (% pts)"),
                        y=alt.Y("Factor:N", sort="-x", title=""),
                        color=alt.Color(
                            "Direction:N",
                            scale=alt.Scale(
                                domain=["Increases Risk", "Lowers Risk"],
                                range=["#EF4444", "#10B981"],
                            ),
                        ),
                        tooltip=["Factor", "Risk_Impact_Pct", "Direction"],
                    )
                    .properties(height=280)
                )
                st.altair_chart(contrib_chart, width="stretch")

            st.markdown("#### Plain-Language Risk Summary")
            for reason in result["explanations"]:
                st.markdown(f"- {reason}")

    # ------------------------------------------------------------------
    # TAB 2: Batch Portfolio CSV Scoring
    # ------------------------------------------------------------------
    with tab_batch:
        st.subheader("Batch Customer Portfolio Scoring (CSV)")
        st.write(
            "Upload a CSV containing the 23 raw UCI predictor columns (`LIMIT_BAL`, `SEX`, `EDUCATION`, "
            "`MARRIAGE`, `AGE`, `PAY_0`–`PAY_6`, `BILL_AMT1`–`BILL_AMT6`, `PAY_AMT1`–`PAY_AMT6`) to score "
            "multiple customers at once."
        )
        st.download_button(
            "⬇️ Download Sample 6-Customer CSV",
            data=_build_sample_portfolio_csv(),
            file_name="sample_credit_card_customers.csv",
            mime="text/csv",
        )

        uploaded_csv = st.file_uploader("Upload Customer CSV", type=["csv"])
        if uploaded_csv is not None:
            try:
                raw_batch = pd.read_csv(uploaded_csv)
                scored_df = predict_batch_dataframe(
                    raw_batch,
                    pipeline=pipeline,
                    metadata=metadata,
                    threshold_override=active_threshold,
                )
                total_rows = len(scored_df)
                flagged = int((scored_df["predicted_class"] == 1).sum())
                high_risk = int((scored_df["risk_category"] == "High").sum())
                avg_prob = float(scored_df["default_probability_pct"].mean())

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total Accounts Scored", f"{total_rows:,}")
                k2.metric("Predicted Defaults", f"{flagged:,} ({flagged/max(total_rows,1)*100:.1f}%)")
                k3.metric("High-Risk Accounts", f"{high_risk:,}")
                k4.metric("Avg Default Probability", f"{avg_prob:.2f}%")

                tier_counts = (
                    scored_df["risk_category"]
                    .value_counts()
                    .reindex(["Low", "Medium", "High"], fill_value=0)
                    .reset_index()
                )
                tier_counts.columns = ["Risk Category", "Count"]
                tier_chart = (
                    alt.Chart(tier_counts)
                    .mark_bar()
                    .encode(
                        x=alt.X("Risk Category:N", sort=["Low", "Medium", "High"]),
                        y="Count:Q",
                        color=alt.Color(
                            "Risk Category:N",
                            scale=alt.Scale(
                                domain=["Low", "Medium", "High"],
                                range=["#10B981", "#F59E0B", "#EF4444"],
                            ),
                            legend=None,
                        ),
                    )
                    .properties(height=220, title="Portfolio Risk Tier Breakdown")
                )
                st.altair_chart(tier_chart, width="stretch")

                st.dataframe(scored_df, width="stretch")
                st.download_button(
                    "⬇️ Download Scored Portfolio CSV",
                    data=scored_df.to_csv(index=False).encode("utf-8"),
                    file_name="scored_credit_portfolio.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Could not score uploaded file: {exc}")

    # ------------------------------------------------------------------
    # TAB 3: Interactive Policy & Threshold Simulator
    # ------------------------------------------------------------------
    with tab_policy:
        st.subheader("Banking Decision Threshold & Cost Trade-Off Simulator")
        st.write(
            "Adjust **Decision Threshold Override** in the left sidebar to explore how shifting the cutoff "
            "trades off **Recall** (catching actual defaulters) against **Precision** (avoiding false alarms), "
            "measured on 5-fold out-of-fold training predictions."
        )
        sweep_path = REPORTS_DIR / "threshold_sweep_train_oof.csv"
        if sweep_path.exists():
            sweep_df = pd.read_csv(sweep_path)
            nearest_idx = (sweep_df["Threshold"] - active_threshold).abs().idxmin()
            sel = sweep_df.loc[nearest_idx]

            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Simulated Threshold", f"{sel['Threshold']:.2f}")
            p2.metric("CV Default Recall", f"{sel['Recall']*100:.1f}%")
            p3.metric("CV Default Precision", f"{sel['Precision']*100:.1f}%")
            p4.metric("CV F1-Score", f"{sel['F1_Score']:.3f}")

            melted = sweep_df.melt(
                id_vars="Threshold",
                value_vars=["Precision", "Recall", "F1_Score", "Accuracy"],
                var_name="Metric",
                value_name="Score",
            )
            line_chart = (
                alt.Chart(melted)
                .mark_line(strokeWidth=2.4)
                .encode(
                    x=alt.X("Threshold:Q", title="Classification Probability Threshold"),
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                    color="Metric:N",
                    tooltip=["Threshold", "Metric", "Score"],
                )
                .properties(height=340)
            )
            rule = (
                alt.Chart(pd.DataFrame({"Threshold": [float(sel["Threshold"])]}))
                .mark_rule(color="#0F172A", strokeDash=[5, 5], strokeWidth=2)
                .encode(x="Threshold:Q")
            )
            st.altair_chart(line_chart + rule, width="stretch")

    # ------------------------------------------------------------------
    # TAB 4: Model Benchmarks & Feature Importance
    # ------------------------------------------------------------------
    with tab_performance:
        st.subheader("Model Comparison & Improvement Results")
        st.markdown(
            f"**Selected Pipeline:** `{metadata['selected_model']}` | "
            f"**5-Fold CV ROC-AUC:** `{metadata['cv_roc_auc']}` | "
            f"**Tuned Threshold:** `{metadata['optimal_threshold']}`"
        )

        comp_path = REPORTS_DIR / "all_models_comparison.csv"
        if comp_path.exists():
            st.dataframe(pd.read_csv(comp_path), width="stretch")

        fig_col1, fig_col2 = st.columns(2)
        for img_name, container in [
            ("12_roc_and_pr_curves.png", fig_col1),
            ("14_before_after_improvement.png", fig_col2),
            ("13_confusion_matrices.png", fig_col1),
            ("16_feature_importance.png", fig_col2),
        ]:
            img_path = FIGURES_DIR / img_name
            if img_path.exists():
                container.image(str(img_path), width="stretch")

    # ------------------------------------------------------------------
    # TAB 5: EDA Insights
    # ------------------------------------------------------------------
    with tab_eda:
        st.subheader("Exploratory Data Analysis Highlights (N = 30,000)")
        eda_charts = [
            ("01_target_distribution.png", "Target imbalance: 77.88% Non-Default vs. 22.12% Default."),
            ("06_payment_status_analysis.png", "Payment delays (PAY_0 >= 1) sharply raise default risk."),
            ("05_credit_limit_distribution.png", "Lower credit limits correlate with higher default rates."),
            ("10_group_default_rates.png", "Default rates across age groups and credit limit quartiles."),
            ("04_education_marriage_default.png", "Default rate across cleaned education & marital groups."),
            ("09_correlation_heatmap.png", "Pearson correlation matrix across predictors and target."),
        ]
        c_left, c_right = st.columns(2)
        for idx, (fname, caption) in enumerate(eda_charts):
            fpath = FIGURES_DIR / fname
            if fpath.exists():
                target_col = c_left if idx % 2 == 0 else c_right
                target_col.image(str(fpath), caption=caption, width="stretch")


if __name__ == "__main__":
    main()

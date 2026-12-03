"""
Generate a polished academic PowerPoint presentation (.pptx) from verified project results.

Includes a custom title slide with team member names, plain-language explanation of
what the project is, end-to-end architecture ("how it works"), EDA visuals, model
benchmarks, Streamlit UI capabilities, advantages, limitations, and future scope.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from src.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR


NAVY = RGBColor(15, 23, 42)
TEAL = RGBColor(15, 118, 110)
LIGHT_TEAL = RGBColor(204, 251, 241)
SLATE_BG = RGBColor(248, 250, 252)
DARK_TEXT = RGBColor(30, 41, 59)
MUTED = RGBColor(100, 116, 139)
WHITE = RGBColor(255, 255, 255)


def _style_slide_header(slide, title: str, subtitle: str | None = None) -> None:
    """Add a consistent top accent bar and clean slide title."""
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()

    t_box = slide.shapes.add_textbox(Inches(0.7), Inches(0.32), Inches(11.9), Inches(0.65))
    tf = t_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = NAVY

    if subtitle:
        s_box = slide.shapes.add_textbox(Inches(0.7), Inches(0.92), Inches(11.9), Inches(0.4))
        sp = s_box.text_frame.paragraphs[0]
        sp.text = subtitle
        sp.font.size = Pt(13)
        sp.font.color.rgb = MUTED


def _add_title_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = NAVY

    # Decorative teal accent bar on left
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.95), Inches(1.25), Inches(11.4), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Credit Card Default Risk Prediction"
    p.font.size = Pt(42)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "End-to-End Machine Learning Risk Scoring & Explainability System"
    p2.font.size = Pt(21)
    p2.font.color.rgb = LIGHT_TEAL
    p2.space_before = Pt(10)

    # Team card box
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.95), Inches(3.85), Inches(11.2), Inches(1.95))
    card.fill.solid()
    card.fill.fore_color.rgb = RGBColor(23, 37, 64)
    card.line.color.rgb = TEAL
    card.line.width = Pt(1.5)

    team_tb = slide.shapes.add_textbox(Inches(1.25), Inches(4.02), Inches(10.6), Inches(1.65))
    ttf = team_tb.text_frame
    ttf.word_wrap = True
    tp0 = ttf.paragraphs[0]
    tp0.text = "PROJECT TEAM MEMBERS"
    tp0.font.size = Pt(13)
    tp0.font.bold = True
    tp0.font.color.rgb = LIGHT_TEAL

    tp1 = ttf.add_paragraph()
    tp1.text = "Vishal Kumar Jha   •   Saksham Singh   •   Dandewansh Gupta"
    tp1.font.size = Pt(22)
    tp1.font.bold = True
    tp1.font.color.rgb = WHITE
    tp1.space_before = Pt(10)

    tp2 = ttf.add_paragraph()
    tp2.text = "B.Tech Computer Science (AI & ML) — Third-Year Project   |   Official UCI Dataset (ID: 350, N = 30,000)"
    tp2.font.size = Pt(13)
    tp2.font.color.rgb = RGBColor(185, 198, 214)
    tp2.space_before = Pt(12)


def _add_bullet_slide(prs: Presentation, title: str, bullets: list[str], subtitle: str | None = None) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _style_slide_header(slide, title, subtitle)

    top_y = Inches(1.45) if subtitle else Inches(1.25)
    b_box = slide.shapes.add_textbox(Inches(0.8), top_y, Inches(11.7), Inches(5.6))
    tf = b_box.text_frame
    tf.word_wrap = True
    for idx, text in enumerate(bullets):
        para = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        para.text = f"•  {text}"
        para.font.size = Pt(17)
        para.font.color.rgb = DARK_TEXT
        para.space_after = Pt(11)


def _add_architecture_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _style_slide_header(
        slide,
        "How It Works: End-to-End ML Pipeline",
        "Leakage-free Scikit-learn workflow from raw UCI records to real-time Streamlit predictions",
    )

    steps = [
        ("1. Data Ingestion", "Load 30,000 UCI client records (23 predictors + target)"),
        ("2. Cleaning & Split", "Drop ID, remove 35 duplicate rows, stratified 80/20 split"),
        ("3. Feature Engineering", "Add 10 row-wise behavioral ratios & delay metrics"),
        ("4. Preprocessing", "Train-only SimpleImputer, StandardScaler, OneHotEncoder"),
        ("5. Modeling & Tuning", "Compare LR, DT, RF, SVM + 5-fold CV & class weights"),
        ("6. Threshold & UI", "Tune cutoff (0.54) on OOF probs; serve in Streamlit app"),
    ]

    box_w = Inches(3.65)
    box_h = Inches(1.85)
    positions = [
        (Inches(0.8), Inches(1.75)),
        (Inches(4.85), Inches(1.75)),
        (Inches(8.9), Inches(1.75)),
        (Inches(0.8), Inches(4.25)),
        (Inches(4.85), Inches(4.25)),
        (Inches(8.9), Inches(4.25)),
    ]

    for (x, y), (head, desc) in zip(positions, steps):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, box_w, box_h)
        card.fill.solid()
        card.fill.fore_color.rgb = SLATE_BG
        card.line.color.rgb = TEAL
        card.line.width = Pt(1.4)

        tb = slide.shapes.add_textbox(x + Inches(0.2), y + Inches(0.2), box_w - Inches(0.4), box_h - Inches(0.35))
        tf = tb.text_frame
        tf.word_wrap = True
        p0 = tf.paragraphs[0]
        p0.text = head
        p0.font.size = Pt(16)
        p0.font.bold = True
        p0.font.color.rgb = TEAL

        p1 = tf.add_paragraph()
        p1.text = desc
        p1.font.size = Pt(14)
        p1.font.color.rgb = DARK_TEXT
        p1.space_before = Pt(8)


def _add_image_slide(prs: Presentation, title: str, img_path: Path, caption: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _style_slide_header(slide, title)

    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(1.0), Inches(1.2), height=Inches(5.15))

    c_box = slide.shapes.add_textbox(Inches(0.8), Inches(6.5), Inches(11.7), Inches(0.65))
    tf = c_box.text_frame
    tf.word_wrap = True
    cp = tf.paragraphs[0]
    cp.text = caption
    cp.font.size = Pt(13.5)
    cp.font.color.rgb = MUTED


def _add_advantages_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _style_slide_header(slide, "Key Advantages, Limitations & Future Scope")

    # Two-column layout: Advantages (left) vs Limitations & Future Scope (right)
    left_card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.75), Inches(1.35), Inches(5.75), Inches(5.5))
    left_card.fill.solid()
    left_card.fill.fore_color.rgb = RGBColor(236, 253, 245)
    left_card.line.color.rgb = TEAL

    ltb = slide.shapes.add_textbox(Inches(1.0), Inches(1.55), Inches(5.25), Inches(5.1))
    ltf = ltb.text_frame
    ltf.word_wrap = True
    lp = ltf.paragraphs[0]
    lp.text = "Project Advantages"
    lp.font.size = Pt(19)
    lp.font.bold = True
    lp.font.color.rgb = TEAL

    advs = [
        "Leakage-Free Design: All scaling, encoding, and SMOTE run strictly inside training folds.",
        "Imbalance-Aware: Boosted Default Recall from 36.27% (baseline RF) to 58.22% (tuned RF).",
        "Explainable Outputs: Shows risk tier, local feature drivers, and plain-language reasons.",
        "Dual Scoring Modes: Supports single-customer profiling and batch CSV portfolio scoring.",
        "Reproducible & Tested: Fixed random seed (42) and automated pytest verification.",
    ]
    for item in advs:
        p = ltf.add_paragraph()
        p.text = f"✓  {item}"
        p.font.size = Pt(14)
        p.font.color.rgb = DARK_TEXT
        p.space_before = Pt(10)

    right_card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.8), Inches(1.35), Inches(5.75), Inches(5.5))
    right_card.fill.solid()
    right_card.fill.fore_color.rgb = SLATE_BG
    right_card.line.color.rgb = MUTED

    rtb = slide.shapes.add_textbox(Inches(7.05), Inches(1.55), Inches(5.25), Inches(5.1))
    rtf = rtb.text_frame
    rtf.word_wrap = True
    rp = rtf.paragraphs[0]
    rp.text = "Limitations & Future Scope"
    rp.font.size = Pt(19)
    rp.font.bold = True
    rp.font.color.rgb = NAVY

    lims = [
        "Historical Scope: UCI data is from Taiwan (2005) and omits income & macroeconomic context.",
        "Experimental Disclaimer: Requires regulatory validation and fairness auditing before real lending use.",
        "Future — SHAP Explanations: Integrate TreeExplainer waterfall plots for deeper interpretability.",
        "Future — Gradient Boosting: Benchmark XGBoost, LightGBM, and probability calibration.",
        "Future — Cloud Deployment: Package Streamlit UI + FastAPI endpoint inside Docker.",
    ]
    for item in lims:
        p = rtf.add_paragraph()
        p.text = f"•  {item}"
        p.font.size = Pt(14)
        p.font.color.rgb = DARK_TEXT
        p.space_before = Pt(10)


def build_presentation(output_path: Path = REPORTS_DIR / "Credit_Card_Default_Risk_Presentation.pptx") -> Path:
    with open(REPORTS_DIR / "eda_summary.json", encoding="utf-8") as f:
        eda = json.load(f)
    with open(MODELS_DIR / "model_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    comp_df = pd.read_csv(REPORTS_DIR / "all_models_comparison.csv")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1. Front Page with Team Members
    _add_title_slide(prs)

    # 2. What Is Our Project?
    _add_bullet_slide(
        prs,
        "What Is Our Project? (Problem Statement)",
        [
            "Binary classification system predicting whether a credit card holder will default on next month's payment (1 = Default, 0 = No Default).",
            "Uses 6 months of historical billing statements, previous payment amounts, repayment statuses, credit limit, and demographics.",
            "Addresses a critical banking challenge: missing an actual defaulter (False Negative) causes direct financial loss.",
            "Accuracy alone is misleading on imbalanced credit data—our system prioritizes Recall, F1-Score, ROC-AUC, and PR-AUC.",
        ],
        "Helping financial institutions identify high-risk credit accounts early using Machine Learning",
    )

    # 3. Project Objectives
    _add_bullet_slide(
        prs,
        "Project Objectives",
        [
            "Download, validate, and inspect the official UCI Credit Card Default dataset (30,000 records, 23 predictors).",
            "Uncover risk patterns through detailed Exploratory Data Analysis (EDA) across 10 visualizations.",
            "Build leakage-free Scikit-learn preprocessing & feature engineering pipelines.",
            "Benchmark 4 core algorithms: Logistic Regression, Decision Tree, Random Forest, and SVM (RBF).",
            "Improve defaulter detection via class weights, training-only SMOTE, 5-fold CV tuning, and threshold optimization.",
            "Deliver an interactive Streamlit web app for live single-customer and batch CSV risk scoring.",
        ],
    )

    # 4. Dataset Overview & Cleaning
    td = eda["target_distribution"]
    _add_bullet_slide(
        prs,
        "Official UCI Dataset & Data Cleaning",
        [
            "Source: UCI Machine Learning Repository — Default of Credit Card Clients (Taiwan, Apr–Sep 2005).",
            "Raw Dimensions: 30,000 rows x 25 columns (ID, 23 predictors, and target); 0 missing values.",
            f"Target Imbalance: {td['no_default_count']:,} Non-Default (77.88%) vs. {td['default_count']:,} Default ({td['default_rate_pct']}%).",
            f"Deduplication: Dropped non-predictive ID and removed {meta['duplicates_removed']} identical feature+target rows before splitting.",
            "Category Cleanup: Mapped undocumented EDUCATION codes (0,5,6 -> 4) and MARRIAGE code (0 -> 3) into 'Others'.",
        ],
    )

    # 5. How It Works (Architecture)
    _add_architecture_slide(prs)

    # 6. Behavioral Feature Engineering
    _add_bullet_slide(
        prs,
        "Domain-Specific Behavioral Feature Engineering",
        [
            "DELAY_COUNT & MAX_PAY_DELAY: Frequency and peak severity of late payments over 6 months.",
            "RECENT_VS_OLD_DELAY (PAY_0 - PAY_6): Captures whether repayment discipline is worsening or improving.",
            "CREDIT_UTILIZATION & AVG_UTILIZATION: Balance-to-limit ratio; high utilization signals credit strain.",
            "PAY_TO_BILL_RATIO: Total payments divided by positive billed debt (low ratio = revolving debt growth).",
            "BILL_TREND & ZERO_PAY_MONTHS: 6-month balance growth and missed-payment frequency.",
            "Zero Leakage Guarantee: All 10 features are computed strictly row-by-row without dataset-wide statistics.",
        ],
        "Transforming raw monthly statements into meaningful financial stress indicators",
    )

    # 7. EDA Finding 1
    _add_image_slide(
        prs,
        "EDA Finding 1: Repayment Delays Drive Default Risk",
        FIGURES_DIR / "06_payment_status_analysis.png",
        "Default rate jumps from 12.81% (PAY_0 = 0) to 33.95% (1-month delay) and 69.14% (2-month delay).",
    )

    # 8. EDA Finding 2
    _add_image_slide(
        prs,
        "EDA Finding 2: Credit Limit & Customer Risk Segments",
        FIGURES_DIR / "10_group_default_rates.png",
        f"Lowest credit-limit quartile (Q1) defaults at {eda['limit_quartile_default_rate_pct']['Q1 (Lowest)']}% vs. {eda['limit_quartile_default_rate_pct']['Q4 (Highest)']}% in Q4.",
    )

    # 9. Model Comparison Table
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _style_slide_header(
        slide,
        "Model Performance Comparison (Held-Out Test Set, N = 5,993)",
        "Comparing baseline models against class-weighted, SMOTE, and tuned Random Forest pipelines",
    )

    key_models = comp_df.iloc[[0, 1, 2, 3, 7, -1]].reset_index(drop=True)
    cols = ["Model", "Threshold", "Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC", "PR_AUC"]
    table_shape = slide.shapes.add_table(
        len(key_models) + 1, len(cols), Inches(0.45), Inches(1.55), Inches(12.4), Inches(4.6)
    )
    table = table_shape.table
    for c_idx, col_name in enumerate(cols):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.text = col_name
        p = cell.text_frame.paragraphs[0]
        p.font.size = Pt(12)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER

    for r_idx, row in key_models.iterrows():
        is_winner = r_idx == len(key_models) - 1
        for c_idx, col_name in enumerate(cols):
            cell = table.cell(r_idx + 1, c_idx)
            if is_winner:
                cell.fill.solid()
                cell.fill.fore_color.rgb = LIGHT_TEAL
            cell.text = str(row[col_name])
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(11.5)
            p.font.bold = is_winner
            p.font.color.rgb = DARK_TEXT
            if c_idx > 0:
                p.alignment = PP_ALIGN.CENTER

    # 10. ROC & PR Curves
    _add_image_slide(
        prs,
        "Baseline ROC & Precision-Recall Curves",
        FIGURES_DIR / "12_roc_and_pr_curves.png",
        "Random Forest leads ranking performance (ROC-AUC = 0.776, PR-AUC = 0.559) across decision thresholds.",
    )

    # 11. Before vs After Improvement
    _add_image_slide(
        prs,
        "Model Improvement: Tuning & Threshold Optimization",
        FIGURES_DIR / "14_before_after_improvement.png",
        f"Selected Model: {meta['selected_model']} | Recall jumped from 0.3627 -> {meta['test_metrics']['Recall']} | F1 = {meta['test_metrics']['F1_Score']} | ROC-AUC = {meta['test_metrics']['ROC_AUC']}.",
    )

    # 12. Feature Importance
    _add_image_slide(
        prs,
        "Top Predictive Features (Tuned Random Forest)",
        FIGURES_DIR / "16_feature_importance.png",
        "Engineered features (DELAY_COUNT, MAX_PAY_DELAY, CREDIT_UTILIZATION) rank among the strongest predictors.",
    )

    # 13. Streamlit Application Showcase
    _add_bullet_slide(
        prs,
        "Interactive Streamlit Web Application (app.py)",
        [
            "Risk Prediction Tab: Enter customer profile or load Low/Medium/High presets; displays probability, Risk Gauge, and 6-month Bill vs. Payment chart.",
            "Local Risk Drivers: Shows which exact customer factors pushed predicted risk up or down vs. a typical profile.",
            "Batch Portfolio Scoring Tab: Upload any customer CSV, view portfolio risk breakdown, and download scored predictions.",
            "Policy Simulator Tab: Slide the decision threshold live (0.20–0.74) to inspect Recall vs. Precision trade-offs.",
            "Model Benchmarks & EDA Tabs: Browse verified comparison tables and visualizations directly in the browser.",
        ],
        "Running locally at http://localhost:8501 via `streamlit run app.py`",
    )

    # 14. Advantages, Limitations & Future Scope
    _add_advantages_slide(prs)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    return output_path


if __name__ == "__main__":
    out = build_presentation()
    print(f"Presentation saved to: {out}")

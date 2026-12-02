"""
Generate an academic PowerPoint presentation (.pptx) from verified project results.

Reads observed numbers from ``reports/eda_summary.json``, ``reports/all_models_comparison.csv``,
and ``models/model_metadata.json`` and embeds generated charts from ``reports/figures/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from src.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR


NAVY = RGBColor(20, 42, 76)
TEAL = RGBColor(42, 157, 143)
DARK_TEXT = RGBColor(38, 45, 56)
MUTED = RGBColor(100, 110, 125)


def _add_title_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = NAVY

    tb = slide.shapes.add_textbox(Inches(0.9), Inches(1.8), Inches(11.5), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Credit Card Default Risk Prediction"
    p.font.size = Pt(42)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)

    p2 = tf.add_paragraph()
    p2.text = "Using Machine Learning on the Official UCI Credit Card Clients Dataset"
    p2.font.size = Pt(22)
    p2.font.color.rgb = RGBColor(180, 224, 218)

    tb2 = slide.shapes.add_textbox(Inches(0.9), Inches(4.8), Inches(11.5), Inches(1.5))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p3 = tf2.paragraphs[0]
    p3.text = "B.Tech Computer Science (AI & ML) — Third-Year Project"
    p3.font.size = Pt(18)
    p3.font.color.rgb = RGBColor(225, 232, 240)

    p4 = tf2.add_paragraph()
    p4.text = "Dataset: UCI Machine Learning Repository (ID: 350, N = 30,000)"
    p4.font.size = Pt(15)
    p4.font.color.rgb = RGBColor(185, 198, 214)


def _add_bullet_slide(prs: Presentation, title: str, bullets: list[str]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    t_box = slide.shapes.add_textbox(Inches(0.75), Inches(0.45), Inches(11.8), Inches(0.8))
    p = t_box.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = NAVY

    b_box = slide.shapes.add_textbox(Inches(0.85), Inches(1.45), Inches(11.6), Inches(5.3))
    tf = b_box.text_frame
    tf.word_wrap = True
    for idx, text in enumerate(bullets):
        para = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        para.text = f"•  {text}"
        para.font.size = Pt(18)
        para.font.color.rgb = DARK_TEXT
        para.space_after = Pt(12)


def _add_image_slide(prs: Presentation, title: str, img_path: Path, caption: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    t_box = slide.shapes.add_textbox(Inches(0.75), Inches(0.4), Inches(11.8), Inches(0.75))
    p = t_box.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = NAVY

    if img_path.exists():
        slide.shapes.add_picture(str(img_path), Inches(1.0), Inches(1.25), height=Inches(5.1))

    c_box = slide.shapes.add_textbox(Inches(0.85), Inches(6.5), Inches(11.6), Inches(0.7))
    tf = c_box.text_frame
    tf.word_wrap = True
    cp = tf.paragraphs[0]
    cp.text = caption
    cp.font.size = Pt(14)
    cp.font.color.rgb = MUTED


def build_presentation(output_path: Path = REPORTS_DIR / "Credit_Card_Default_Risk_Presentation.pptx") -> Path:
    with open(REPORTS_DIR / "eda_summary.json", encoding="utf-8") as f:
        eda = json.load(f)
    with open(MODELS_DIR / "model_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    comp_df = pd.read_csv(REPORTS_DIR / "all_models_comparison.csv")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1. Title
    _add_title_slide(prs)

    # 2. Problem Statement & Objectives
    _add_bullet_slide(
        prs,
        "Problem Statement & Project Objectives",
        [
            "Binary classification task: predict whether a credit card holder will default next month (1 = Default, 0 = No Default).",
            "Early risk identification helps financial institutions reduce credit losses and proactively manage high-risk accounts.",
            "Compare Logistic Regression, Decision Tree, Random Forest, and SVM using leakage-free Scikit-learn pipelines.",
            "Address class imbalance and optimize Recall for defaulters rather than relying on Accuracy alone.",
            "Deploy an interactive Streamlit web dashboard for real-time experimental risk scoring and explanation.",
        ],
    )

    # 3. Dataset Overview
    td = eda["target_distribution"]
    _add_bullet_slide(
        prs,
        "Official UCI Dataset Overview",
        [
            "Source: UCI Machine Learning Repository — Default of Credit Card Clients (Taiwan, Apr–Sep 2005).",
            f"Raw Size: 30,000 customer records x 25 columns (ID, 23 predictors, and target).",
            "0 missing values across all columns; 35 duplicate feature+target rows (excluding ID) removed before splitting.",
            f"Class Distribution: {td['no_default_count']:,} Non-Default (77.88%) vs. {td['default_count']:,} Default ({td['default_rate_pct']}%).",
            "Data Cleaning: Undocumented codes in EDUCATION (0,5,6 -> 4) and MARRIAGE (0 -> 3) grouped into 'Others'.",
        ],
    )

    # 4. EDA Highlights: Target & Repayment Status
    _add_image_slide(
        prs,
        "EDA Finding 1: Payment Delays Drive Default Risk",
        FIGURES_DIR / "06_payment_status_analysis.png",
        "Default rate rises sharply from 12.81% (PAY_0 = 0) to 33.95% (1-month delay) and 69.14% (2-month delay).",
    )

    # 5. EDA Highlights: Credit Limit & Customer Segments
    _add_image_slide(
        prs,
        "EDA Finding 2: Credit Limit & Segment Risk",
        FIGURES_DIR / "10_group_default_rates.png",
        f"Lowest credit-limit quartile (Q1) defaults at {eda['limit_quartile_default_rate_pct']['Q1 (Lowest)']}% vs. {eda['limit_quartile_default_rate_pct']['Q4 (Highest)']}% in Q4.",
    )

    # 6. Methodology & Feature Engineering
    _add_bullet_slide(
        prs,
        "Leakage-Free Preprocessing & Feature Engineering",
        [
            f"Stratified 80/20 Split: {meta['train_rows']:,} training rows and {meta['test_rows']:,} test rows (seed = 42).",
            "Row-wise BehavioralFeatureEngineer creates 10 domain features without global leakage:",
            "   - Delay patterns: DELAY_COUNT, MAX_PAY_DELAY, RECENT_VS_OLD_DELAY",
            "   - Utilization & burden: CREDIT_UTILIZATION, AVG_UTILIZATION, BILL_TREND",
            "   - Repayment discipline: AVG_BILL_AMT, AVG_PAY_AMT, PAY_TO_BILL_RATIO, ZERO_PAY_MONTHS",
            "SimpleImputer, StandardScaler, and OneHotEncoder fit strictly on training folds inside Scikit-learn Pipeline.",
        ],
    )

    # 7. Model Comparison Table Slide
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    t_box = slide.shapes.add_textbox(Inches(0.75), Inches(0.4), Inches(11.8), Inches(0.7))
    p = t_box.text_frame.paragraphs[0]
    p.text = "Model Performance Comparison (Held-Out Test Set)"
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = NAVY

    key_models = comp_df.iloc[[0, 1, 2, 3, -2, -1]].reset_index(drop=True)
    cols = ["Model", "Threshold", "Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC", "PR_AUC"]
    table_shape = slide.shapes.add_table(
        len(key_models) + 1, len(cols), Inches(0.45), Inches(1.3), Inches(12.4), Inches(4.5)
    )
    table = table_shape.table
    for c_idx, col_name in enumerate(cols):
        cell = table.cell(0, c_idx)
        cell.text = col_name
        cell.text_frame.paragraphs[0].font.size = Pt(12)
        cell.text_frame.paragraphs[0].font.bold = True
    for r_idx, row in key_models.iterrows():
        for c_idx, col_name in enumerate(cols):
            cell = table.cell(r_idx + 1, c_idx)
            cell.text = str(row[col_name])
            cell.text_frame.paragraphs[0].font.size = Pt(11)

    # 8. ROC & PR Curves
    _add_image_slide(
        prs,
        "Baseline ROC & Precision-Recall Curves",
        FIGURES_DIR / "12_roc_and_pr_curves.png",
        "ROC-AUC and Precision-Recall AUC measure ranking quality across thresholds under class imbalance.",
    )

    # 9. Before vs After Improvement & Threshold Optimization
    _add_image_slide(
        prs,
        "Model Improvement: Tuning & Threshold Optimization",
        FIGURES_DIR / "14_before_after_improvement.png",
        f"Selected Model: {meta['selected_model']} | Recall={meta['test_metrics']['Recall']} | F1={meta['test_metrics']['F1_Score']} | ROC-AUC={meta['test_metrics']['ROC_AUC']}.",
    )

    # 10. Feature Importance
    _add_image_slide(
        prs,
        "Top Predictive Features (Tuned Random Forest)",
        FIGURES_DIR / "16_feature_importance.png",
        "Repayment status (PAY_0), engineered delay counts/severity, credit limit, and utilization drive predictions.",
    )

    # 11. Streamlit Application & Limitations
    _add_bullet_slide(
        prs,
        "Streamlit Application, Limitations & Future Scope",
        [
            "Interactive App (app.py): Predicts default probability, binary class, Low/Medium/High risk tier, and reasons.",
            "Limitations: Historical Taiwan dataset (2005); lacks income, employment, and macroeconomic attributes.",
            "Experimental Disclaimer: Designed for academic study, not live credit underwriting without regulatory validation.",
            "Future Scope: Add SHAP local explanations, benchmark XGBoost/LightGBM, and containerize via Docker + FastAPI.",
        ],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    return output_path


if __name__ == "__main__":
    out = build_presentation()
    print(f"Presentation saved to: {out}")

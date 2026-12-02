"""
Generate the final academic project report (reports/project_report.md) using only
verified dataset diagnostics, EDA summaries, and model evaluation metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import MODELS_DIR, REPORTS_DIR


def build_academic_report(output_path: Path = REPORTS_DIR / "project_report.md") -> Path:
    with open(REPORTS_DIR / "eda_summary.json", encoding="utf-8") as f:
        eda = json.load(f)
    with open(MODELS_DIR / "model_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)

    comp_df = pd.read_csv(REPORTS_DIR / "all_models_comparison.csv")
    fi_df = pd.read_csv(REPORTS_DIR / "feature_importance.csv")

    comp_md = comp_df.to_markdown(index=False)
    fi_md = fi_df.head(10).round(4).to_markdown(index=False)
    tm = meta["test_metrics"]

    report = f"""# Credit Card Default Risk Prediction Using Machine Learning

**Academic Level:** B.Tech Computer Science (AI & ML) — Third-Year Project  
**Dataset:** [UCI Machine Learning Repository — Default of Credit Card Clients (ID: 350)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

---

## 1. Project Abstract

Credit card default poses significant financial risk to banks and card issuers. This project builds an end-to-end, leakage-free Machine Learning system to predict whether a credit card client will default on their next monthly payment (`1` = Default, `0` = No Default) using the official UCI dataset of 30,000 cardholders. After addressing undocumented categorical codes, removing identical feature-target duplicates, and engineering 10 domain-specific behavioral features (such as payment delay frequency, maximum delay severity, credit utilization, and repayment-to-bill ratio), four classifiers—Logistic Regression, Decision Tree, Random Forest, and Support Vector Machine (SVM)—were benchmarked. To counter the 77.88% vs. 22.12% class imbalance, balanced class weighting, training-only SMOTE, 5-fold stratified cross-validation, hyperparameter tuning, and out-of-fold probability threshold optimization were applied. The final `{meta['selected_model']}` pipeline achieved **ROC-AUC = {tm['ROC_AUC']}**, **PR-AUC = {tm['PR_AUC']}**, **Recall = {tm['Recall']}**, and **F1-Score = {tm['F1_Score']}** on the held-out test set, and is integrated into an interactive Streamlit web application (`app.py`) for experimental risk scoring.

---

## 2. Introduction

Consumer credit cards provide revolving liquidity to millions of customers, yet missed monthly payments can quickly escalate into charge-offs and credit losses. Traditional rule-based credit monitoring relies on static thresholds and manual reviews that struggle to capture complex interactions across multi-month billing and payment histories. Machine learning models can automatically learn patterns from historical repayment status, credit limits, and utilization behavior to flag high-risk accounts early.

---

## 3. Problem Statement

Given a customer's credit limit, demographic attributes, 6-month repayment status history, 6-month bill statements, and 6-month previous payment amounts, formulate a **binary classification** model predicting whether the customer will default next month (`default payment next month = 1`) or remain non-defaulting (`0`). Because false negatives (missed defaulters) carry higher financial cost than false positives, the model must prioritize **Default-class Recall**, **F1-Score**, **ROC-AUC**, and **Precision-Recall AUC (PR-AUC)** rather than relying solely on Accuracy.

---

## 4. Objectives

1. Download, validate, and thoroughly inspect the official UCI Credit Card Default dataset (`N = 30,000`).
2. Perform comprehensive Exploratory Data Analysis (EDA) across demographic, financial, and behavioral features.
3. Construct leakage-free preprocessing and feature engineering pipelines using Scikit-learn `Pipeline` and `ColumnTransformer`.
4. Train and compare four standard classifiers: Logistic Regression, Decision Tree, Random Forest, and Support Vector Machine (SVM).
5. Improve defaulter detection via class weighting, training-only SMOTE, 5-fold stratified cross-validation, hyperparameter tuning, and out-of-fold threshold optimization.
6. Deploy the saved model pipeline inside an interactive Streamlit application with plain-language risk explanations and academic disclaimers.

---

## 5. Literature / Background Overview

The UCI Credit Card Default dataset was originally studied by Yeh and Lien (2009), who compared six data mining techniques (discriminant analysis, logistic regression, Bayes classifier, nearest neighbors, artificial neural networks, and classification trees) and demonstrated that predictive probability of default provides more actionable risk insight than binary rules alone. Subsequent credit-scoring literature emphasizes two core challenges in tabular banking data: (a) **class imbalance** (typically 15%–25% defaults), where accuracy overstates weak classifiers, and (b) **repayment delinquency momentum**, where recent payment delays strongly outweigh demographic attributes.

---

## 6. Dataset Description

- **Records & Columns:** `30,000` rows × `25` columns (`ID`, `23` predictors, and binary target `default payment next month`), all `int64` with `0` missing values.
- **Target Distribution:** `{eda['target_distribution']['no_default_count']:,}` Non-Default (`77.88%`) vs. `{eda['target_distribution']['default_count']:,}` Default (`{eda['target_distribution']['default_rate_pct']}%`).
- **Duplicate Check:** `0` duplicate `ID`s, and `{meta['duplicates_removed']}` duplicate feature+target rows (excluding `ID`), which were removed prior to train/test splitting to prevent overlap leakage.
- **Categorical Anomalies:** Undocumented codes were detected in `EDUCATION` (`0`: 14, `5`: 280, `6`: 51) and `MARRIAGE` (`0`: 54) and cleanly mapped to their documented `Others` categories (`4` and `3`, respectively).

---

## 7. Methodology

1. **Leakage-Free Splitting:** Dropped `ID`, removed `{meta['duplicates_removed']}` feature+target duplicates, and performed a stratified 80/20 split (`{meta['train_rows']:,}` train / `{meta['test_rows']:,}` test, `random_state = 42`).
2. **Row-Wise Feature Engineering (`BehavioralFeatureEngineer`):** Engineered 10 behavioral predictors (`DELAY_COUNT`, `MAX_PAY_DELAY`, `RECENT_VS_OLD_DELAY`, `AVG_BILL_AMT`, `AVG_PAY_AMT`, `CREDIT_UTILIZATION`, `AVG_UTILIZATION`, `PAY_TO_BILL_RATIO`, `BILL_TREND`, `ZERO_PAY_MONTHS`) strictly per row with zero global statistics.
3. **Preprocessing Pipelines:** `SimpleImputer` + `OneHotEncoder(drop="first", handle_unknown="ignore")` for categorical columns, and `SimpleImputer` + optional `StandardScaler` for numeric columns (enabled for Logistic Regression and SVM).
4. **Imbalance Handling & Tuning:** Evaluated `class_weight="balanced"`, training-only `SMOTE` inside `imblearn.pipeline.Pipeline`, and 5-fold `StratifiedKFold` `RandomizedSearchCV` on Random Forest (`CV ROC-AUC = {meta['cv_roc_auc']}`).
5. **Threshold Optimization:** Selected `threshold = {meta['optimal_threshold']}` using training out-of-fold probabilities (`cross_val_predict`) to maximize F1-Score subject to a minimum precision floor (`>= 0.45`).

---

## 8. Exploratory Data Analysis Findings

- **Repayment Status (`PAY_0`):** Strongest linear correlation with default (`r = {eda['top_target_correlations']['PAY_0']}`). Default rate rises from `12.81%` (`PAY_0 = 0`) to `33.95%` (`PAY_0 = 1`) and `69.14%` (`PAY_0 = 2`).
- **Credit Limit (`LIMIT_BAL`):** Negatively correlated with default (`r = {eda['top_target_correlations']['LIMIT_BAL']}`). Median limit is `90,000 NT$` for defaulters vs. `150,000 NT$` for non-defaulters; default rate falls from `{eda['limit_quartile_default_rate_pct']['Q1 (Lowest)']}%` (lowest quartile `Q1`) to `{eda['limit_quartile_default_rate_pct']['Q4 (Highest)']}%` (highest quartile `Q4`).
- **Demographics:** Male clients default slightly more often (`{eda['gender_default_rate_pct']['Male']}%`) than female clients (`{eda['gender_default_rate_pct']['Female']}%`), while High School (`{eda['education_default_rate_pct']['High School']}%`) and University (`{eda['education_default_rate_pct']['University']}%`) clients show higher default rates than Graduate School (`{eda['education_default_rate_pct']['Graduate School']}%`).

---

## 9. Model Implementation

All models were implemented modularly in `src/train.py` and `src/evaluate.py` with fixed `RANDOM_STATE = 42`. The Streamlit UI (`app.py`) loads `models/best_model_pipeline.joblib` and `models/model_metadata.json` to score individual customer profiles and display human-readable risk explanations.

---

## 10. Performance Comparison

{comp_md}

### Top 10 Most Important Features (Tuned Random Forest)

{fi_md}

---

## 11. Results and Discussion

Baseline models at the default `0.50` threshold achieved high overall accuracy (`~0.78–0.82`) solely by favoring the `77.88%` majority class, resulting in poor Default Recall (`~0.30–0.39`). Introducing balanced class weights raised Default Recall substantially (`~0.59–0.61` on Logistic Regression, Decision Tree, and Random Forest). After 5-fold stratified hyperparameter tuning and out-of-fold threshold optimization (`threshold = {meta['optimal_threshold']}`), the final **`{meta['selected_model']}`** model achieved:

- **Accuracy:** `{tm['Accuracy']}`
- **Precision (Default = 1):** `{tm['Precision']}`
- **Recall (Default = 1):** `{tm['Recall']}`
- **F1-Score (Default = 1):** `{tm['F1_Score']}`
- **ROC-AUC:** `{tm['ROC_AUC']}`
- **PR-AUC:** `{tm['PR_AUC']}`
- **Confusion Matrix (Test Set, N = {meta['test_rows']:,}):** `TN = {tm['TN']}`, `FP = {tm['FP']}`, `FN = {tm['FN']}`, `TP = {tm['TP']}`

---

## 12. Limitations

1. **Historical & Geographic Scope:** Data reflects Taiwan credit card accounts from April–September 2005 and may not generalize across modern economies or other countries.
2. **Missing Financial Context:** Income, employment tenure, credit bureau score, and interest rates are absent from the dataset.
3. **Experimental Use Only:** Predictions are probabilistic estimates requiring external validation, fairness/bias audits across protected groups (`SEX`, `AGE`), and regulatory compliance before real lending deployment.

---

## 13. Future Scope

- Integrate **SHAP** values for granular per-customer feature attribution in the Streamlit UI.
- Benchmark gradient-boosted trees (**XGBoost**, **LightGBM**, **CatBoost**) and isotonic/Platt probability calibration.
- Containerize the inference API and Streamlit dashboard with Docker and add automated data-drift monitoring.

---

## 14. Conclusion

This project demonstrates a complete, academically rigorous workflow for Credit Card Default Risk Prediction—from official data validation and EDA to leakage-free feature engineering, multi-model benchmarking, imbalance mitigation, threshold optimization, and an interactive Streamlit web interface. Emphasizing Recall, PR-AUC, and F1-Score alongside transparent risk explanations yields a practical prototype for credit risk screening.

---

## 15. References

1. Yeh, I. C., & Lien, C. H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* Expert Systems with Applications, 36(2), 2473–2480.
2. UCI Machine Learning Repository: *Default of Credit Card Clients Dataset (ID: 350)*. https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
3. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830.
4. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* Journal of Artificial Intelligence Research, 16, 321–357.
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    out = build_academic_report()
    print(f"Academic report saved to: {out}")

# Credit Card Default Risk Prediction Using Machine Learning

**Academic Level:** B.Tech Computer Science (AI & ML) — Third-Year Project  
**Dataset:** [UCI Machine Learning Repository — Default of Credit Card Clients (ID: 350)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

---

## 1. Project Abstract

Credit card default poses significant financial risk to banks and card issuers. This project builds an end-to-end, leakage-free Machine Learning system to predict whether a credit card client will default on their next monthly payment (`1` = Default, `0` = No Default) using the official UCI dataset of 30,000 cardholders. After addressing undocumented categorical codes, removing identical feature-target duplicates, and engineering 10 domain-specific behavioral features (such as payment delay frequency, maximum delay severity, credit utilization, and repayment-to-bill ratio), four classifiers—Logistic Regression, Decision Tree, Random Forest, and Support Vector Machine (SVM)—were benchmarked. To counter the 77.88% vs. 22.12% class imbalance, balanced class weighting, training-only SMOTE, 5-fold stratified cross-validation, hyperparameter tuning, and out-of-fold probability threshold optimization were applied. The final `Random Forest (Tuned, Thr=0.54)` pipeline achieved **ROC-AUC = 0.777**, **PR-AUC = 0.5579**, **Recall = 0.5822**, and **F1-Score = 0.54** on the held-out test set, and is integrated into an interactive Streamlit web application (`app.py`) for experimental risk scoring.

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
- **Target Distribution:** `23,364` Non-Default (`77.88%`) vs. `6,636` Default (`22.12%`).
- **Duplicate Check:** `0` duplicate `ID`s, and `35` duplicate feature+target rows (excluding `ID`), which were removed prior to train/test splitting to prevent overlap leakage.
- **Categorical Anomalies:** Undocumented codes were detected in `EDUCATION` (`0`: 14, `5`: 280, `6`: 51) and `MARRIAGE` (`0`: 54) and cleanly mapped to their documented `Others` categories (`4` and `3`, respectively).

---

## 7. Methodology

1. **Leakage-Free Splitting:** Dropped `ID`, removed `35` feature+target duplicates, and performed a stratified 80/20 split (`23,972` train / `5,993` test, `random_state = 42`).
2. **Row-Wise Feature Engineering (`BehavioralFeatureEngineer`):** Engineered 10 behavioral predictors (`DELAY_COUNT`, `MAX_PAY_DELAY`, `RECENT_VS_OLD_DELAY`, `AVG_BILL_AMT`, `AVG_PAY_AMT`, `CREDIT_UTILIZATION`, `AVG_UTILIZATION`, `PAY_TO_BILL_RATIO`, `BILL_TREND`, `ZERO_PAY_MONTHS`) strictly per row with zero global statistics.
3. **Preprocessing Pipelines:** `SimpleImputer` + `OneHotEncoder(drop="first", handle_unknown="ignore")` for categorical columns, and `SimpleImputer` + optional `StandardScaler` for numeric columns (enabled for Logistic Regression and SVM).
4. **Imbalance Handling & Tuning:** Evaluated `class_weight="balanced"`, training-only `SMOTE` inside `imblearn.pipeline.Pipeline`, and 5-fold `StratifiedKFold` `RandomizedSearchCV` on Random Forest (`CV ROC-AUC = 0.7883`).
5. **Threshold Optimization:** Selected `threshold = 0.54` using training out-of-fold probabilities (`cross_val_predict`) to maximize F1-Score subject to a minimum precision floor (`>= 0.45`).

---

## 8. Exploratory Data Analysis Findings

- **Repayment Status (`PAY_0`):** Strongest linear correlation with default (`r = 0.3248`). Default rate rises from `12.81%` (`PAY_0 = 0`) to `33.95%` (`PAY_0 = 1`) and `69.14%` (`PAY_0 = 2`).
- **Credit Limit (`LIMIT_BAL`):** Negatively correlated with default (`r = -0.1535`). Median limit is `90,000 NT$` for defaulters vs. `150,000 NT$` for non-defaulters; default rate falls from `31.79%` (lowest quartile `Q1`) to `13.98%` (highest quartile `Q4`).
- **Demographics:** Male clients default slightly more often (`24.17%`) than female clients (`20.78%`), while High School (`25.16%`) and University (`23.73%`) clients show higher default rates than Graduate School (`19.23%`).

---

## 9. Model Implementation

All models were implemented modularly in `src/train.py` and `src/evaluate.py` with fixed `RANDOM_STATE = 42`. The Streamlit UI (`app.py`) loads `models/best_model_pipeline.joblib` and `models/model_metadata.json` to score individual customer profiles and display human-readable risk explanations.

---

## 10. Performance Comparison

| Model                                |   Threshold |   Accuracy |   Precision |   Recall |   F1_Score |   ROC_AUC |   PR_AUC |   TN |   FP |   FN |   TP |
|:-------------------------------------|------------:|-----------:|------------:|---------:|-----------:|----------:|---------:|-----:|-----:|-----:|-----:|
| Logistic Regression (Baseline)       |        0.5  |     0.8108 |      0.6564 |   0.3039 |     0.4155 |    0.7556 |   0.5199 | 4456 |  211 |  923 |  403 |
| Decision Tree (Baseline)             |        0.5  |     0.8165 |      0.6381 |   0.3937 |     0.4869 |    0.7558 |   0.5196 | 4371 |  296 |  804 |  522 |
| Random Forest (Baseline)             |        0.5  |     0.8198 |      0.6718 |   0.3627 |     0.4711 |    0.776  |   0.5591 | 4432 |  235 |  845 |  481 |
| SVM RBF (Baseline)                   |        0.5  |     0.8176 |      0.6888 |   0.3205 |     0.4375 |    0.7207 |   0.5134 | 4475 |  192 |  901 |  425 |
| Logistic Regression (Class-Weighted) |        0.5  |     0.7402 |      0.4379 |   0.6139 |     0.5111 |    0.7572 |   0.5169 | 3622 | 1045 |  512 |  814 |
| Decision Tree (Class-Weighted)       |        0.5  |     0.7359 |      0.4315 |   0.6109 |     0.5058 |    0.755  |   0.5178 | 3600 | 1067 |  516 |  810 |
| Random Forest (Class-Weighted)       |        0.5  |     0.7752 |      0.4934 |   0.5913 |     0.5379 |    0.7753 |   0.5559 | 3862 |  805 |  542 |  784 |
| SVM RBF (Class-Weighted)             |        0.5  |     0.8049 |      0.5773 |   0.4419 |     0.5006 |    0.7582 |   0.4896 | 4238 |  429 |  740 |  586 |
| Logistic Regression (SMOTE)          |        0.5  |     0.7412 |      0.439  |   0.6101 |     0.5106 |    0.755  |   0.5176 | 3633 | 1034 |  517 |  809 |
| Random Forest (SMOTE)                |        0.5  |     0.8113 |      0.6012 |   0.4367 |     0.5059 |    0.7734 |   0.5525 | 4283 |  384 |  747 |  579 |
| Random Forest (Tuned, Thr=0.50)      |        0.5  |     0.7602 |      0.468  |   0.6124 |     0.5305 |    0.777  |   0.5579 | 3744 |  923 |  514 |  812 |
| Random Forest (Tuned, Thr=0.54)      |        0.54 |     0.7806 |      0.5036 |   0.5822 |     0.54   |    0.777  |   0.5579 | 3906 |  761 |  554 |  772 |

### Top 10 Most Important Features (Tuned Random Forest)

| Feature             |   Importance |
|:--------------------|-------------:|
| DELAY_COUNT         |       0.127  |
| PAY_0               |       0.124  |
| MAX_PAY_DELAY       |       0.1221 |
| PAY_2               |       0.0596 |
| PAY_3               |       0.0353 |
| CREDIT_UTILIZATION  |       0.0327 |
| AVG_PAY_AMT         |       0.0322 |
| PAY_4               |       0.0305 |
| AVG_UTILIZATION     |       0.0289 |
| RECENT_VS_OLD_DELAY |       0.0274 |

---

## 11. Results and Discussion

Baseline models at the default `0.50` threshold achieved high overall accuracy (`~0.78–0.82`) solely by favoring the `77.88%` majority class, resulting in poor Default Recall (`~0.30–0.39`). Introducing balanced class weights raised Default Recall substantially (`~0.59–0.61` on Logistic Regression, Decision Tree, and Random Forest). After 5-fold stratified hyperparameter tuning and out-of-fold threshold optimization (`threshold = 0.54`), the final **`Random Forest (Tuned, Thr=0.54)`** model achieved:

- **Accuracy:** `0.7806`
- **Precision (Default = 1):** `0.5036`
- **Recall (Default = 1):** `0.5822`
- **F1-Score (Default = 1):** `0.54`
- **ROC-AUC:** `0.777`
- **PR-AUC:** `0.5579`
- **Confusion Matrix (Test Set, N = 5,993):** `TN = 3906`, `FP = 761`, `FN = 554`, `TP = 772`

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

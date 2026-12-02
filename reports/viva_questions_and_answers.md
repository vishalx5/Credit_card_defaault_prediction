# Viva Questions & Answers — Credit Card Default Risk Prediction

Prepared for B.Tech Computer Science (AI & ML) Project Defense.

---

### Q1. What is the objective of your project and what type of ML problem is it?
**Answer:** The objective is to predict whether a credit card customer will default on their next monthly payment (`1` = Default, `0` = No Default) using 6 months of historical billing, payment, and demographic data. It is a **supervised binary classification** problem on tabular financial data.

---

### Q2. Why can't we evaluate this project using Accuracy alone?
**Answer:** In the UCI dataset, **77.88%** (`23,364`) of clients did not default and **22.12%** (`6,636`) defaulted. A trivial classifier that predicts "No Default" for every single customer achieves **77.88% accuracy** while catching **0% of actual defaulters** (`Recall = 0`). In banking, missing an actual defaulter (False Negative) leads to direct financial loss, so we prioritize **Recall for Class 1**, **F1-Score**, **ROC-AUC**, and **Precision-Recall AUC (PR-AUC)**.

---

### Q3. What is the difference between a False Positive and a False Negative in credit default prediction?
**Answer:**
- **False Negative (FN):** Predicting "No Default" when the customer actually defaults — the bank fails to intervene and suffers credit loss.
- **False Positive (FP):** Predicting "Default" when the customer actually pays on time — the bank may trigger an unnecessary credit review or limit reduction, causing customer friction.
Threshold tuning lets a risk team balance these two costs explicitly.

---

### Q4. How did you prevent data leakage in your pipeline?
**Answer:**
1. **Dropped `ID`** so the model cannot memorize row ordering.
2. **Removed 35 identical feature+target duplicate rows** (excluding `ID`) before splitting, ensuring no test row is an exact duplicate of a training row.
3. **Stratified Train/Test Split first** (`80/20`, `random_state=42`).
4. **Row-wise feature engineering** (`BehavioralFeatureEngineer`) computes ratios and counts strictly per customer row without global statistics.
5. **Scikit-learn `Pipeline` & `ColumnTransformer`** fit `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` **only on `X_train`**, never on `X_test`.
6. **SMOTE inside `imblearn.pipeline.Pipeline`** oversamples only inside training folds during cross-validation.
7. **Threshold optimization** uses **out-of-fold training probabilities (`cross_val_predict`)**, not test-set probabilities.

---

### Q5. Why did you clean `EDUCATION` and `MARRIAGE` codes?
**Answer:** The UCI documentation defines `EDUCATION` as `1–4` and `MARRIAGE` as `1–3`, yet inspection revealed undocumented codes (`0, 5, 6` in `EDUCATION` and `0` in `MARRIAGE`). Grouping undocumented codes into the respective `Others` category (`4` for `EDUCATION`, `3` for `MARRIAGE`) avoids creating sparse, meaningless one-hot columns.

---

### Q6. Explain why `PAY_0` (most recent repayment status) is the strongest feature.
**Answer:** In EDA, `PAY_0` has the highest Pearson correlation with default (`r = 0.3248`). Customers with `PAY_0 = 0` (revolving on time) default at **12.81%**, whereas a 1-month delay (`PAY_0 = 1`) jumps the rate to **33.95%**, and a 2-month delay (`PAY_0 = 2`) jumps it to **69.14%**. Recent delinquency is the strongest behavioral signal of immediate cash-flow distress.

---

### Q7. Why did you engineer features like `CREDIT_UTILIZATION` and `PAY_TO_BILL_RATIO`?
**Answer:** Raw bill amounts (`BILL_AMT1`) alone ignore how big the customer's credit limit (`LIMIT_BAL`) is. A `30,000 NT$` bill means low stress on a `300,000 NT$` limit (10% utilization) but high stress on a `35,000 NT$` limit (85.7% utilization). Similarly, `PAY_TO_BILL_RATIO` captures whether the customer is actively paying down debt or merely rolling balances forward.

---

### Q8. Why does Logistic Regression / SVM require feature scaling while Decision Tree / Random Forest do not?
**Answer:** Logistic Regression and RBF-kernel SVM compute dot products and Euclidean distances across features; without `StandardScaler`, large-scale variables like `LIMIT_BAL` (up to `1,000,000`) would dominate small-scale variables like `PAY_0` (`-2` to `8`). Tree-based models split on single-feature thresholds (`x_j <= t`), which are invariant to monotonic scaling.

---

### Q9. How does SMOTE work, and why must it never be applied before splitting?
**Answer:** SMOTE (Synthetic Minority Over-sampling Technique) synthesizes new minority-class (`Default = 1`) training examples by interpolating between existing minority neighbors in feature space. If applied *before* train/test splitting, synthetic samples generated from test points leak into training and artificially inflate evaluation scores. Placing SMOTE inside `imblearn.pipeline.Pipeline` guarantees synthetic samples are created strictly from training folds.

---

### Q10. Why did you tune the classification probability threshold instead of keeping 0.50?
**Answer:** Standard classifiers default to predicting class `1` when `P(Default) >= 0.50`, which assumes equal misclassification costs and balanced classes. Adjusting the threshold using out-of-fold training probabilities allows us to improve **Default Recall** and **F1-score** intentionally while keeping Precision above an acceptable operational floor.

---

### Q11. What are the main limitations of this project?
**Answer:**
1. **Historical & Geographic Scope:** Data comes from Taiwan credit card holders in April–September 2005; economic conditions and banking rules differ today.
2. **Missing Macroeconomic & Income Features:** The dataset lacks customer income, employment stability, debt-to-income ratio, and interest rates.
3. **Experimental Status:** The model outputs statistical probabilities and requires fairness auditing, calibration monitoring, and regulatory sign-off before any real lending use.

---

### Q12. How would you deploy or extend this project in the future?
**Answer:**
- Add **SHAP** (SHapley Additive exPlanations) for per-customer feature attributions.
- Benchmark gradient boosting algorithms (**XGBoost**, **LightGBM**, **CatBoost**) and probability calibration (`CalibratedClassifierCV`).
- Package the Streamlit UI + FastAPI endpoint inside **Docker** with data-drift monitoring for production deployment.

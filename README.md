# Credit Card Default Risk Prediction

An end-to-end Machine Learning project predicting whether a credit card customer is likely to default on their next monthly payment (`0` = No Default, `1` = Default), built on the official UCI Machine Learning Repository dataset: **Default of Credit Card Clients (Dataset ID: 350)**.

> **Academic & Experimental Disclaimer:** This system is developed for academic and educational demonstration (B.Tech CSE - AI & ML). Predictions are experimental and must **not** be used for actual lending or credit approval decisions without regulatory validation, calibration, and fairness auditing.

---

## Key Highlights

- **Dataset:** Official UCI dataset (`30,000` records × `25` columns, `0` missing values, `77.88%` Non-Default vs. `22.12%` Default).
- **Leakage-Free Preprocessing:** Removes `ID` and 35 identical feature+target duplicates before splitting, performs an 80/20 stratified split (`RANDOM_STATE = 42`), cleans undocumented category codes (`EDUCATION` `0,5,6 → 4`, `MARRIAGE` `0 → 3`), and fits imputation, scaling, encoding, and SMOTE strictly on training folds.
- **Behavioral Feature Engineering:** Adds 10 row-wise domain predictors (`DELAY_COUNT`, `MAX_PAY_DELAY`, `RECENT_VS_OLD_DELAY`, `AVG_BILL_AMT`, `AVG_PAY_AMT`, `CREDIT_UTILIZATION`, `AVG_UTILIZATION`, `PAY_TO_BILL_RATIO`, `BILL_TREND`, `ZERO_PAY_MONTHS`).
- **Model Comparison & Improvement:** Benchmarks Logistic Regression, Decision Tree, Random Forest, and SVM (RBF) across Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC, and Confusion Matrices; applies class weights, training-only SMOTE, 5-fold stratified CV hyperparameter tuning, and out-of-fold probability threshold optimization.
- **Interactive Web App:** Streamlit dashboard (`app.py`) providing real-time default probability, binary class, Low/Medium/High risk category, plain-language prediction explanations, and EDA/model tabs.

---

## Project Structure

```text
credit-card-default-prediction/
├── data/
│   └── raw/                             # Official UCI zip & .xls dataset
├── notebooks/
│   ├── 01_dataset_understanding.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_preprocessing_and_feature_engineering.ipynb
│   └── 04_modeling_evaluation_and_tuning.ipynb
├── src/
│   ├── config.py                        # Paths, seeds, feature definitions
│   ├── data_loader.py                   # Dataset loading & initial diagnostics
│   ├── eda.py                           # Generates 10 EDA figures + summary JSON
│   ├── features.py                      # Leakage-free BehavioralFeatureEngineer
│   ├── preprocessing.py                 # Deduplication, stratified split & pipelines
│   ├── evaluate.py                      # Metrics, threshold sweep & comparison charts
│   ├── train.py                         # Full model benchmarking, CV tuning & saving
│   ├── predict.py                       # Inference & plain-language explanations
│   ├── generate_report.py               # Generates academic report Markdown
│   └── generate_pptx.py                 # Generates PowerPoint deck (.pptx)
├── models/
│   ├── best_model_pipeline.joblib       # Saved end-to-end Scikit-learn Pipeline
│   └── model_metadata.json              # Threshold, risk tiers & verified metrics
├── reports/
│   ├── figures/                         # 16 EDA & evaluation charts
│   ├── all_models_comparison.csv        # Full model comparison table
│   ├── project_report.md                # 15-section B.Tech academic report
│   ├── viva_questions_and_answers.md    # Viva preparation Q&A
│   └── Credit_Card_Default_Risk_Presentation.pptx
├── tests/
│   └── test_pipeline.py                 # Automated pytest suite
├── app.py                               # Interactive Streamlit application
├── requirements.txt
└── README.md
```

---

## How to Run Locally (Localhost)

### 1. Install Dependencies
```powershell
cd "C:\Users\vishal jha\.gemini\antigravity\scratch\credit-card-default-prediction"
pip install -r requirements.txt
```

### 2. Launch the Interactive Web App (`http://localhost:8501`)
```powershell
streamlit run app.py
```

### 3. Re-run Pipeline Scripts (Optional)
```powershell
python -m src.data_loader      # Stage 1: Dataset inspection report
python -m src.eda              # Stage 2: Generate EDA figures & summary
python -m src.train            # Stage 3-5: Train, tune, evaluate & save model
python -m src.generate_report  # Generate academic report
python -m src.generate_pptx    # Generate PowerPoint presentation
pytest                         # Run automated test suite
```

### 4. View Jupyter Notebooks
Open any notebook in `notebooks/` directly inside **VS Code / Antigravity** or **Google Colab**, or install `notebook` (`pip install notebook`) and run `jupyter notebook`.

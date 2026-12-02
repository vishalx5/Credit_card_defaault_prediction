# Credit Card Default Risk Prediction

An end-to-end Machine Learning project predicting whether a credit card customer is likely to default on their next monthly payment (`0` = No Default, `1` = Default), built using the official UCI Machine Learning Repository dataset: **Default of Credit Card Clients (Dataset ID: 350)**.

> **Academic & Experimental Disclaimer:** This system is developed for academic and educational demonstration purposes (B.Tech CSE - AI & ML). Model predictions are experimental and must not be used for real-world credit underwriting or lending decisions without extensive domain validation, regulatory compliance checks, and bias auditing.

## Dataset

- **Source:** [UCI Machine Learning Repository — Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- **Records:** 30,000 credit card clients in Taiwan (April 2005 – September 2005)
- **Features:** 23 predictor variables (`X1`–`X23`) + target variable (`default payment next month`)

## Project Structure

```text
credit-card-default-prediction/
├── data/
│   ├── raw/                 # Official downloaded UCI dataset
│   └── processed/           # Cleaned/split artifacts (generated in pipeline)
├── notebooks/               # Step-by-step Jupyter notebooks (EDA, modeling, evaluation)
├── src/                     # Modular Python scripts for loading, preprocessing, training
├── models/                  # Saved preprocessing pipelines and trained ML models
├── reports/                 # Figures, evaluation summaries, academic report, PPTX, viva Q&A
├── app.py                   # Interactive Streamlit web application (upcoming)
├── requirements.txt         # Python dependencies
└── README.md                # Project overview and setup instructions
```

## Setup

```bash
pip install -r requirements.txt
```

## Project Stages

1. **Dataset Download & Initial Inspection** *(Current Stage)*
2. Exploratory Data Analysis (EDA)
3. Data Preprocessing & Feature Engineering (Leakage-Free Pipelines)
4. Model Development & Evaluation (Logistic Regression, Decision Tree, Random Forest, SVM)
5. Model Improvement (Imbalance Handling, Tuning, Threshold Optimization)
6. Interactive Streamlit Application
7. Final Academic Report, Presentation (PPTX), and Viva Q&A

"""Unit and integration tests for the Credit Card Default Risk Prediction pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import MODELS_DIR
from src.data_loader import load_raw_dataset
from src.features import ENGINEERED_FEATURE_NAMES, BehavioralFeatureEngineer
from src.predict import (
    compute_customer_metrics,
    compute_local_feature_contributions,
    predict_batch_dataframe,
    predict_single_customer,
)
from src.preprocessing import build_preprocessing_pipeline, prepare_clean_dataframe, stratified_split


def test_raw_dataset_shape_and_integrity() -> None:
    df = load_raw_dataset()
    assert df.shape == (30000, 25)
    assert int(df.isna().sum().sum()) == 0


def test_prepare_clean_dataframe_removes_id_and_duplicates() -> None:
    df = load_raw_dataset()
    X, y, n_removed = prepare_clean_dataframe(df, drop_feature_duplicates=True)
    assert "ID" not in X.columns
    assert X.shape[1] == 23
    assert n_removed == 35
    assert len(X) == len(y) == 29965


def test_feature_engineering_cleans_codes_and_handles_negative_bills() -> None:
    sample = pd.DataFrame(
        [
            {
                "ID": 999,
                "LIMIT_BAL": 50000,
                "SEX": 1,
                "EDUCATION": 0,
                "MARRIAGE": 0,
                "AGE": 30,
                "PAY_0": 2,
                "PAY_2": 1,
                "PAY_3": 0,
                "PAY_4": -1,
                "PAY_5": -2,
                "PAY_6": 0,
                "BILL_AMT1": -500,
                "BILL_AMT2": 1000,
                "BILL_AMT3": 2000,
                "BILL_AMT4": 0,
                "BILL_AMT5": 0,
                "BILL_AMT6": 0,
                "PAY_AMT1": 0,
                "PAY_AMT2": 500,
                "PAY_AMT3": 0,
                "PAY_AMT4": 0,
                "PAY_AMT5": 0,
                "PAY_AMT6": 0,
            }
        ]
    )
    fe = BehavioralFeatureEngineer(add_engineered_features=True)
    out = fe.transform(sample)
    assert "ID" not in out.columns
    assert int(out["EDUCATION"].iloc[0]) == 4
    assert int(out["MARRIAGE"].iloc[0]) == 3
    for col in ENGINEERED_FEATURE_NAMES:
        assert col in out.columns
        assert np.isfinite(out[col].iloc[0])
    assert out["CREDIT_UTILIZATION"].iloc[0] == 0.0
    assert out["DELAY_COUNT"].iloc[0] == 2
    assert out["ZERO_PAY_MONTHS"].iloc[0] == 5


def test_preprocessing_pipeline_stratified_fit_transform() -> None:
    df = load_raw_dataset()
    X, y, _ = prepare_clean_dataframe(df, drop_feature_duplicates=True)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2)

    pipe = build_preprocessing_pipeline(scale_numeric=True, add_engineered_features=True)
    X_train_t = pipe.fit_transform(X_train, y_train)
    X_test_t = pipe.transform(X_test)

    assert X_train_t.shape[0] == len(X_train)
    assert X_test_t.shape[0] == len(X_test)
    assert X_train_t.shape[1] == X_test_t.shape[1]
    assert not X_train_t.isna().any().any()
    assert not X_test_t.isna().any().any()


def test_saved_model_end_to_end_prediction() -> None:
    model_file = MODELS_DIR / "best_model_pipeline.joblib"
    assert model_file.exists(), "Run `python -m src.train` before running inference tests."

    customer = {
        "LIMIT_BAL": 40000,
        "SEX": 1,
        "EDUCATION": 2,
        "MARRIAGE": 2,
        "AGE": 27,
        "PAY_0": 2,
        "PAY_2": 2,
        "PAY_3": 1,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 35000,
        "BILL_AMT2": 34000,
        "BILL_AMT3": 33000,
        "BILL_AMT4": 30000,
        "BILL_AMT5": 29000,
        "BILL_AMT6": 28000,
        "PAY_AMT1": 500,
        "PAY_AMT2": 500,
        "PAY_AMT3": 1000,
        "PAY_AMT4": 1000,
        "PAY_AMT5": 1000,
        "PAY_AMT6": 1000,
    }
    res = predict_single_customer(customer)
    assert 0.0 <= res["default_probability"] <= 1.0
    assert res["predicted_class"] in (0, 1)
    assert res["risk_category"] in ("Low", "Medium", "High")
    assert len(res["explanations"]) >= 1
    assert res["behavioral_metrics"]["delay_count"] == 3


def test_local_contributions_and_batch_scoring() -> None:
    customer = {
        "LIMIT_BAL": 40000,
        "SEX": 1,
        "EDUCATION": 2,
        "MARRIAGE": 2,
        "AGE": 27,
        "PAY_0": 2,
        "PAY_2": 2,
        "PAY_3": 1,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 35000,
        "BILL_AMT2": 34000,
        "BILL_AMT3": 33000,
        "BILL_AMT4": 30000,
        "BILL_AMT5": 29000,
        "BILL_AMT6": 28000,
        "PAY_AMT1": 500,
        "PAY_AMT2": 500,
        "PAY_AMT3": 1000,
        "PAY_AMT4": 1000,
        "PAY_AMT5": 1000,
        "PAY_AMT6": 1000,
    }
    metrics = compute_customer_metrics(customer)
    assert metrics["credit_utilization_pct"] == 87.5

    contrib_df = compute_local_feature_contributions(customer)
    assert len(contrib_df) == 6
    assert {"Factor", "Risk_Impact_Pct", "Direction"}.issubset(contrib_df.columns)

    batch_df = pd.DataFrame([customer, {**customer, "LIMIT_BAL": 300000, "PAY_0": -1, "PAY_2": -1, "PAY_3": -1}])
    scored = predict_batch_dataframe(batch_df)
    assert len(scored) == 2
    assert {"default_probability_pct", "predicted_class", "risk_category"}.issubset(scored.columns)

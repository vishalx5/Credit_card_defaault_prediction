"""
Leakage-free preprocessing and train/test splitting utilities.

Separates features from target, removes identical feature+target duplicates before
splitting (so test rows cannot also appear in train), performs a stratified 80/20 split,
and constructs Scikit-learn preprocessing pipelines tailored to linear/kernel vs.
tree-based models.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ID_COL, RANDOM_STATE, RAW_TARGET_COL, TARGET_COL
from src.features import (
    ALL_NUMERIC_FEATURES,
    BASE_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    BehavioralFeatureEngineer,
)


def prepare_clean_dataframe(
    raw_df: pd.DataFrame, drop_feature_duplicates: bool = True
) -> tuple[pd.DataFrame, pd.Series, int]:
    """Drop ID, rename target, and optionally deduplicate identical feature+target records.

    Args:
        raw_df: Raw DataFrame from ``load_raw_dataset()``.
        drop_feature_duplicates: Whether to drop rows with identical predictors and target
            after excluding ``ID`` (prevents train/test overlap leakage).

    Returns:
        Tuple of ``(X, y, n_duplicates_removed)``.
    """
    df = raw_df.copy()
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    if RAW_TARGET_COL in df.columns:
        df = df.rename(columns={RAW_TARGET_COL: TARGET_COL})

    removed = 0
    if drop_feature_duplicates:
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        removed = before - len(df)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)
    return X, y, removed


def stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split data into stratified train and test partitions to preserve class balance."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def build_preprocessing_pipeline(
    scale_numeric: bool = True,
    add_engineered_features: bool = True,
) -> Pipeline:
    """Build a leakage-free Scikit-learn preprocessing pipeline.

    Args:
        scale_numeric: Apply ``StandardScaler`` to numeric columns (essential for
            Logistic Regression and SVM; optional for tree-based models).
        add_engineered_features: Include behavioral engineered features.

    Returns:
        Unfitted Scikit-learn ``Pipeline`` ready to pair with any classifier or sampler.
    """
    numeric_cols = (
        ALL_NUMERIC_FEATURES if add_engineered_features else BASE_NUMERIC_FEATURES
    )

    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_transformer = Pipeline(steps=num_steps)

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="first",
                    sparse_output=False,
                ),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    column_transformer.set_output(transform="pandas")

    return Pipeline(
        steps=[
            (
                "feature_engineering",
                BehavioralFeatureEngineer(add_engineered_features=add_engineered_features),
            ),
            ("column_transform", column_transformer),
        ]
    )

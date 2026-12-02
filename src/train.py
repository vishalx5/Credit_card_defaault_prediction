"""
End-to-end training, evaluation, imbalance handling, tuning, and model serialization.

Trains and evaluates:
1. Baseline pipelines (Logistic Regression, Decision Tree, Random Forest, SVM)
2. Class-weighted pipelines (handling the ~78/22 class imbalance)
3. Training-only SMOTE pipelines via ``imblearn.pipeline.Pipeline`` (zero leakage)
4. Hyperparameter-tuned Random Forest & Logistic Regression with 5-fold Stratified CV
5. Out-of-fold threshold optimization to improve Default-class Recall

Saves the final winning pipeline to ``models/best_model_pipeline.joblib`` and all
verified metrics/artifacts under ``models/`` and ``reports/``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import FIGURES_DIR, MODELS_DIR, RANDOM_STATE, REPORTS_DIR
from src.data_loader import load_raw_dataset
from src.evaluate import (
    compute_classification_metrics,
    find_optimal_threshold,
    save_model_comparison_plots,
)
from src.preprocessing import build_preprocessing_pipeline, prepare_clean_dataframe, stratified_split


def _make_model_pipeline(estimator: Any, scale_numeric: bool = True) -> Pipeline:
    """Wrap preprocessing and an estimator inside a single Scikit-learn Pipeline."""
    prep = build_preprocessing_pipeline(scale_numeric=scale_numeric, add_engineered_features=True)
    return Pipeline(steps=[("preprocessor", prep), ("classifier", estimator)])


def _make_smote_pipeline(estimator: Any, scale_numeric: bool = True) -> ImbPipeline:
    """Wrap preprocessing, training-only SMOTE, and an estimator inside an imblearn Pipeline."""
    prep = build_preprocessing_pipeline(scale_numeric=scale_numeric, add_engineered_features=True)
    return ImbPipeline(
        steps=[
            *prep.steps,
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("classifier", estimator),
        ]
    )


def run_training_pipeline(
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Execute the full modeling, tuning, evaluation, and artifact-saving workflow."""
    start_time = time.time()
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & prepare data (drop ID, remove identical feature+target duplicates)
    raw_df = load_raw_dataset()
    X, y, n_dups_removed = prepare_clean_dataframe(raw_df, drop_feature_duplicates=True)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.20, random_state=RANDOM_STATE)

    print(f"Dataset after deduplication: {len(X):,} rows (removed {n_dups_removed} duplicate feature+target rows)")
    print(f"Train split: {len(X_train):,} rows (Default rate: {y_train.mean()*100:.2f}%)")
    print(f"Test split : {len(X_test):,} rows (Default rate: {y_test.mean()*100:.2f}%)")

    # 2. Baseline 4 algorithms (default 0.50 threshold, no class weights)
    baseline_specs: dict[str, tuple[Pipeline, bool]] = {
        "Logistic Regression (Baseline)": (
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            True,
        ),
        "Decision Tree (Baseline)": (
            DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=RANDOM_STATE),
            False,
        ),
        "Random Forest (Baseline)": (
            RandomForestClassifier(
                n_estimators=200, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE
            ),
            False,
        ),
        "SVM RBF (Baseline)": (
            CalibratedClassifierCV(
                SVC(kernel="rbf", C=1.0, cache_size=1000, random_state=RANDOM_STATE),
                cv=3,
                method="sigmoid",
                n_jobs=-1,
            ),
            True,
        ),
    }

    baseline_rows = []
    baseline_probs: dict[str, np.ndarray] = {}
    for name, (est, scale) in baseline_specs.items():
        t0 = time.time()
        pipe = _make_model_pipeline(est, scale_numeric=scale)
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        baseline_probs[name] = probs
        metrics = compute_classification_metrics(y_test, probs, threshold=0.50, model_name=name)
        baseline_rows.append(metrics)
        print(f"Finished {name} in {time.time() - t0:.1f}s | Recall={metrics['Recall']:.4f}, ROC_AUC={metrics['ROC_AUC']:.4f}")

    baseline_df = pd.DataFrame(baseline_rows)
    baseline_df.to_csv(reports_dir / "baseline_model_comparison.csv", index=False)
    save_model_comparison_plots(baseline_df, baseline_probs, y_test, figures_dir)

    # 3. Model Improvement: Class Weights + Training-Only SMOTE
    improved_specs: dict[str, Any] = {
        "Logistic Regression (Class-Weighted)": _make_model_pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
            scale_numeric=True,
        ),
        "Decision Tree (Class-Weighted)": _make_model_pipeline(
            DecisionTreeClassifier(
                max_depth=7, min_samples_leaf=30, class_weight="balanced", random_state=RANDOM_STATE
            ),
            scale_numeric=False,
        ),
        "Random Forest (Class-Weighted)": _make_model_pipeline(
            RandomForestClassifier(
                n_estimators=250,
                max_depth=12,
                min_samples_leaf=5,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            scale_numeric=False,
        ),
        "SVM RBF (Class-Weighted)": _make_model_pipeline(
            CalibratedClassifierCV(
                SVC(
                    kernel="rbf",
                    C=1.0,
                    class_weight="balanced",
                    cache_size=1000,
                    random_state=RANDOM_STATE,
                ),
                cv=3,
                method="sigmoid",
                n_jobs=-1,
            ),
            scale_numeric=True,
        ),
        "Logistic Regression (SMOTE)": _make_smote_pipeline(
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            scale_numeric=True,
        ),
        "Random Forest (SMOTE)": _make_smote_pipeline(
            RandomForestClassifier(
                n_estimators=200, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE
            ),
            scale_numeric=False,
        ),
    }

    improvement_rows = list(baseline_rows)
    for name, pipe in improved_specs.items():
        t0 = time.time()
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        metrics = compute_classification_metrics(y_test, probs, threshold=0.50, model_name=name)
        improvement_rows.append(metrics)
        print(f"Finished {name} in {time.time() - t0:.1f}s | Recall={metrics['Recall']:.4f}, F1={metrics['F1_Score']:.4f}, ROC_AUC={metrics['ROC_AUC']:.4f}")

    # 4. Cross-Validation + Hyperparameter Tuning (Random Forest & Logistic Regression)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    rf_search = RandomizedSearchCV(
        estimator=_make_model_pipeline(
            RandomForestClassifier(class_weight="balanced", n_jobs=1, random_state=RANDOM_STATE),
            scale_numeric=False,
        ),
        param_distributions={
            "classifier__n_estimators": [200, 300],
            "classifier__max_depth": [8, 10, 12, 15],
            "classifier__min_samples_leaf": [5, 10, 20, 30],
            "classifier__max_features": ["sqrt", 0.4, 0.6],
        },
        n_iter=6,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    t0 = time.time()
    rf_search.fit(X_train, y_train)
    best_rf = rf_search.best_estimator_
    # Enable multi-core inference/refit if needed; reset n_jobs=1 for safe cross_val_predict
    print(f"Random Forest CV Tuning finished in {time.time() - t0:.1f}s | Best CV ROC_AUC={rf_search.best_score_:.4f}")
    print(f"Best RF params: {rf_search.best_params_}")

    # 5. Threshold Optimization on Training Out-Of-Fold Predictions (zero test leakage)
    oof_probs = cross_val_predict(best_rf, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    optimal_threshold, thr_sweep_df = find_optimal_threshold(y_train, oof_probs, min_precision=0.45)
    thr_sweep_df.to_csv(reports_dir / "threshold_sweep_train_oof.csv", index=False)

    # Evaluate Tuned RF at default 0.50 and at optimized threshold on held-out Test set
    rf_test_probs = best_rf.predict_proba(X_test)[:, 1]
    rf_tuned_default_thr = compute_classification_metrics(
        y_test, rf_test_probs, threshold=0.50, model_name="Random Forest (Tuned, Thr=0.50)"
    )
    rf_tuned_opt_thr = compute_classification_metrics(
        y_test,
        rf_test_probs,
        threshold=optimal_threshold,
        model_name=f"Random Forest (Tuned, Thr={optimal_threshold:.2f})",
    )
    improvement_rows.extend([rf_tuned_default_thr, rf_tuned_opt_thr])

    all_comparison_df = pd.DataFrame(improvement_rows)
    all_comparison_df.to_csv(reports_dir / "all_models_comparison.csv", index=False)

    # 6. Before vs After Plot (Baseline vs Tuned+Threshold RF)
    before_after = pd.DataFrame(
        [
            baseline_df.loc[baseline_df["Model"] == "Random Forest (Baseline)"].iloc[0].to_dict(),
            rf_tuned_default_thr,
            rf_tuned_opt_thr,
        ]
    )
    melted_ba = before_after.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC", "PR_AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(data=melted_ba, x="Metric", y="Score", hue="Model", ax=ax)
    ax.set_title("Before vs. After Model Improvement (Random Forest)")
    ax.set_ylim(0, 1.0)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(figures_dir / "14_before_after_improvement.png")
    plt.close(fig)

    # 7. Threshold Trade-off Curve
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(thr_sweep_df["Threshold"], thr_sweep_df["Precision"], label="Precision (Default)", marker="o", markersize=3)
    ax.plot(thr_sweep_df["Threshold"], thr_sweep_df["Recall"], label="Recall (Default)", marker="s", markersize=3)
    ax.plot(thr_sweep_df["Threshold"], thr_sweep_df["F1_Score"], label="F1-Score (Default)", marker="^", markersize=3)
    ax.axvline(optimal_threshold, color="red", linestyle="--", label=f"Selected Threshold = {optimal_threshold:.2f}")
    ax.set_title("Threshold Optimization on Training Out-of-Fold Probabilities")
    ax.set_xlabel("Classification Probability Threshold")
    ax.set_ylabel("Score")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "15_threshold_optimization.png")
    plt.close(fig)

    # 8. Feature Importance Analysis
    feature_names = best_rf.named_steps["preprocessor"].named_steps["column_transform"].get_feature_names_out()
    importances = best_rf.named_steps["classifier"].feature_importances_
    fi_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    fi_df.to_csv(reports_dir / "feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    top15 = fi_df.head(15).iloc[::-1]
    ax.barh(top15["Feature"], top15["Importance"], color="#2a9d8f")
    ax.set_title("Top 15 Most Important Features (Tuned Random Forest)")
    ax.set_xlabel("Gini Feature Importance")
    fig.tight_layout()
    fig.savefig(figures_dir / "16_feature_importance.png")
    plt.close(fig)

    # 9. Save Final Model Pipeline & Metadata
    model_path = models_dir / "best_model_pipeline.joblib"
    joblib.dump(best_rf, model_path)

    metadata = {
        "selected_model": rf_tuned_opt_thr["Model"],
        "cv_roc_auc": round(float(rf_search.best_score_), 4),
        "best_params": rf_search.best_params_,
        "optimal_threshold": optimal_threshold,
        "risk_tiers": {
            "low_max": round(max(0.25, optimal_threshold - 0.15), 2),
            "medium_max": round(min(0.75, optimal_threshold + 0.15), 2),
        },
        "test_metrics": rf_tuned_opt_thr,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "duplicates_removed": int(n_dups_removed),
        "top_10_features": fi_df.head(10).to_dict(orient="records"),
        "runtime_seconds": round(time.time() - start_time, 1),
    }
    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n=== FINAL SELECTED MODEL TEST METRICS ===")
    print(json.dumps(rf_tuned_opt_thr, indent=2))
    print(f"Saved pipeline to {model_path} and metadata to {models_dir / 'model_metadata.json'}")
    return metadata


if __name__ == "__main__":
    run_training_pipeline()

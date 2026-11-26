"""
Stage 1: Crop Classification Model Training Module.

Trains, evaluates, and selects the best classification model to predict
recommended crops based on soil and weather parameters. Saves complete pipeline
to artifacts/crop_classifier.pkl.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Tuple

import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from src.data.preprocess import get_preprocessed_data

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Constants
RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CLASSIFIER_PATH = ARTIFACTS_DIR / "crop_classifier.pkl"
METRICS_PATH = ARTIFACTS_DIR / "classifier_metrics.json"

FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COL = "label"


def validate_classification_data(df: pd.DataFrame) -> None:
    """Perform data validation checks."""
    logger.info("Performing classification data validation...")
    
    # Missing values check
    missing_counts = df[FEATURE_COLS + [TARGET_COL]].isnull().sum()
    if missing_counts.sum() > 0:
        logger.warning("Missing values found in dataset:\n%s", missing_counts[missing_counts > 0])
    else:
        logger.info("No missing values found.")

    # Duplicate check
    duplicate_count = df.duplicated(subset=FEATURE_COLS).sum()
    logger.info("Duplicate feature rows count: %d", duplicate_count)

    # Class distribution check
    class_dist = df[TARGET_COL].value_counts()
    logger.info("Class distribution (%d classes):\n%s", len(class_dist), class_dist.to_dict())


def build_candidate_pipelines() -> Dict[str, Pipeline]:
    """Define candidate pipelines for crop classification."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000))
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE))
        ]),
        "Decision Tree": Pipeline([
            ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))
        ]),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5))
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE))
        ]),
    }


def train_and_evaluate_classifier() -> Tuple[Pipeline, Dict[str, Any]]:
    """Train candidate models, evaluate metrics, select best, and save artifact."""
    rec_df, _, common_crops = get_preprocessed_data()
    validate_classification_data(rec_df)

    X = rec_df[FEATURE_COLS]
    y = rec_df[TARGET_COL]

    # Train/Test Split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    logger.info("Split dataset: Train size = %d, Test size = %d", len(X_train), len(X_test))

    candidate_pipelines = build_candidate_pipelines()
    results = {}
    best_model_name = None
    best_f1 = -1.0
    best_pipeline = None

    print("\n" + "=" * 80)
    print("STAGE 1: CROP CLASSIFICATION MODEL EVALUATION")
    print("=" * 80)
    print(f"{'Model':<22} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 80)

    for name, pipeline in candidate_pipelines.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=common_crops).tolist()

        results[name] = {
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            "confusion_matrix": cm,
        }

        print(f"{name:<22} | {acc:<10.4f} | {prec:<10.4f} | {rec:<10.4f} | {f1:<10.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_pipeline = pipeline

    print("=" * 80)
    logger.info("Selected best classification model: %s (F1 Score: %.4f)", best_model_name, best_f1)

    # Feature importances if available
    feature_importances = {}
    clf = best_pipeline.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        for col, imp in zip(FEATURE_COLS, clf.feature_importances_):
            feature_importances[col] = float(imp)

    summary_metrics = {
        "best_model": best_model_name,
        "features": FEATURE_COLS,
        "classes": common_crops,
        "model_metrics": results,
        "feature_importances": feature_importances,
        "test_performance": results[best_model_name],
    }

    # Save complete pipeline
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, CLASSIFIER_PATH)
    logger.info("Saved classifier pipeline to %s", CLASSIFIER_PATH)

    # Save evaluation metrics
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_metrics, f, indent=4)
    logger.info("Saved classifier metrics to %s", METRICS_PATH)

    return best_pipeline, summary_metrics


if __name__ == "__main__":
    train_and_evaluate_classifier()

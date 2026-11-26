"""
Stage 2: Crop Yield Regression Model Training Module.

Trains, tunes, and evaluates regression models to predict crop yield.
Incorporates Predicted_Crop as an additional feature, handles ColumnTransformer preprocessing,
saves complete sklearn Pipeline to artifacts/yield_regressor.pkl.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Tuple

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

from src.data.preprocess import get_preprocessed_data

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Constants
RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REGRESSOR_PATH = ARTIFACTS_DIR / "yield_regressor.pkl"
METRICS_PATH = ARTIFACTS_DIR / "regressor_metrics.json"

# IMPORTANT: Target Leakage Control
USE_PRODUCTION_FEATURE: bool = False

NUMERICAL_FEATURES = ["Crop_Year", "Area", "Annual_Rainfall", "Fertilizer", "Pesticide"]
CATEGORICAL_FEATURES = ["Crop", "Season", "State", "Predicted_Crop"]
TARGET_COL = "Yield"


def get_feature_lists(use_production: bool = USE_PRODUCTION_FEATURE) -> Tuple[list, list]:
    """Return numerical and categorical feature lists based on production flag."""
    num_cols = list(NUMERICAL_FEATURES)
    if use_production:
        logger.warning(
            "WARNING: USE_PRODUCTION_FEATURE is enabled! Using 'Production' as a feature "
            "causes severe target leakage because Yield is derived directly from Production / Area."
        )
        num_cols.append("Production")
    return num_cols, list(CATEGORICAL_FEATURES)


def build_preprocessing_pipeline(num_cols: list, cat_cols: list) -> ColumnTransformer:
    """Construct ColumnTransformer for numerical and categorical preprocessing."""
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ]
    )
    return preprocessor


def build_candidate_regressors() -> Dict[str, Any]:
    """Define candidate estimators for yield regression."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "Extra Trees": ExtraTreesRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    }


def simulate_prediction_noise(df: pd.DataFrame, error_rate: float = 0.05) -> pd.DataFrame:
    """
    Optional experiment helper: Simulates classification error in Predicted_Crop
    to test regression robustness.
    """
    df_noisy = df.copy()
    unique_crops = df_noisy["Predicted_Crop"].unique()
    n_errors = int(len(df_noisy) * error_rate)
    error_indices = np.random.choice(df_noisy.index, size=n_errors, replace=False)

    for idx in error_indices:
        current_crop = df_noisy.loc[idx, "Predicted_Crop"]
        other_crops = [c for c in unique_crops if c != current_crop]
        df_noisy.loc[idx, "Predicted_Crop"] = np.random.choice(other_crops)

    return df_noisy


def train_and_evaluate_regressor(use_production: bool = USE_PRODUCTION_FEATURE) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Train, evaluate, tune, and save the Stage 2 crop yield regressor.
    
    DOCUMENTED TRAINING STRATEGY:
    - Historical yield records do not contain soil parameters (N, P, K, temperature, humidity, pH).
    - During training: Predicted_Crop uses the historical mapped crop label as a proxy.
    - During inference: Predicted_Crop comes directly from Stage 1 classification model prediction.
    """
    _, yield_df, common_crops = get_preprocessed_data()

    # Filter yield dataset to common crops
    df = yield_df[yield_df["Crop"].isin(common_crops)].copy()
    logger.info("Filtered yield dataset for common crops: %d rows", len(df))

    # Add Predicted_Crop feature using mapped crop as proxy during training
    df["Predicted_Crop"] = df["Crop"]

    num_cols, cat_cols = get_feature_lists(use_production)
    feature_cols = num_cols + cat_cols

    X = df[feature_cols]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    logger.info("Split yield dataset: Train size = %d, Test size = %d", len(X_train), len(X_test))

    preprocessor = build_preprocessing_pipeline(num_cols, cat_cols)
    candidate_regressors = build_candidate_regressors()

    results = {}
    best_model_name = None
    best_r2 = -float("inf")
    best_raw_model = None

    print("\n" + "=" * 85)
    print("STAGE 2: CROP YIELD REGRESSION MODEL EVALUATION")
    print("=" * 85)
    print(f"{'Model':<24} | {'R² Score':<12} | {'MAE':<14} | {'RMSE':<14}")
    print("-" * 85)

    for name, regressor in candidate_regressors.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", regressor)
        ])

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = root_mean_squared_error(y_test, y_pred)

        results[name] = {
            "r2": float(r2),
            "mae": float(mae),
            "rmse": float(rmse),
        }

        print(f"{name:<24} | {r2:<12.4f} | {mae:<14.4f} | {rmse:<14.4f}")

        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
            best_raw_model = regressor

    print("=" * 85)
    logger.info("Selected best raw regressor: %s (R² Score: %.4f)", best_model_name, best_r2)

    # Hyperparameter Tuning using RandomizedSearchCV if best model is tree-based
    final_pipeline = None
    if best_model_name in ["Random Forest", "Extra Trees", "Gradient Boosting"]:
        logger.info("Performing RandomizedSearchCV hyperparameter tuning for %s...", best_model_name)
        param_distributions = {}
        if best_model_name in ["Random Forest", "Extra Trees"]:
            param_distributions = {
                "regressor__n_estimators": [100, 200, 300],
                "regressor__max_depth": [None, 15, 25, 35],
                "regressor__min_samples_split": [2, 5, 10],
            }
        elif best_model_name == "Gradient Boosting":
            param_distributions = {
                "regressor__n_estimators": [100, 200],
                "regressor__learning_rate": [0.05, 0.1, 0.2],
                "regressor__max_depth": [3, 5, 7],
            }

        search_pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", best_raw_model)
        ])

        search = RandomizedSearchCV(
            search_pipeline,
            param_distributions=param_distributions,
            n_iter=5,
            cv=3,
            scoring="r2",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        search.fit(X_train, y_train)

        final_pipeline = search.best_estimator_
        tuned_y_pred = final_pipeline.predict(X_test)
        tuned_r2 = r2_score(y_test, tuned_y_pred)
        tuned_mae = mean_absolute_error(y_test, tuned_y_pred)
        tuned_rmse = root_mean_squared_error(y_test, tuned_y_pred)

        logger.info("Tuned %s R²: %.4f (vs Raw: %.4f)", best_model_name, tuned_r2, best_r2)
        results[f"{best_model_name} (Tuned)"] = {
            "r2": float(tuned_r2),
            "mae": float(tuned_mae),
            "rmse": float(tuned_rmse),
        }
    else:
        final_pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", best_raw_model)
        ])
        final_pipeline.fit(X_train, y_train)

    # Save complete sklearn pipeline
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, REGRESSOR_PATH)
    logger.info("Saved complete yield regressor pipeline to %s", REGRESSOR_PATH)

    # Extract feature importances if tree model
    reg_step = final_pipeline.named_steps["regressor"]
    prep_step = final_pipeline.named_steps["preprocessor"]

    feature_importances = {}
    try:
        cat_ohe_names = list(prep_step.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(cat_cols))
        all_transformed_cols = num_cols + cat_ohe_names
        if hasattr(reg_step, "feature_importances_"):
            importances = reg_step.feature_importances_
            # Top 15 features
            sorted_indices = np.argsort(importances)[::-1][:15]
            for idx in sorted_indices:
                feature_importances[all_transformed_cols[idx]] = float(importances[idx])
    except Exception as err:
        logger.warning("Could not extract feature importances: %s", err)

    final_pred = final_pipeline.predict(X_test)
    final_metrics = {
        "best_model": best_model_name,
        "use_production_feature": use_production,
        "numerical_features": num_cols,
        "categorical_features": cat_cols,
        "model_metrics": results,
        "test_performance": {
            "r2": float(r2_score(y_test, final_pred)),
            "mae": float(mean_absolute_error(y_test, final_pred)),
            "rmse": float(root_mean_squared_error(y_test, final_pred)),
        },
        "feature_importances": feature_importances,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=4)
    logger.info("Saved regressor metrics to %s", METRICS_PATH)

    return final_pipeline, final_metrics


if __name__ == "__main__":
    train_and_evaluate_regressor()

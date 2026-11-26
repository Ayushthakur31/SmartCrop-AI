"""
Chained Inference Pipeline for SmartCrop AI.

Combines Stage 1 (Crop Recommendation Classifier) and Stage 2 (Crop Yield Regressor)
into a unified end-to-end prediction function.
"""

import logging
from pathlib import Path
from typing import Dict, Any, Union

import joblib
import pandas as pd

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CLASSIFIER_PATH = ARTIFACTS_DIR / "crop_classifier.pkl"
REGRESSOR_PATH = ARTIFACTS_DIR / "yield_regressor.pkl"

# Singleton model caches
_CLASSIFIER_PIPELINE = None
_REGRESSOR_PIPELINE = None


def load_classifier():
    """Load cached classification pipeline."""
    global _CLASSIFIER_PIPELINE
    if _CLASSIFIER_PIPELINE is None:
        if not CLASSIFIER_PATH.exists():
            raise FileNotFoundError(f"Classifier model not found at {CLASSIFIER_PATH}. Run training first.")
        _CLASSIFIER_PIPELINE = joblib.load(CLASSIFIER_PATH)
        logger.info("Loaded Stage 1 Crop Classifier from %s", CLASSIFIER_PATH)
    return _CLASSIFIER_PIPELINE


def load_regressor():
    """Load cached yield regression pipeline."""
    global _REGRESSOR_PIPELINE
    if _REGRESSOR_PIPELINE is None:
        if not REGRESSOR_PATH.exists():
            raise FileNotFoundError(f"Regressor model not found at {REGRESSOR_PATH}. Run training first.")
        _REGRESSOR_PIPELINE = joblib.load(REGRESSOR_PATH)
        logger.info("Loaded Stage 2 Yield Regressor from %s", REGRESSOR_PATH)
    return _REGRESSOR_PIPELINE


def validate_pipeline_inputs(
    N: float,
    P: float,
    K: float,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
    crop_year: int,
    season: str,
    state: str,
    area: float,
    annual_rainfall: float,
    fertilizer: float,
    pesticide: float,
) -> None:
    """Validate numerical inputs against realistic domains."""
    if N < 0 or P < 0 or K < 0:
        raise ValueError("Soil nutrients N, P, K must be non-negative.")
    if not (0.0 <= ph <= 14.0):
        raise ValueError("pH must be within 0.0 to 14.0.")
    if humidity < 0 or humidity > 100:
        raise ValueError("Humidity must be between 0 and 100%.")
    if rainfall < 0:
        raise ValueError("Rainfall must be non-negative.")
    if area <= 0:
        raise ValueError("Area must be strictly greater than 0.")
    if annual_rainfall < 0:
        raise ValueError("Annual rainfall must be non-negative.")
    if fertilizer < 0:
        raise ValueError("Fertilizer amount must be non-negative.")
    if pesticide < 0:
        raise ValueError("Pesticide amount must be non-negative.")
    if not season or not isinstance(season, str):
        raise ValueError("Season must be a non-empty string.")
    if not state or not isinstance(state, str):
        raise ValueError("State must be a non-empty string.")


def predict_crop_and_yield(
    N: float,
    P: float,
    K: float,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
    crop_year: int,
    season: str,
    state: str,
    area: float,
    annual_rainfall: float,
    fertilizer: float,
    pesticide: float,
) -> Dict[str, Union[str, float]]:
    """
    Execute chained end-to-end ML pipeline:
    1. Soil + Weather -> Classifier -> Predicted Crop
    2. Farm Info + Predicted Crop -> Regressor -> Predicted Yield
    """
    # 1. Validate inputs
    validate_pipeline_inputs(
        N=N,
        P=P,
        K=K,
        temperature=temperature,
        humidity=humidity,
        ph=ph,
        rainfall=rainfall,
        crop_year=crop_year,
        season=season,
        state=state,
        area=area,
        annual_rainfall=annual_rainfall,
        fertilizer=fertilizer,
        pesticide=pesticide,
    )

    # 2. Stage 1: Classification Prediction
    classifier = load_classifier()
    clf_input = pd.DataFrame([{
        "N": float(N),
        "P": float(P),
        "K": float(K),
        "temperature": float(temperature),
        "humidity": float(humidity),
        "ph": float(ph),
        "rainfall": float(rainfall),
    }])

    predicted_crop = classifier.predict(clf_input)[0]
    logger.info("Stage 1 Recommended Crop: %s", predicted_crop)

    # 3. Stage 2: Yield Regression Prediction
    regressor = load_regressor()
    reg_input = pd.DataFrame([{
        "Crop": str(predicted_crop),
        "Crop_Year": int(crop_year),
        "Season": str(season),
        "State": str(state),
        "Area": float(area),
        "Annual_Rainfall": float(annual_rainfall),
        "Fertilizer": float(fertilizer),
        "Pesticide": float(pesticide),
        "Predicted_Crop": str(predicted_crop),
    }])

    predicted_yield = regressor.predict(reg_input)[0]
    # Ensure yield is non-negative
    predicted_yield_val = max(0.0, float(predicted_yield))
    logger.info("Stage 2 Predicted Yield: %.4f", predicted_yield_val)

    return {
        "predicted_crop": str(predicted_crop),
        "predicted_yield": round(predicted_yield_val, 4),
        "yield_unit": "dataset_unit",
    }


if __name__ == "__main__":
    # Test example execution
    res = predict_crop_and_yield(
        N=90,
        P=42,
        K=43,
        temperature=25.0,
        humidity=80.0,
        ph=6.5,
        rainfall=200.0,
        crop_year=2026,
        season="Kharif",
        state="Bihar",
        area=1000,
        annual_rainfall=1200,
        fertilizer=50000,
        pesticide=500,
    )
    print("Test Prediction Output:", res)

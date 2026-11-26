"""
Backend Service Layer for SmartCrop AI Predictions.
"""

import logging
from fastapi import HTTPException, status
from backend.schemas import PredictionRequest, PredictionResponse
from src.pipeline.predict import predict_crop_and_yield

logger = logging.getLogger(__name__)


def run_prediction_service(request: PredictionRequest) -> PredictionResponse:
    """
    Execute chained crop recommendation & yield prediction service.
    
    Translates schema input into pipeline execution, catches domain/runtime errors,
    and returns sanitized API responses.
    """
    try:
        result = predict_crop_and_yield(
            N=request.N,
            P=request.P,
            K=request.K,
            temperature=request.temperature,
            humidity=request.humidity,
            ph=request.ph,
            rainfall=request.rainfall,
            crop_year=request.crop_year,
            season=request.season,
            state=request.state,
            area=request.area,
            annual_rainfall=request.annual_rainfall,
            fertilizer=request.fertilizer,
            pesticide=request.pesticide,
        )

        return PredictionResponse(
            predicted_crop=result["predicted_crop"],
            predicted_yield=result["predicted_yield"],
        )

    except FileNotFoundError as fnf_err:
        logger.error("Model artifact missing: %s", fnf_err)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML models are not loaded or artifact files are missing.",
        )
    except ValueError as val_err:
        logger.warning("Invalid prediction input: %s", val_err)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        )
    except Exception as err:
        logger.error("Unexpected error during pipeline execution: %s", err, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing the prediction request.",
        )

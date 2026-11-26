"""
Pydantic Schemas for FastAPI Request and Response Validation.
"""

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Input payload for crop recommendation and yield prediction."""
    N: float = Field(..., ge=0, description="Nitrogen content in soil (kg/ha)")
    P: float = Field(..., ge=0, description="Phosphorus content in soil (kg/ha)")
    K: float = Field(..., ge=0, description="Potassium content in soil (kg/ha)")
    temperature: float = Field(..., ge=-10.0, le=60.0, description="Temperature in Celsius")
    humidity: float = Field(..., ge=0.0, le=100.0, description="Relative humidity (%)")
    ph: float = Field(..., ge=0.0, le=14.0, description="Soil pH level (0-14)")
    rainfall: float = Field(..., ge=0.0, description="Rainfall in mm")
    crop_year: int = Field(..., ge=1900, le=2100, description="Crop Year")
    season: str = Field(..., min_length=1, description="Cropping Season (e.g., Kharif, Rabi, Whole Year)")
    state: str = Field(..., min_length=1, description="State Name")
    area: float = Field(..., gt=0.0, description="Farm area in hectares")
    annual_rainfall: float = Field(..., ge=0.0, description="Annual rainfall in mm")
    fertilizer: float = Field(..., ge=0.0, description="Fertilizer amount used in kg")
    pesticide: float = Field(..., ge=0.0, description="Pesticide amount used in kg")

    model_config = {
        "json_schema_extra": {
            "example": {
                "N": 90.0,
                "P": 42.0,
                "K": 43.0,
                "temperature": 25.0,
                "humidity": 80.0,
                "ph": 6.5,
                "rainfall": 200.0,
                "crop_year": 2026,
                "season": "Kharif",
                "state": "Bihar",
                "area": 1000.0,
                "annual_rainfall": 1200.0,
                "fertilizer": 50000.0,
                "pesticide": 500.0,
            }
        }
    }


class PredictionResponse(BaseModel):
    """Output payload for crop recommendation and yield prediction."""
    predicted_crop: str = Field(..., description="Recommended crop label")
    predicted_yield: float = Field(..., description="Predicted yield value")


class HealthResponse(BaseModel):
    """Health check endpoint response schema."""
    status: str = Field("healthy", description="Service health status")

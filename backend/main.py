"""
FastAPI Main Application Entrypoint for SmartCrop AI.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import PredictionRequest, PredictionResponse, HealthResponse
from backend.services.prediction_service import run_prediction_service

app = FastAPI(
    title="SmartCrop AI — Crop Recommendation & Yield Prediction API",
    description=(
        "Production-quality end-to-end Machine Learning API combining Stage 1 Crop Recommendation "
        "and Stage 2 Yield Prediction in a chained pipeline."
    ),
    version="1.0.0",
)

# Enable CORS for frontend (React + Vite) interaction
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "*",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """Return health status of the service."""
    return HealthResponse(status="healthy")


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(request: PredictionRequest) -> PredictionResponse:
    """
    Predict recommended crop based on soil/weather conditions,
    and chained yield prediction based on farm features.
    """
    return run_prediction_service(request)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8001, reload=True)

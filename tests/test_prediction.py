"""
Unit tests for end-to-end chained prediction pipeline and FastAPI endpoints.
"""

from fastapi.testclient import TestClient
from backend.main import app
from src.pipeline.predict import predict_crop_and_yield

client = TestClient(app)


def test_end_to_end_predict_pipeline():
    result = predict_crop_and_yield(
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

    assert "predicted_crop" in result
    assert "predicted_yield" in result
    assert isinstance(result["predicted_crop"], str)
    assert isinstance(result["predicted_yield"], (int, float))
    assert result["predicted_yield"] >= 0.0


def test_api_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_api_predict_endpoint_success():
    payload = {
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

    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert "predicted_crop" in data
    assert "predicted_yield" in data
    assert isinstance(data["predicted_crop"], str)
    assert isinstance(data["predicted_yield"], (int, float))


def test_api_predict_endpoint_invalid_input():
    # Negative N value should trigger validation error (HTTP 422)
    payload = {
        "N": -10.0,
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

    response = client.post("/predict", json=payload)
    assert response.status_code == 422

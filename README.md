# SmartCrop AI — Crop Recommendation & Yield Prediction System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-teal.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/Frontend-React%20%2B%20Vite-61dafb.svg)](https://react.dev/)

SmartCrop AI is a production-grade, full-stack Machine Learning system that implements a **two-stage chained ML pipeline**. It first recommends the optimal crop based on soil nutrients and weather conditions, and then chains the predicted crop into a yield regression model to estimate crop yield based on farm management parameters.

---

## 📌 Problem Statement

Precision agriculture requires two key decisions:
1. **Which crop to plant?** (Based on soil nutrients N, P, K, pH, temperature, humidity, and rainfall)
2. **What yield to expect?** (Based on farm size, state, season, fertilizer, pesticide usage, and annual rainfall)

SmartCrop AI links these two tasks in a single seamless pipeline:

```text
React Frontend (Vite)
        ↓
HTTP POST /predict
        ↓
FastAPI Backend (Port 8001)
        ↓
Soil + Weather Inputs -> Stage 1 Crop Classifier (Random Forest) -> Predicted Crop
        ↓
Pass Predicted_Crop + Farm Inputs -> Stage 2 Yield Regressor (Gradient Boosting) -> Estimated Yield
        ↓
FastAPI JSON Response -> React Result Dashboard
```

---

## 📁 Project Structure

```text
SmartCrop AI/
│
├── frontend/                   # Modern React + Vite Web Frontend
│   ├── src/
│   │   ├── components/         # Navbar, Hero, Form, Result, HowItWorks, About, Footer
│   │   ├── services/           # Centralized API service (api.js)
│   │   ├── App.jsx             # Main React application layout
│   │   ├── main.jsx            # React root entrypoint
│   │   └── index.css           # Custom modern agricultural CSS design
│   ├── .env.example            # Environment template for frontend API URL
│   ├── index.html              # HTML shell
│   ├── package.json            # React & Vite dependencies
│   └── vite.config.js          # Vite build configuration
│
├── backend/                    # FastAPI Backend Application
│   ├── __init__.py
│   ├── main.py                 # FastAPI application & CORS configuration
│   ├── schemas.py              # Pydantic request & response schemas
│   └── services/
│       └── prediction_service.py # Service wrapper for ML pipeline
│
├── src/                        # Machine Learning Source Package
│   ├── data/
│   │   ├── crop_mapping.py     # Centralized crop name mapping & text normalization
│   │   └── preprocess.py       # Data preprocessing & common crop intersection logic
│   ├── models/
│   │   ├── train_classifier.py # Stage 1 classification training & evaluation
│   │   └── train_regressor.py  # Stage 2 yield regression training & tuning
│   └── pipeline/
│       └── predict.py          # Chained end-to-end inference engine
│
├── artifacts/                  # Serialized ML Models & Metrics
│   ├── crop_classifier.pkl     # Trained Stage 1 Classifier Pipeline
│   ├── yield_regressor.pkl     # Trained Stage 2 Regressor Pipeline
│   ├── common_crops.json       # 12 common crops intersection list
│   ├── classifier_metrics.json # Empirical classification benchmark metrics
│   └── regressor_metrics.json  # Empirical regression benchmark metrics
│
├── data/                       # Datasets
│   ├── Crop_recommendation.csv # Soil & weather dataset (2,200 rows)
│   └── crop_yield.csv          # Merged yield dataset (19,689 rows)
│
├── notebooks/                  # EDA & Modeling Jupyter Notebooks
│   ├── 01_crop_recommendation_eda.ipynb
│   ├── 02_crop_classification.ipynb
│   └── 03_yield_prediction.ipynb
│
├── tests/                      # Pytest Unit & Integration Test Suite
│   ├── test_mapping.py
│   ├── test_classifier.py
│   └── test_prediction.py
│
├── requirements.txt            # Python Backend & ML dependencies
└── README.md                   # System documentation
```

---

## 🔀 Centralized Crop Name Mapping

The recommendation and yield datasets use different crop naming conventions (e.g., `mungbean` vs `Moong(Green Gram)`). SmartCrop AI includes a centralized mapping module (`src/data/crop_mapping.py`) enforcing string normalization:

```python
CROP_MAPPING = {
    "rice": "Rice",
    "maize": "Maize",
    "banana": "Banana",
    "coconut": "Coconut",
    "cotton": "Cotton(lint)",
    "jute": "Jute",
    "mungbean": "Moong(Green Gram)",
    "pigeonpeas": "Arhar/Tur",
    "blackgram": "Urad",
    "mothbeans": "Moth",
    "lentil": "Masoor",
    "chickpea": "Gram",
}
```

### Intersection Summary
- **Recommendation dataset crops**: 22
- **Yield dataset crops**: 55
- **Common crops (12)**: `Arhar/Tur`, `Banana`, `Coconut`, `Cotton(lint)`, `Gram`, `Jute`, `Maize`, `Masoor`, `Moong(Green Gram)`, `Moth`, `Rice`, `Urad`

---

## 📊 Empirical Model Benchmark Results

### Stage 1: Crop Classification Models

Models were evaluated on a 20% stratified test set (240 samples):

| Model | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest (Selected)** | **0.9958** | **0.9960** | **0.9958** | **0.9958** |
| **SVM** | 0.9917 | 0.9921 | 0.9917 | 0.9917 |
| **Decision Tree** | 0.9875 | 0.9881 | 0.9875 | 0.9875 |
| **Logistic Regression** | 0.9750 | 0.9757 | 0.9750 | 0.9750 |
| **KNN** | 0.9500 | 0.9515 | 0.9500 | 0.9500 |

### Stage 2: Yield Regression Models

Models were evaluated on a 20% test set (1,231 samples of common crops):

| Model | $R^2$ Score | MAE | RMSE |
| :--- | :---: | :---: | :---: |
| **Gradient Boosting (Selected)** | **0.9669** | **39.7029** | **321.8661** |
| **Extra Trees** | 0.9598 | 33.9601 | 355.0518 |
| **Random Forest** | 0.9365 | 45.0765 | 445.9401 |
| **Ridge Regression** | 0.7970 | 205.7649 | 797.5227 |
| **Linear Regression** | 0.7969 | 206.0247 | 797.7610 |

---

## 🚀 How to Run the Project

### 1. Backend Setup & Startup
```bash
# Navigate to project root
cd "SmartCrop AI"

# Install backend dependencies
pip install -r requirements.txt

# Start FastAPI backend server on port 8001
python -m uvicorn backend.main:app --reload --port 8001
```

- **Swagger Documentation**: `http://127.0.0.1:8001/docs`
- **Health Check**: `GET http://127.0.0.1:8001/health`
- **Prediction Endpoint**: `POST http://127.0.0.1:8001/predict`

### 2. React Frontend Setup & Startup
```bash
# In a new terminal window, navigate to frontend directory
cd "SmartCrop AI/frontend"

# Install Node dependencies
npm install

# Start Vite development server
npm run dev
```

- **Frontend Application URL**: `http://localhost:5173`

---

## 📡 API Reference

### Health Check Endpoint
`GET /health`

**Response:**
```json
{
  "status": "healthy"
}
```

### Prediction Endpoint
`POST /predict`

**Request Payload:**
```json
{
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
  "pesticide": 500.0
}
```

**Response:**
```json
{
  "predicted_crop": "Jute",
  "predicted_yield": 5.2395
}
```

---

## 🧪 Testing

Run the automated Pytest unit and integration test suite:
```bash
python -m pytest -v
```

---

## 🛠 Tech Stack
- **Frontend Framework**: React 18, Vite, Lucide React
- **Backend Framework**: FastAPI, Uvicorn, Pydantic
- **Machine Learning**: Scikit-learn, Joblib
- **Data Engineering**: Pandas, NumPy
- **Testing**: Pytest, TestClient

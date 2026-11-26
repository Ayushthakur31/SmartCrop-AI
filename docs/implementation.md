# Technical Implementation Guide
## SmartCrop AI — Crop Recommendation & Yield Prediction System

---

## 1. Architectural & Implementation Feature Matrix

The following table details the implementation status of all major application modules across the SmartCrop AI system:

| Feature / Module | Scope / Component | Implementation Status | Implementation Details / File References |
| :--- | :--- | :--- | :--- |
| **Stage 1 Crop Recommendation** | ML Classifier | **Fully Implemented** | `src/models/train_classifier.py`<br/>Random Forest algorithm achieving 99.58% test accuracy. |
| **Stage 2 Crop Yield Prediction** | ML Regressor | **Fully Implemented** | `src/models/train_regressor.py`<br/>Gradient Boosting Regressor achieving $R^2 = 0.9669$. |
| **Target Leakage Safeguard** | Feature Engineering | **Fully Implemented** | `USE_PRODUCTION_FEATURE = False` hardcoded in `train_regressor.py`. |
| **Nomenclature Mapping** | Data Processing | **Fully Implemented** | `src/data/crop_mapping.py`<br/>Resolves vocabulary mismatch between recommendation & yield sets. |
| **Cascaded Inference Engine** | ML Pipeline | **Fully Implemented** | `src/pipeline/predict.py`<br/>Sequences Stage 1 output into Stage 2 regression matrix. |
| **REST API Server** | FastAPI Backend | **Fully Implemented** | `backend/main.py`, `backend/schemas.py`<br/>Asynchronous endpoints with CORS & Pydantic validation. |
| **Decoupled User Interface** | React + Vite UI | **Fully Implemented** | `frontend/src/App.jsx`<br/>Modular components utilizing native Fetch API client (`api.js`). |
| **Automated Test Suite** | Testing & QA | **Fully Implemented** | `tests/test_mapping.py`, `tests/test_classifier.py`, `tests/test_prediction.py`. |
| **Legacy Streamlit Dashboard** | UI Prototype | **Archived / Legacy** | Preserved in legacy commits; fully migrated to React + Vite frontend. |
| **Spatial Database Integration** | PostGIS / PostgreSQL | **Planned / Roadmap** | Targeted for future persistence of geospatial field coordinates. |

---

## 2. Actual Repository Directory Tree & File Inventory

```
SmartCrop AI/
├── Crop_recommendation.csv           # Raw dataset for Stage 1 recommendation (2,200 rows)
├── requirements.txt                  # Python dependency manifest
├── artifacts/                        # Persisted model binaries & JSON metric logs
│   ├── classifier_metrics.json       # Candidate classifier performance metrics
│   ├── common_crops.json             # Array of 12 common crops across datasets
│   ├── crop_classifier.pkl           # Persisted Stage 1 Random Forest model binary
│   ├── regressor_metrics.json        # Candidate regressor performance metrics
│   └── yield_regressor.pkl           # Persisted Stage 2 Gradient Boosting pipeline binary
├── backend/                          # FastAPI REST API Backend
│   ├── main.py                       # FastAPI application setup, CORS, and endpoint routes
│   ├── schemas.py                    # Pydantic input and output request schemas
│   └── services/
│       └── prediction_service.py     # Service logic connecting routes to ML inference engine
├── data/
│   └── crop_yield.csv                # Raw dataset for Stage 2 yield prediction (19,689 rows)
├── docs/                             # Technical documentation repository
├── frontend/                         # React 18 + Vite Frontend Application
│   ├── package.json                  # Node.js dependencies and script definitions
│   ├── vite.config.js                # Vite build and dev-server configuration
│   └── src/
│       ├── App.jsx                   # Main layout container and state management
│       ├── main.jsx                  # React DOM entry point
│       ├── components/
│       │   ├── PredictionForm.jsx    # Unified input form component
│       │   └── PredictionResult.jsx  # Card visualization component for prediction outputs
│       └── services/
│           └── api.js                # HTTP client wrapper using native Fetch API
├── src/                              # Core Machine Learning Python Source Code
│   ├── data/
│   │   ├── crop_mapping.py           # Crop nomenclature normalization dictionary & helper functions
│   │   └── preprocess.py             # Data loading and feature extraction routines
│   ├── models/
│   │   ├── train_classifier.py       # Stage 1 classification model training & evaluation script
│   │   └── train_regressor.py        # Stage 2 yield regression model training & evaluation script
│   └── pipeline/
│       └── predict.py                # Cascaded inference pipeline execution logic
└── tests/                            # Automated Pytest Suite
    ├── test_classifier.py            # Unit tests for Stage 1 model persistence & scoring
    ├── test_mapping.py               # Unit tests for crop name normalization
    └── test_prediction.py            # Integration tests for end-to-end cascaded inference
```

---

## 3. Environment Setup & Dependency Installation Guide

### 3.1 Python Backend Environment Setup (Windows PowerShell)
```powershell
# 1. Navigate to project root directory
cd "C:\Users\ayush\OneDrive\Desktop\SmartCrop AI"

# 2. Create Python virtual environment
python -m venv venv

# 3. Activate virtual environment
.\venv\Scripts\Activate.ps1

# 4. Upgrade pip package installer
python -m pip install --upgrade pip

# 5. Install required Python packages
pip install -r requirements.txt
```

### 3.2 Python Backend Environment Setup (Linux / macOS Bash)
```bash
# 1. Navigate to project root directory
cd /path/to/SmartCrop-AI

# 2. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install required Python packages
pip install --upgrade pip
pip install -r requirements.txt
```

### 3.3 Node.js Frontend Environment Setup
```bash
# 1. Navigate to frontend directory
cd frontend

# 2. Install Node modules
npm install

# 3. Start Vite development server (runs on http://localhost:5173)
npm run dev
```

---

## 4. Data Ingestion, Preprocessing, & Crop Mapping Logic

### 4.1 Recommendation Dataset Preprocessing (`src/data/preprocess.py`)
The dataset `Crop_recommendation.csv` contains 2,200 observations across 8 attributes:
- **Numerical Features:** $N$ (Nitrogen), $P$ (Phosphorus), $K$ (Potassium), `temperature`, `humidity`, `ph`, `rainfall`.
- **Target Label:** `label` (22 unique crop types).

`preprocess.py` implements dataset loading and feature-target splitting:
```python
import pandas as pd

def load_recommendation_data(file_path: str = "Crop_recommendation.csv"):
    df = pd.read_csv(file_path)
    X = df.drop(columns=["label"])
    y = df["label"].str.strip().str.lower()
    return X, y
```

### 4.2 Nomenclature Normalization Engine (`src/data/crop_mapping.py`)
To bridge the vocabulary gap between the 22 recommendation crop labels (lowercase/informal) and the 55 yield dataset crop names (capitalized/formal), `crop_mapping.py` defines an explicit translation map `CROP_MAPPING`:

```python
CROP_MAPPING = {
    "rice": "Rice",
    "maize": "Maize",
    "chickpea": "Gram",
    "kidneybeans": "Arhar/Tur",
    "pigeonpeas": "Arhar/Tur",
    "mothbeans": "Moth",
    "mungbean": "Moong(Green Gram)",
    "blackgram": "Urad",
    "lentil": "Masoor",
    "pomegranate": "Other",
    "banana": "Banana",
    "mango": "Other",
    "grapes": "Other",
    "watermelon": "Other",
    "muskmelon": "Other",
    "apple": "Other",
    "orange": "Other",
    "papaya": "Other",
    "coconut": "Coconut",
    "cotton": "Cotton(lint)",
    "jute": "Jute",
    "coffee": "Other"
}

def get_yield_crop_name(recommendation_crop: str) -> str:
    crop_lower = str(recommendation_crop).strip().lower()
    return CROP_MAPPING.get(crop_lower, crop_lower.capitalize())
```

---

## 5. Stage 1: Crop Recommendation Classifier

### 5.1 Training Script & Model Selection (`src/models/train_classifier.py`)
The classifier script evaluates five machine learning algorithms using an 80/20 stratified train-test split (`test_size=0.2, random_state=42`):

```python
# Model initialization parameters in train_classifier.py
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "SVM": SVC(kernel='rbf', probability=True, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}
```

### 5.2 Empirical Classifier Evaluation Results
Evaluated metrics captured directly from `artifacts/classifier_metrics.json`:

| Model Algorithm | Test Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Random Forest** | **0.995833** | **0.996024** | **0.995833** | **0.995844** | **Selected Model** |
| **SVM** | 0.991667 | 0.992014 | 0.991667 | 0.991730 | Candidate |
| **Decision Tree** | 0.987500 | 0.988194 | 0.987500 | 0.987541 | Candidate |
| **Logistic Regression** | 0.975000 | 0.976389 | 0.975000 | 0.975027 | Candidate |
| **KNN** | 0.950000 | 0.952083 | 0.950000 | 0.949725 | Candidate |

**Model Artifact Persistence:** The winning Random Forest model binary is serialized and saved to `artifacts/crop_classifier.pkl` using Joblib.

---

## 6. Stage 2: Yield Prediction Regressor

### 6.1 Target Leakage Prevention & Feature Matrix (`src/models/train_regressor.py`)
The dataset `data/crop_yield.csv` contains 19,689 records. The primary target variable is `Yield` (quintals/hectare).

> [!CRITICAL]
> **Target Leakage Safeguard:** In `train_regressor.py`, the configuration parameter `USE_PRODUCTION_FEATURE` is set to `False`. Including `Production` would lead to severe target leakage ($\text{Yield} = \text{Production} / \text{Area}$), creating a false high $R^2$ that degrades real-world inference where `Production` is unknown prior to harvest.

#### Feature Matrix Breakdown:
- **Numerical Features:** `Crop_Year`, `Area`, `Annual_Rainfall`, `Fertilizer`, `Pesticide`.
- **Categorical Features:** `Crop`, `Season`, `State`, `Predicted_Crop`.
- **Target Variable:** `Yield`.

```python
# Pipeline assembly in train_regressor.py
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_features)
    ]
)

model_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, random_state=42))
])
```

### 6.2 Empirical Regressor Evaluation Results
Evaluated metrics captured directly from `artifacts/regressor_metrics.json`:

| Model Algorithm | $R^2$ Score | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Gradient Boosting (Raw)** | **0.966943** | **39.702877** | **321.866100** | **Selected Model** |
| **Extra Trees Regressor** | 0.959828 | 43.125191 | 354.767576 | Candidate |
| **Gradient Boosting (Tuned)** | 0.952336 | 38.644026 | 386.769733 | Candidate |
| **Random Forest Regressor** | 0.936528 | 54.120935 | 445.698031 | Candidate |
| **Ridge Regression** | 0.797036 | 164.717015 | 798.156641 | Baseline |
| **Linear Regression** | 0.796879 | 164.914283 | 798.465051 | Baseline |

---

## 7. Training vs Inference Pipeline Integration & `Predicted_Crop` Proxy

A central architectural pattern in SmartCrop AI is the integration of `Predicted_Crop` into Stage 2.

```
+-----------------------------------------------------------------------------------+
| TRAINING TIME PROXY INGESTION                                                     |
| During training (train_regressor.py), Stage 1 predictions are unavailable for     |
| historical yield records. The pipeline creates a proxy column:                   |
|                                                                                   |
|     df['Predicted_Crop'] = df['Crop']                                             |
|                                                                                   |
| This forces the OneHotEncoder to construct feature weights for Predicted_Crop.    |
+-----------------------------------------------------------------------------------+
                                         │
                                         ▼
+-----------------------------------------------------------------------------------+
| INFERENCE TIME CASCADED SUBSTITUTION                                              |
| At runtime (src/pipeline/predict.py):                                             |
| 1. Stage 1 outputs raw recommendation (e.g., "mungbean").                         |
| 2. Crop mapping converts it to yield vocabulary ("Moong(Green Gram)").            |
| 3. Pipeline assigns this string dynamically to the input DataFrame:              |
|                                                                                   |
|     input_df['Predicted_Crop'] = mapped_crop_name                                 |
|     input_df['Crop'] = mapped_crop_name                                           |
|                                                                                   |
| 4. Stage 2 regressor pipeline evaluates the full composite feature vector.        |
+-----------------------------------------------------------------------------------+
```

---

## 8. Prediction Inference Pipeline Logic

### 8.1 Code Breakdown (`src/pipeline/predict.py`)
```python
import os
import joblib
import pandas as pd
from src.data.crop_mapping import get_yield_crop_name

MODEL_DIR = os.path.join(os.path.dirname(__file__), "../../artifacts")
CLASSIFIER_PATH = os.path.join(MODEL_DIR, "crop_classifier.pkl")
REGRESSOR_PATH = os.path.join(MODEL_DIR, "yield_regressor.pkl")

class PredictPipeline:
    def __init__(self):
        self.classifier = joblib.load(CLASSIFIER_PATH)
        self.regressor = joblib.load(REGRESSOR_PATH)

    def predict_all(self, input_data: dict) -> dict:
        # 1. Extract Stage 1 classification features
        clf_features = [[
            input_data["N"], input_data["P"], input_data["K"],
            input_data["temperature"], input_data["humidity"],
            input_data["ph"], input_data["rainfall"]
        ]]
        
        # 2. Stage 1 Prediction
        raw_crop = self.classifier.predict(clf_features)[0]
        
        # 3. Map crop name to yield vocabulary
        mapped_crop = get_yield_crop_name(raw_crop)
        
        # 4. Construct Stage 2 regression input DataFrame
        reg_data = pd.DataFrame([{
            "Crop_Year": input_data.get("Crop_Year", 2024),
            "Area": input_data["Area"],
            "Annual_Rainfall": input_data["Annual_Rainfall"],
            "Fertilizer": input_data["Fertilizer"],
            "Pesticide": input_data["Pesticide"],
            "State": input_data["State"],
            "Season": input_data["Season"],
            "Crop": mapped_crop,
            "Predicted_Crop": mapped_crop
        }])
        
        # 5. Stage 2 Prediction
        predicted_yield = float(self.regressor.predict(reg_data)[0])
        
        return {
            "recommended_crop": raw_crop,
            "mapped_crop": mapped_crop,
            "predicted_yield": round(predicted_yield, 2),
            "yield_unit": "quintals per hectare"
        }
```

---

## 9. FastAPI Web Server & Pydantic Validation

### 9.1 Data Schemas (`backend/schemas.py`)
```python
from pydantic import BaseModel, Field

class PredictionRequest(BaseModel):
    N: float = Field(..., example=90.0, description="Nitrogen content in soil (mg/kg)")
    P: float = Field(..., example=42.0, description="Phosphorus content in soil (mg/kg)")
    K: float = Field(..., example=43.0, description="Potassium content in soil (mg/kg)")
    temperature: float = Field(..., example=20.87, description="Temperature in Celsius")
    humidity: float = Field(..., example=82.00, description="Relative humidity (%)")
    ph: float = Field(..., example=6.50, description="Soil pH value")
    rainfall: float = Field(..., example=202.93, description="Rainfall in mm")
    State: str = Field(..., example="Punjab", description="State name")
    Season: str = Field(..., example="Kharif", description="Agricultural season")
    Crop_Year: int = Field(2024, example=2024, description="Target crop year")
    Area: float = Field(..., example=10.0, description="Field area in hectares")
    Annual_Rainfall: float = Field(..., example=1000.0, description="Annual regional rainfall (mm)")
    Fertilizer: float = Field(..., example=1200.0, description="Total fertilizer used (kg)")
    Pesticide: float = Field(..., example=30.0, description="Total pesticide used (kg)")

class PredictionResponse(BaseModel):
    status: str
    recommended_crop: str
    mapped_crop: str
    predicted_yield: float
    yield_unit: str
```

### 9.2 API Routes (`backend/main.py`)
```python
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from backend.schemas import PredictionRequest, PredictionResponse
from backend.services.prediction_service import predict_crop_and_yield

app = FastAPI(title="SmartCrop AI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health_check():
    return {"status": "ok", "version": "1.0.0"}

@app.post("/predict", response_model=PredictionResponse)
def handle_prediction(payload: PredictionRequest):
    try:
        result = predict_crop_and_yield(payload.dict())
        return PredictionResponse(status="success", **result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

---

## 10. React + Vite Frontend Implementation

### 10.1 API Service Client (`frontend/src/services/api.js`)
```javascript
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8001";

export async function fetchPrediction(formData) {
  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(formData),
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || `Server error: ${response.status}`);
  }

  return response.json();
}
```

### 10.2 Main Container (`frontend/src/App.jsx`)
```jsx
import React, { useState } from 'react';
import PredictionForm from './components/PredictionForm';
import PredictionResult from './components/PredictionResult';
import { fetchPrediction } from './services/api';

function App() {
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleSubmit = async (formData) => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchPrediction(formData);
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-container">
      <header className="header">
        <h1>SmartCrop AI System</h1>
        <p>Precision Crop Recommendation & Yield Prediction</p>
      </header>
      <main className="content">
        <PredictionForm onSubmit={handleSubmit} isLoading={loading} />
        {error && <div className="error-banner">{error}</div>}
        {result && <PredictionResult data={result} />}
      </main>
    </div>
  );
}

export default App;
```

---

## 11. Environment Configuration & Settings

- **Backend Configuration:** Runs on default host `127.0.0.1` and port `8001`. Executed via Uvicorn runner:
  ```bash
  uvicorn backend.main:app --host 127.0.0.1 --port 8001 --reload
  ```
- **Frontend Configuration:** Driven by `.env` file in `frontend/`:
  ```env
  VITE_API_BASE_URL=http://127.0.0.1:8001
  ```

---

## 12. Automated Testing Suite & Verification

The system includes automated tests under the `tests/` directory:

1. `tests/test_mapping.py`: Validates crop name normalization logic.
2. `tests/test_classifier.py`: Validates Stage 1 model loading and prediction accuracy boundaries.
3. `tests/test_prediction.py`: End-to-end integration test verifying full cascaded inference flow.

### Test Execution Command:
```powershell
# Run entire test suite via Pytest
pytest -v tests/
```

---

## 13. Operational Troubleshooting Guide

### 13.1 Issue: Port Conflict on Port 8001
- **Symptom:** `OSError: [Errno 10048] error while attempting to bind on address ('127.0.0.1', 8001)`.
- **Resolution:** Kill existing process on port 8001 or start Uvicorn on an alternate port:
  ```powershell
  uvicorn backend.main:app --port 8002 --reload
  ```

### 13.2 Issue: `FileNotFoundError` for Model Artifacts
- **Symptom:** `FileNotFoundError: No such file or directory: ... artifacts/crop_classifier.pkl`.
- **Resolution:** Execute training scripts from project root to regenerate artifacts:
  ```powershell
  python src/models/train_classifier.py
  python src/models/train_regressor.py
  ```

### 13.3 Issue: CORS Policy Blocking Frontend Requests
- **Symptom:** `Access to fetch at 'http://127.0.0.1:8001/predict' from origin 'http://localhost:5173' has been blocked by CORS policy`.
- **Resolution:** Verify `CORSMiddleware` in `backend/main.py` contains `"http://localhost:5173"`.

---

## 14. End-to-End Example Payload & Response Walkthrough

### Example Request (`POST /predict`):
```json
{
  "N": 90.0,
  "P": 42.0,
  "K": 43.0,
  "temperature": 20.87,
  "humidity": 82.0,
  "ph": 6.5,
  "rainfall": 202.93,
  "State": "Punjab",
  "Season": "Kharif",
  "Crop_Year": 2024,
  "Area": 10.0,
  "Annual_Rainfall": 1000.0,
  "Fertilizer": 1200.0,
  "Pesticide": 30.0
}
```

### Example Response (`HTTP 200 OK`):
```json
{
  "status": "success",
  "recommended_crop": "rice",
  "mapped_crop": "Rice",
  "predicted_yield": 35.42,
  "yield_unit": "quintals per hectare"
}
```

---

## 15. Technical Debt, Refactoring Roadmap, & Future Improvements

1. **Dataset Unification:** Standardize taxonomies across training datasets to expand the common crop subset beyond 12 crops.
2. **Containerization:** Author a multi-stage `Dockerfile` and `docker-compose.yml` orchestrating FastAPI and Vite services.
3. **Model Monitoring & Concept Drift:** Integrate Evidently AI to monitor feature drift and model degradation over time.

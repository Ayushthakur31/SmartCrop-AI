# System Architecture Documentation
## SmartCrop AI — Crop Recommendation & Yield Prediction System

---

## 1. Executive Summary & System Overview

**SmartCrop AI** is an end-to-end, multi-stage machine learning system engineered to assist precision agriculture decision-making. The system integrates two core agricultural analytics tasks into a unified, cascaded inference pipeline:

1. **Crop Recommendation (Stage 1 Classification):** Recommends the optimal crop to cultivate based on environmental parameters ($N$, $P$, $K$, temperature, humidity, pH, and rainfall).
2. **Crop Yield Prediction (Stage 2 Regression):** Predicts the expected agricultural yield (in quintals/tons per hectare) for the recommended or selected crop, given spatial, temporal, and management inputs (State, Season, Crop Year, Area, Annual Rainfall, Fertilizer, Pesticide).

The overall application architecture connects a modern single-page frontend application (**React 18 + Vite**) with a high-performance asynchronous REST API backend (**FastAPI + Pydantic**), backed by serialized **Scikit-learn** model pipelines persisted with **Joblib**.

```
+-----------------------------------------------------------------------------------+
|                                 SmartCrop AI System                               |
|                                                                                   |
|  [ React 18 + Vite UI ]  <--- HTTP / JSON --->  [ FastAPI + Pydantic REST Server ]|
|                                                                |                  |
|                                                     [ Cascaded Inference Engine ] |
|                                                                |                  |
|                                           +--------------------+------------------+
|                                           |                                       |
|                                           v                                       v
|                             [ Stage 1: Crop Classifier ]      [ Stage 2: Yield Regressor ]
|                             (Random Forest: Acc 99.58%)       (Gradient Boosting: R² 0.9669)
+-----------------------------------------------------------------------------------+
```

---

## 2. Functional & Non-Functional System Requirements

### 2.1 Functional Requirements (FR)
- **FR-1: Soil & Climate Crop Recommendation:** The system must accept 7 environmental parameters (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`) and classify the optimal crop from 22 trained crop labels.
- **FR-2: Agricultural Yield Prediction:** The system must estimate crop yield (`Yield`) using 5 numerical inputs (`Crop_Year`, `Area`, `Annual_Rainfall`, `Fertilizer`, `Pesticide`) and 4 categorical variables (`Crop`, `Season`, `State`, `Predicted_Crop`).
- **FR-3: Cascaded Single-Click Inference:** The system must allow users to input joint environmental and management data in a single form, automatically passing the Stage 1 predicted crop as the `Predicted_Crop` context feature into the Stage 2 Yield Regressor.
- **FR-4: Crop Name Normalization & Cross-Dataset Mapping:** The backend must automatically resolve nomenclature differences between the 22 recommendation crops and the 55 yield dataset crops (e.g., mapping `mungbean` to `Moong(Green Gram)` and `cotton` to `Cotton(lint)`).
- **FR-5: System Health Monitoring:** The backend must provide a `/health` endpoint detailing service status, loaded model versions, and artifact availability.

### 2.2 Non-Functional Requirements (NFR)
- **NFR-1: Low Latency Inference:** Cascaded end-to-end inference (Stage 1 + Mapping + Stage 2) must execute within under 100 milliseconds on standard CPU hardware.
- **NFR-2: Target Leakage Elimination:** The yield prediction pipeline must operate independently of real-time `Production` figures (`USE_PRODUCTION_FEATURE = False`) to prevent mathematical target leakage ($\text{Yield} = \text{Production} / \text{Area}$).
- **NFR-3: Type Safety & Validation:** All incoming REST payloads must be validated at runtime using strict Pydantic schemas, returning structured 422 Unprocessable Entity errors upon invalid inputs.
- **NFR-4: Decoupled Single-Page Architecture:** The React frontend must be entirely decoupled from backend inference logic, communicating strictly over standard REST JSON payloads.

---

## 3. High-Level System Architecture

The following diagram illustrates the high-level system topology of SmartCrop AI, showing the boundaries between client, server, preprocessing logic, model artifacts, and datasets.

```mermaid
flowchart TD
    subgraph Client ["Client Layer (Browser)"]
        UI["React 18 + Vite SPA<br/>(frontend/src/App.jsx)"]
        Form["PredictionForm Component<br/>(Inputs: N, P, K, Climate, State, Area, etc.)"]
        View["PredictionResult Component<br/>(Displays Recommended Crop & Predicted Yield)"]
        UI --> Form
        Form --> View
    end

    subgraph API ["Backend API Layer (FastAPI)"]
        Router["FastAPI Application Router<br/>(backend/main.py)"]
        Schema["Pydantic Request & Response Schemas<br/>(backend/schemas.py)"]
        Service["Prediction Service Controller<br/>(backend/services/prediction_service.py)"]
        
        Router --> Schema
        Schema --> Service
    end

    subgraph Pipeline ["ML Inference Pipeline"]
        Predictor["Model Inference Engine<br/>(src/pipeline/predict.py)"]
        Mapper["Crop Name Mapping Engine<br/>(src/data/crop_mapping.py)"]
        
        Service --> Predictor
        Predictor --> Mapper
    end

    subgraph Artifacts ["Persisted Artifacts (artifacts/)"]
        ClassifierPKL["Crop Classifier Model<br/>(artifacts/crop_classifier.pkl)"]
        RegressorPKL["Yield Regressor Model<br/>(artifacts/yield_regressor.pkl)"]
        CommonCropsJSON["Common Crop List<br/>(artifacts/common_crops.json)"]
        
        Predictor --> ClassifierPKL
        Predictor --> RegressorPKL
        Mapper --> CommonCropsJSON
    end

    subgraph Data ["Offline Training Data"]
        DataCrop["Crop Recommendation CSV<br/>(Crop_recommendation.csv - 2,200 rows)"]
        DataYield["Crop Yield CSV<br/>(data/crop_yield.csv - 19,689 rows)"]
    end

    UI -- "POST /predict (JSON Payload)" --> Router
    Router -- "PredictionResponse (JSON)" --> UI
```

---

## 4. Layered Component Architecture

SmartCrop AI strictly adheres to a modular, multi-tier layered software architecture. Each layer maintains a single responsibility, isolating UI components from business logic, REST controllers, and low-level ML model scoring.

```
+-----------------------------------------------------------------------------------+
| 1. PRESENTATION LAYER (React 18 Single-Page Application)                          |
|    - App.jsx: Main container & state management                                  |
|    - PredictionForm.jsx: Controlled form controls with numerical/select inputs   |
|    - PredictionResult.jsx: Metric visualization cards & error alerts             |
|    - api.js: HTTP client abstraction using native Fetch API                       |
+-----------------------------------------------------------------------------------+
                                         |
                                  HTTP / REST JSON
                                         |
+-----------------------------------------------------------------------------------+
| 2. API & CONTROLLER LAYER (FastAPI Web Framework)                                |
|    - main.py: CORS middleware configuration, lifecycle startup events, routes      |
|    - schemas.py: Input validation (PredictionRequest) & Output format (Response)  |
+-----------------------------------------------------------------------------------+
                                         |
                                 Python Function Call
                                         |
+-----------------------------------------------------------------------------------+
| 3. SERVICE & BUSINESS LOGIC LAYER (FastAPI Service Layer)                         |
|    - prediction_service.py: Request unpacking, pipeline delegation, error mapping |
+-----------------------------------------------------------------------------------+
                                         |
                                Direct In-Memory Call
                                         |
+-----------------------------------------------------------------------------------+
| 4. ML INFERENCE PIPELINE LAYER (Scikit-Learn Execution Engine)                    |
|    - src/pipeline/predict.py: Cascaded prediction execution & feature assembly    |
|    - src/data/crop_mapping.py: Normalization & vocabulary translation dictionary   |
+-----------------------------------------------------------------------------------+
                                         |
                                 Joblib Binary Read
                                         |
+-----------------------------------------------------------------------------------+
| 5. ARTIFACT & STORAGE LAYER (File System Persistence)                              |
|    - artifacts/crop_classifier.pkl: Serialized Random Forest model                |
|    - artifacts/yield_regressor.pkl: Serialized OneHotEncoder + GradientBoosting   |
|    - artifacts/*.json: Performance evaluation metrics & common crop taxonomies   |
+-----------------------------------------------------------------------------------+
```

---

## 5. Machine Learning Pipeline Architecture

The system utilizes a **Two-Stage Cascaded Machine Learning Cascade Architecture**. Rather than treating crop recommendation and yield prediction as isolated problems, Stage 1 prediction outputs directly condition the feature matrix fed into Stage 2.

```
INPUT PARAMETERS
├── Stage 1 Features: N, P, K, temperature, humidity, ph, rainfall
└── Stage 2 Features: Crop_Year, Area, Annual_Rainfall, Fertilizer, Pesticide, State, Season, Crop

                                      │
                                      ▼
                        [ STAGE 1: CROP CLASSIFIER ]
                        (Random Forest Estimator)
                                      │
                                      │ Output: Raw Recommended Crop Name (e.g. "mungbean")
                                      ▼
                      [ CROP MAPPING & NORMALIZATION ]
                      (Lookup in CROP_MAPPING dictionary)
                                      │
                                      │ Mapped: Normalized Crop Name (e.g. "Moong(Green Gram)")
                                      ▼
                         [ FEATURE ASSEMBLY ENGINE ]
                         Combines:
                         - User State, Season, Year, Area, Rainfall, Fertilizer, Pesticide
                         - Direct Crop input (e.g., "Moong(Green Gram)")
                         - Mapped Predicted_Crop input ("Moong(Green Gram)")
                                      │
                                      ▼
                        [ STAGE 2: YIELD REGRESSOR ]
                        (OneHotEncoder + GradientBoosting)
                                      │
                                      ▼
                            FINAL SYSTEM OUTPUT
                  ├── Recommended Crop: "mungbean"
                  ├── Mapped Crop: "Moong(Green Gram)"
                  └── Predicted Yield: 12.45 Quintals/Hectare
```

---

## 6. Sequence Diagram for Cascaded Inference Flow

The detailed call chain and data exchange across frontend components, API handlers, inference modules, and serialized artifacts during a single prediction cycle is mapped below.

```mermaid
sequenceDiagram
    autonumber
    actor User as Agricultural User
    participant React as React SPA (PredictionForm)
    participant API as FastAPI Router (main.py)
    participant Schema as Pydantic Schema (schemas.py)
    participant Service as Service Layer (prediction_service.py)
    participant Pipeline as Predict Pipeline (predict.py)
    participant Mapping as Crop Mapping (crop_mapping.py)
    participant Model1 as Crop Classifier (.pkl)
    participant Model2 as Yield Regressor (.pkl)

    User->>React: Fills form & clicks "Predict Crop & Yield"
    React->>API: POST /predict (JSON Payload)
    API->>Schema: Validate PredictionRequest body
    alt Validation Fails
        Schema-->>API: Raising ValidationError
        API-->>React: HTTP 422 Unprocessable Entity
        React-->>User: Display Form Error Notice
    else Validation Succeeds
        Schema-->>API: Validated Pydantic Object
        API->>Service: predict_crop_and_yield(request)
        Service->>Pipeline: predict_all(input_dict)
        
        Note over Pipeline,Model1: Stage 1: Recommendation
        Pipeline->>Model1: predict([[N, P, K, temp, hum, ph, rain]])
        Model1-->>Pipeline: Raw Crop Label (e.g., "chickpea")
        
        Note over Pipeline,Mapping: Nomenclature Normalization
        Pipeline->>Mapping: get_yield_crop_name("chickpea")
        Mapping-->>Pipeline: Mapped Label ("Gram")
        
        Note over Pipeline,Model2: Stage 2: Yield Regression
        Pipeline->>Model2: predict(DataFrame with State, Season, Area, Gram, etc.)
        Model2-->>Pipeline: Yield Prediction (float value, e.g., 18.5)
        
        Pipeline-->>Service: Dict {recommended_crop, mapped_crop, predicted_yield}
        Service-->>API: PredictionResponse Pydantic Object
        API-->>React: HTTP 200 OK + JSON Response Body
        React-->>User: Render Recommendation & Yield Cards
    end
```

---

## 7. Detailed End-to-End Data Flow

The conversion of raw user input into predicted crop and yield metrics follows a strict, deterministic sequence:

1. **Client Payload Generation:** The user submits values for 12 input fields via the React form interface:
   - Soil & Environmental: `N=90`, `P=42`, `K=43`, `temperature=20.8`, `humidity=82.0`, `ph=6.5`, `rainfall=202.9`
   - Spatial & Management: `State="Punjab"`, `Season="Kharif"`, `Crop_Year=2024`, `Area=10.0`, `Annual_Rainfall=1000.0`, `Fertilizer=1200.0`, `Pesticide=30.0`
2. **Pydantic Deserialization & Type Check:** FastAPI deserializes the JSON string into a `PredictionRequest` Pydantic model instance. Type constraints and field ranges are strictly validated.
3. **Stage 1 Feature Array Extraction:** The inference pipeline constructs a 2D NumPy array for Stage 1:
   $$\mathbf{x}_{\text{classifier}} = \begin{bmatrix} 90 & 42 & 43 & 20.8 & 82.0 & 6.5 & 202.9 \end{bmatrix}$$
4. **Stage 1 Scoring:** `crop_classifier.pkl` (Random Forest) evaluates $\mathbf{x}_{\text{classifier}}$ and yields string output `"rice"`.
5. **Nomenclature Normalization:** `get_yield_crop_name("rice")` looks up `"rice"` in `CROP_MAPPING`, returning `"Rice"`.
6. **Stage 2 Feature DataFrame Assembly:** A single-row Pandas DataFrame is constructed for Stage 2 regression input:
   - Numerical Columns: `Crop_Year` (2024), `Area` (10.0), `Annual_Rainfall` (1000.0), `Fertilizer` (1200.0), `Pesticide` (30.0).
   - Categorical Columns: `State` ("Punjab"), `Season` ("Kharif"), `Crop` ("Rice"), `Predicted_Crop` ("Rice").
7. **Stage 2 Scoring:** `yield_regressor.pkl` (Scikit-Learn Pipeline containing `OneHotEncoder` and `GradientBoostingRegressor`) transforms categorical strings into sparse dummy vectors and predicts raw yield:
   $$\hat{y}_{\text{yield}} = 35.42 \text{ quintals/hectare}$$
8. **Response Aggregation:** The backend wraps outputs into a JSON response:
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

## 8. API Route Definitions & Endpoint Contracts

### 8.1 GET `/health`
- **Description:** System health-check endpoint providing server operational status and model initialization states.
- **Request Parameters:** None.
- **Response Payload (200 OK):**
  ```json
  {
    "status": "ok",
    "version": "1.0.0",
    "models_loaded": {
      "crop_classifier": true,
      "yield_regressor": true
    }
  }
  ```

### 8.2 POST `/predict`
- **Description:** Accepts unified soil, climate, and management parameters to perform cascaded crop recommendation and yield prediction.
- **Request Headers:** `Content-Type: application/json`
- **Request Payload (`PredictionRequest`):**
  ```json
  {
    "N": 90,
    "P": 42,
    "K": 43,
    "temperature": 20.87,
    "humidity": 82.00,
    "ph": 6.50,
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
- **Response Payload (`PredictionResponse` - 200 OK):**
  ```json
  {
    "status": "success",
    "recommended_crop": "rice",
    "mapped_crop": "Rice",
    "predicted_yield": 35.42,
    "yield_unit": "quintals per hectare"
  }
  ```
- **Error Response Payload (422 Unprocessable Entity):**
  ```json
  {
    "detail": [
      {
        "loc": ["body", "N"],
        "msg": "field required",
        "type": "value_error.missing"
      }
    ]
  }
  ```

---

## 9. Storage & Artifact Architecture

SmartCrop AI separates training datasets, serialized binaries, and metadata metrics within the project directory structure.

```
artifacts/
├── crop_classifier.pkl        # Serialized Stage 1 Random Forest model binary
├── yield_regressor.pkl       # Serialized Stage 2 Gradient Boosting Pipeline binary
├── classifier_metrics.json   # Accuracy, F1-scores, and evaluation results for Stage 1
├── regressor_metrics.json    # R², MAE, and RMSE evaluation results for Stage 2
└── common_crops.json         # Array of 12 intersecting crops common across datasets
```

### Artifact Schema Specifications

#### `classifier_metrics.json`
Contains model performance comparisons across candidate classification algorithms:
- `Random Forest`: Accuracy 0.995833, Weighted F1 0.995844 (Selected)
- `SVM`: Accuracy 0.991667, Weighted F1 0.991730
- `Decision Tree`: Accuracy 0.987500, Weighted F1 0.987541
- `Logistic Regression`: Accuracy 0.975000, Weighted F1 0.975027
- `KNN`: Accuracy 0.950000, Weighted F1 0.949725

#### `regressor_metrics.json`
Contains regression metric records:
- `Gradient Boosting (Raw)`: $R^2 = 0.966943$, $\text{MAE} = 39.702877$, $\text{RMSE} = 321.866100$ (Selected)
- `Gradient Boosting (Tuned)`: $R^2 = 0.952336$, $\text{MAE} = 38.644026$, $\text{RMSE} = 386.769733$
- `Extra Trees`: $R^2 = 0.959828$, $\text{MAE} = 43.125191$, $\text{RMSE} = 354.767576$
- `Random Forest`: $R^2 = 0.936528$, $\text{MAE} = 54.120935$, $\text{RMSE} = 445.698031$
- `Linear Regression`: $R^2 = 0.796879$, $\text{MAE} = 164.914283$, $\text{RMSE} = 798.465051$

---

## 10. Error Handling, Validation, and Fallback Strategy

To ensure runtime stability across non-ideal user inputs, the architecture enforces multi-layered error boundary strategies:

```
[ Incoming Request ]
         │
         ▼
[ Pydantic Schema Validation ]  ── Invalid Type/Field ──► Return HTTP 422 (Unprocessable Entity)
         │
         ▼ (Valid Inputs)
[ Model Execution Boundary ]    ── Missing Artifacts   ──► Catch FileNotFoundError, Return HTTP 500
         │
         ▼ (Artifacts Loaded)
[ Crop Nomenclature Mapping ]   ── Unmapped Crop Label ──► Direct Name Pass-through Fallback
         │
         ▼ (Mapped Successfully)
[ Stage 2 Regressor Scoring ]   ── Unseen Category      ──► OneHotEncoder ignore_unknown Handler
         │
         ▼
[ HTTP 200 JSON Success Response ]
```

1. **Schema Level (Pydantic):** Input values outside numeric boundaries or missing keys are intercepted before execution, returning structured validation messages.
2. **Nomenclature Level (`src/data/crop_mapping.py`):** If Stage 1 produces a label not present in `CROP_MAPPING`, `get_yield_crop_name` returns the original string as a fallback rather than crashing.
3. **Encoding Level (`OneHotEncoder`):** Stage 2 regressor pipeline is fitted with `handle_unknown='ignore'`, preventing runtime exceptions when encountering previously unseen `State` or `Season` category levels.
4. **Service Level (`backend/main.py`):** General exceptions during model execution are caught by custom exception handlers and mapped to standard HTTP 500 error responses with diagnostic messaging.

---

## 11. Security, CORS, & Deployment Architecture

### 11.1 Cross-Origin Resource Sharing (CORS)
The backend explicitly configures CORS middleware in `backend/main.py` to accept API calls from the React Vite frontend:
```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

### 11.2 Environment Separation & Host Configuration
- **API Server Host:** Defaults to `127.0.0.1:8001` (configured via Uvicorn runner in `backend/main.py`).
- **Frontend API Base Endpoint:** Driven by Vite environment variables via `import.meta.env.VITE_API_BASE_URL` with fallback to `http://127.0.0.1:8001`.
- **Security Boundaries:** Input payloads are sanitized against injection attacks by enforcing numerical float types in Pydantic schemas.

---

## 12. Key Architectural Trade-Offs & Design Choices

| Architectural Option | Selected Design Choice | Alternative Considered | Rationale for Selection |
| :--- | :--- | :--- | :--- |
| **Model Cascade** | Two-Stage Serialized Inference Pipeline | Single Joint Multi-Task Deep Neural Network | Traditional tree-based ensembles (Random Forest & Gradient Boosting) significantly outperform deep learning on tabular agricultural datasets of small-to-medium size. |
| **Yield Regressor Input** | Strict Target Leakage Exclusion (`USE_PRODUCTION_FEATURE = False`) | Including `Production` as an input feature | Including `Production` yields artificially high $R^2 > 0.99$ because $\text{Yield} = \text{Production} / \text{Area}$. Excluding `Production` reflects real-world operational inference before harvest. |
| **API Framework** | FastAPI (Asynchronous Python) | Flask / Django | FastAPI provides native Pydantic type validation, asynchronous I/O support, and auto-generated Swagger UI documentation out of the box. |
| **Frontend UI** | React 18 + Vite SPA | Streamlit Dashboard | Streamlit limits custom UI layout flexibility and component reusability. React + Vite delivers a fully decoupled, production-grade Web frontend architecture. |
| **Model Storage** | Joblib (`.pkl`) | ONNX / PMML Runtime | Joblib provides native, zero-overhead serialization for Scikit-learn pipelines containing combined ColumnTransformers and Regressors. |

---

## 13. System Constraints, Known Limitations, & Future Architectural Enhancements

### 13.1 Current System Constraints
- **Vocabulary Disparity:** Stage 1 recommendation predicts across 22 crops, whereas Stage 2 regression covers 55 crops, resulting in an exact intersection of 12 common crops (`common_crops.json`).
- **Tabular Scope:** Predictions rely solely on point-in-time tabular inputs and do not incorporate spatial raster GIS imagery or temporal weather time-series streams.

### 13.2 Future Architectural Enhancements
1. **Automated MLflow Model Registry:** Implement automated MLflow tracking for model artifact versioning and seamless staging-to-production transitions.
2. **PostgreSQL / PostGIS Data Persistence:** Transition from offline CSV storage to a spatial relational database to persist historical user predictions and geographical coordinates.
3. **Satellite Data Integration:** Incorporate Google Earth Engine API endpoints to fetch live NDVI (Normalized Difference Vegetation Index) and soil moisture telemetry automatically based on field GPS coordinates.

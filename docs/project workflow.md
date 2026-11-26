# Project Workflow Documentation
## SmartCrop AI — Crop Recommendation & Yield Prediction System

---

## 1. End-to-End 12-Phase Project Lifecycle Matrix

The development lifecycle of SmartCrop AI follows a structured 12-phase engineering lifecycle spanning problem definition, dataset auditing, model exploration, API architecture, frontend design, and automated testing.

| Phase | Phase Name | Objective | Key Inputs | Execution Activities | Deliverables / Outputs | Current Status |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| **1** | **Problem Definition & Framing** | Define machine learning goals and system boundaries for precision agriculture. | Agricultural Domain Knowledge | Formulate multi-stage cascaded prediction problem (Stage 1 Classification + Stage 2 Regression). | Product Requirement Document (PRD) & Metric targets. | **Completed** |
| **2** | **Dataset Auditing & Ingestion** | Assess quality, schema, and volume of raw agricultural data. | `Crop_recommendation.csv`, `data/crop_yield.csv` | Inspect column distributions, null values, and target metrics across datasets. | Verified Dataset Schemas. | **Completed** |
| **3** | **Taxonomy Mapping & Data Alignment** | Resolve crop nomenclature discrepancies between datasets. | Crop lists from recommendation and yield datasets | Construct `CROP_MAPPING` translation map and generate intersecting common crop list. | `src/data/crop_mapping.py`, `artifacts/common_crops.json`. | **Completed** |
| **4** | **Stage 1 Model Development** | Build high-accuracy crop recommendation classifier. | 7 Soil/Climate features + 2,200 records | Evaluate Random Forest, SVM, Decision Tree, Logistic Regression, KNN algorithms. | `artifacts/crop_classifier.pkl`, `artifacts/classifier_metrics.json`. | **Completed** |
| **5** | **Stage 2 Regressor Development** | Build yield estimation regression pipeline while eliminating target leakage. | 9 Spatial/Management features + 19,689 records | Set `USE_PRODUCTION_FEATURE = False`. Train ColumnTransformer + GradientBoostingRegressor. | `artifacts/yield_regressor.pkl`, `artifacts/regressor_metrics.json`. | **Completed** |
| **6** | **Inference Pipeline Integration** | Chain Stage 1 classification output into Stage 2 regression matrix. | Model binaries + `crop_mapping.py` | Implement `PredictPipeline` class executing end-to-end multi-model inference. | `src/pipeline/predict.py`. | **Completed** |
| **7** | **FastAPI Backend Architecture** | Expose high-performance REST API endpoints. | `PredictPipeline` class | Implement Pydantic input schemas, CORS middleware, `/health` and `/predict` routes. | `backend/main.py`, `backend/schemas.py`. | **Completed** |
| **8** | **React Frontend Migration** | Replace legacy Streamlit dashboard with a decoupled React SPA. | FastAPI REST Endpoint Specification | Implement React 18 + Vite frontend with controlled input forms and result cards. | `frontend/src/App.jsx`, `frontend/src/components/`. | **Completed** |
| **9** | **Automated Testing Suite** | Ensure system stability and prevent regression bugs. | Pytest Framework | Author unit tests for nomenclature mapping, classifier bounds, and cascaded API calls. | `tests/test_mapping.py`, `tests/test_classifier.py`, `tests/test_prediction.py`. | **Completed** |
| **10** | **Metric Audit & Verification** | Verify empirical model metric accuracy against requirements. | Persisted JSON artifact logs | Benchmark Random Forest (99.58% Acc) and Gradient Boosting ($R^2 = 0.9669$). | Verified empirical validation logs. | **Completed** |
| **11** | **Documentation Authoring** | Compile comprehensive system architecture and interview guides. | Full Codebase & Test Logs | Generate 5 detailed technical markdown documentation files under `docs/`. | `docs/*.md` repository artifacts. | **Completed** |
| **12** | **Production Staging & Roadmap** | Prepare system for containerization and cloud deployment. | Complete Codebase & Docs | Outline Docker containerization strategy and PostgreSQL/PostGIS integration. | Future Production Roadmap. | **Planned** |

---

## 2. Development & Model Training Workflow

The offline development workflow details data flow from raw CSV ingestion through feature engineering, model training, candidate benchmarking, and binary artifact serialization.

```mermaid
flowchart TD
    subgraph DataIngestion ["1. Data Ingestion & Preprocessing"]
        CSV1["Crop_recommendation.csv<br/>(2,200 rows)"]
        CSV2["data/crop_yield.csv<br/>(19,689 rows)"]
        Preprocess1["preprocess.py<br/>(Extract Soil/Climate features X, y)"]
        MappingDef["crop_mapping.py<br/>(Construct CROP_MAPPING dictionary)"]
        
        CSV1 --> Preprocess1
        CSV2 --> MappingDef
    end

    subgraph Stage1Train ["2. Stage 1: Classifier Training"]
        Preprocess1 --> Split1["Train-Test Split<br/>(80% Train / 20% Test)"]
        Split1 --> TrainClf["Evaluate Candidate Models:<br/>• Random Forest<br/>• Decision Tree<br/>• SVM<br/>• Logistic Regression<br/>• KNN"]
        TrainClf --> EvaluateClf["Select Best Model:<br/>Random Forest (Accuracy 99.58%)"]
        EvaluateClf --> SaveClf["Serialize Artifact:<br/>artifacts/crop_classifier.pkl"]
        EvaluateClf --> SaveClfMetrics["Write Log:<br/>artifacts/classifier_metrics.json"]
    end

    subgraph Stage2Train ["3. Stage 2: Regressor Training"]
        MappingDef --> TargetLeakageGuard["Set USE_PRODUCTION_FEATURE = False<br/>(Prevent Target Leakage)"]
        TargetLeakageGuard --> AlignProxy["Set df['Predicted_Crop'] = df['Crop']"]
        AlignProxy --> PipelineConstruct["Construct Pipeline:<br/>ColumnTransformer(StandardScaler + OneHotEncoder)<br/>+ GradientBoostingRegressor"]
        PipelineConstruct --> TrainReg["Evaluate Candidate Models:<br/>• Gradient Boosting (R² 0.9669)<br/>• Extra Trees<br/>• Random Forest<br/>• Linear/Ridge Regression"]
        TrainReg --> SaveReg["Serialize Artifact:<br/>artifacts/yield_regressor.pkl"]
        TrainReg --> SaveRegMetrics["Write Log:<br/>artifacts/regressor_metrics.json"]
    end

    subgraph ArtifactExport ["4. Common Taxonomy Export"]
        SaveClf --> CommonExport["Generate Common Crop Intersection List"]
        SaveReg --> CommonExport
        CommonExport --> SaveCommon["Write Log:<br/>artifacts/common_crops.json"]
    end
```

---

## 3. User Runtime & Cascaded Inference Flowchart

The runtime inference workflow illustrates the step-by-step path of a user request from form submission in the React UI, through API validation, Stage 1 recommendation, crop name normalization, Stage 2 yield estimation, error handling boundaries, and final visual card rendering.

```mermaid
flowchart TD
    Start([User opens React SPA]) --> InputForm[User fills soil, climate, & management parameters]
    InputForm --> SubmitClick[User clicks 'Predict Crop & Yield']
    SubmitClick --> ReactFetch[React API Client triggers fetch POST /predict]
    
    ReactFetch --> FastAPIRoute[FastAPI main.py receives HTTP Request]
    FastAPIRoute --> SchemaVal{Pydantic Schema Validation}
    
    SchemaVal -- Validation Error (Invalid/Missing Fields) --> Return422[Return HTTP 422 Unprocessable Entity]
    Return422 --> DisplayFormErr[React displays Form Field Alert]
    
    SchemaVal -- Valid Payload --> ServiceCall[prediction_service.py unpacks dict]
    ServiceCall --> PipelineCall[PredictPipeline.predict_all input_data]
    
    PipelineCall --> Stage1Score[Stage 1: crop_classifier.pkl predicts raw_crop e.g. 'mungbean']
    Stage1Score --> CropMap[crop_mapping.py translates label to mapped_crop e.g. 'Moong Green Gram']
    
    CropMap --> Stage2Construct[Construct DataFrame with State, Season, Area, & mapped_crop]
    Stage2Construct --> Stage2Score[Stage 2: yield_regressor.pkl predicts yield e.g. 12.45]
    
    Stage2Score --> AssembleJSON[Assemble JSON Response Payload]
    AssembleJSON --> Return200[Return HTTP 200 OK + JSON]
    
    Return200 --> ReactState[React updates result state]
    ReactState --> RenderCards[PredictionResult component renders Crop & Yield Cards]
```

---

## 4. Training-Time vs Inference-Time Flow Comparison

The following table summarizes key operational differences between offline training and online inference:

| Operational Dimension | Offline Development & Training Phase | Online User Runtime & Inference Phase |
| :--- | :--- | :--- |
| **Primary Execution Script** | `train_classifier.py`, `train_regressor.py` | `backend/main.py` -> `src/pipeline/predict.py` |
| **Execution Trigger** | Manual developer CLI invocation | Automated client HTTP `POST /predict` request |
| **Dataset Ingestion** | Bulk batch CSV ingestion (2,200 & 19,689 rows) | Single JSON request payload |
| **Stage 1 Crop Predictor** | Evaluates 5 candidate algorithms on test set | Loads `crop_classifier.pkl` for single-sample evaluation |
| **`Predicted_Crop` Ingestion** | Proxy set to historical `df['Crop']` column | Dynamic assignment from Stage 1 mapped output |
| **Target Variable Usage** | Ground truth labels (`label`, `Yield`) used for loss optimization | Unseen target estimated dynamically |
| **Latency Budget** | Minutes (batch matrix operations) | $< 100 \text{ ms}$ single-sample execution |
| **Artifact State** | Writes binary files to `artifacts/` directory | Reads binary files from `artifacts/` directory |

---

## 5. Data Flow & Artifact Lifecycle Map

```
[ Crop_recommendation.csv ] ───► [ train_classifier.py ] ───► [ artifacts/crop_classifier.pkl ]
                                                               [ artifacts/classifier_metrics.json ]
                                                                             │
                                                                             ▼
[ data/crop_yield.csv ]     ───► [ train_regressor.py ]  ───► [ artifacts/yield_regressor.pkl ]
                                                               [ artifacts/regressor_metrics.json ]
                                                                             │
                                                                             ▼
[ Both Model Artifacts ]    ───► [ common_crops.py ]   ───► [ artifacts/common_crops.json ]
                                                                             │
                                                                             ▼
[ React Form Submit ]       ───► [ POST /predict ]       ───► [ PredictPipeline.predict_all() ]
                                                                             │
                                                                             ▼
[ HTTP 200 JSON ]           ◄─── [ Response Payload ]    ◄─── [ Aggregate Results ]
```

---

## 6. Git & Multi-Environment Workflow Strategy

### 6.1 Version Control Strategy
- **Repository Tracked Items:** Source code (`src/`, `backend/`, `frontend/src/`), unit tests (`tests/`), configuration manifests (`requirements.txt`, `package.json`), documentation (`docs/`), raw datasets, and persisted metrics/model binaries (`artifacts/`).
- **Ignored Dependencies (`.gitignore`):** Virtual environments (`venv/`), Node modules (`node_modules/`), Python bytecode caches (`__pycache__/`), and Vite build artifacts (`dist/`).

### 6.2 Python Virtual Environment Isolation
```powershell
# Virtual Environment Creation & Isolation Script
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 7. Deliverable Verification & Quality Acceptance Checklist

- [x] **Verification 1: Stage 1 Model Accuracy Boundary:** Random Forest classifier achieves test set accuracy $\ge 99\%$ (Verified: 0.995833).
- [x] **Verification 2: Stage 2 Regressor $R^2$ Boundary:** Gradient Boosting regressor achieves test set $R^2 \ge 0.95$ (Verified: 0.966943).
- [x] **Verification 3: Target Leakage Safeguard:** `USE_PRODUCTION_FEATURE` verified as `False` in `train_regressor.py`.
- [x] **Verification 4: Crop Mapping Validity:** `CROP_MAPPING` maps all 22 recommendation crops without unhandled exceptions.
- [x] **Verification 5: REST Endpoint Compliance:** `POST /predict` accepts validated JSON and returns expected `PredictionResponse` format.
- [x] **Verification 6: Automated Test Passing:** All unit tests in `tests/` pass cleanly via `pytest`.
- [x] **Verification 7: Frontend Decoupling:** React UI executes independent of Streamlit legacy code.

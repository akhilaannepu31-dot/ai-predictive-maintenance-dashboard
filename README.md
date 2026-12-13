# AURA-PM: Intelligent Predictive Maintenance System (AI, ML & SHAP XAI)

An industry-oriented, full-stack **Predictive Maintenance Platform** combining **Machine Learning**, **Anomaly Detection**, **Remaining Useful Life (RUL)** modeling, **SHAP Explainable AI**, **Real-Time Sensor Simulation & MQTT IoT Integration**, **FastAPI**, **SQLAlchemy (SQLite/MySQL)**, and a futuristic **Streamlit** industrial dashboard.

---

## 1. System Architecture

```text
Industrial Sensor Data (UCI AI4I 2020 / NASA C-MAPSS / MQTT IoT / Simulator)
        │
        ▼
Data Collection & Ingestion (FastAPI + Pydantic Validation + MQTT Gateway)
        │
        ▼
Data Cleaning & Preprocessing (Deduplication, Imputation, Leak-Free 80/20 Split)
        │
        ▼
Feature Engineering (Thermal Gradient, Mechanical Power, Torque-Wear Index, Rolling Trends)
        │
        ▼
Machine Learning & Prognostics
  ├── Classification: Logistic Regression vs Random Forest vs XGBoost (Recall-Prioritized)
  ├── Anomaly Detection: Isolation Forest (Trained on Healthy Baseline)
  └── RUL Estimation: XGBoost & Random Forest Regressors (NASA C-MAPSS FD001)
        │
        ▼
Explainable AI (SHAP TreeExplainer / LinearExplainer — Global & Local Attribution)
        │
        ▼
Advisory Maintenance Recommendation Engine (Non-Diagnostic Decision Support)
        │
        ▼
SQLite / MySQL Database (Fleet, Telemetry, Predictions, Maintenance Work Orders, Audit Log)
        │
        ▼
Futuristic 8-Page Streamlit Dashboard (RBAC Login + Digital Twin UI + Plotly)
```

---

## 2. Project Structure

```text
ai project/
├── config/
│   └── settings.py                 # Paths, thresholds, RBAC roles, industry benchmarks
├── data/
│   ├── raw/                        # Downloaded AI4I 2020 & NASA C-MAPSS FD001 datasets
│   ├── processed/                  # Cleaned splits and EDA JSON summaries
│   └── database/                   # SQLite database (predictive_maintenance.db)
├── models/
│   └── artifacts/                  # Trained .joblib models, scalers, SHAP cache, eval JSONs
├── src/
│   ├── data_pipeline/
│   │   ├── dataset_loader.py       # Official UCI AI4I 2020 & NASA C-MAPSS FD001 loader
│   │   ├── preprocessing.py        # Leak-free preprocessing & physics feature engineering
│   │   └── eda.py                  # Exploratory Data Analysis reports
│   ├── ml/
│   │   ├── train_classifier.py     # Logistic Regression, Random Forest, XGBoost training
│   │   ├── anomaly_detector.py     # Isolation Forest anomaly scoring & calibration
│   │   ├── rul_predictor.py        # NASA C-MAPSS RUL regression models
│   │   ├── explainability.py       # SHAP global & per-prediction explanations
│   │   └── inference_service.py    # Unified real-time inference service
│   ├── recommendations/
│   │   └── maintenance_engine.py   # Data-driven advisory maintenance recommendations
│   ├── iot/
│   │   ├── sensor_simulator.py     # Real-time demo telemetry simulator (SIMULATED_DEMO)
│   │   └── mqtt_client.py          # MQTT IoT hardware broker integration
│   ├── database/
│   │   ├── db_manager.py           # SQLAlchemy ORM models, CRUD, audit logging
│   │   └── seed_data.py            # Seeds RBAC users, 15 industry assets, baseline ML runs
│   └── utils/
│       └── security.py             # PBKDF2 password hashing, HMAC tokens, RBAC rules
├── backend/
│   ├── main.py                     # FastAPI REST API
│   └── schemas.py                  # Pydantic sensor & maintenance validation schemas
├── frontend/
│   ├── app.py                      # Streamlit app entrypoint & RBAC navigation
│   ├── styles.py                   # Dark-navy / cyan glassmorphism CSS & Digital Twin SVG
│   ├── api_client.py               # Authenticated FastAPI client
│   └── pages_modules/              # Landing + 8 interactive dashboard pages
├── scripts/
│   └── run_pipeline.py             # One-command data -> ML -> SHAP -> DB setup
├── tests/
│   └── test_system.py              # Unit & FastAPI integration tests
├── requirements.txt
└── README.md
```

---

## 3. Installation & Setup

### Step 1: Create & Activate Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 2: Download Datasets, Train All Models, & Seed Database

```powershell
python scripts/run_pipeline.py
```

This script downloads the real **UCI AI4I 2020** and **NASA C-MAPSS FD001** datasets, performs leak-free preprocessing & EDA, trains **Logistic Regression**, **Random Forest**, **XGBoost**, **Isolation Forest**, and **RUL Regressors**, generates **SHAP** summaries, and seeds the SQLite database.

### Step 3: Start FastAPI Backend (Terminal 1)

```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### Step 4: Start Streamlit Dashboard (Terminal 2)

```powershell
streamlit run frontend/app.py
```

Open `http://localhost:8501` in your browser.

---

## 4. Demo RBAC Accounts

| Role | Username | Password |
| :--- | :--- | :--- |
| **AI Engineer** | `ai_engineer` | `AIEng@2026` |
| **Maintenance Engineer** | `engineer` | `Maint@2026` |
| **Factory Manager** | `manager` | `Factory@2026` |
| **Data Analyst** | `analyst` | `Analyst@2026` |

---

## 5. Dashboard Pages

1. **AI Command Center**: Fleet health KPIs, equipment availability, failure risk chart, Digital Twin focus, recent alerts.
2. **Live Machine Monitoring**: Continuous simulated telemetry (`SIMULATED_DEMO`), fault spike injection, MQTT hardware gateway status (`IOT_HARDWARE_MQTT`), live Plotly trends.
3. **Failure Prediction**: Single-machine interactive inference, fleet risk scatter, Logistic Regression vs Random Forest vs XGBoost benchmark & confusion matrices.
4. **Anomaly Detection**: Isolation Forest baseline capture metrics, fleet anomaly ranking, Torque vs RPM operating envelope.
5. **Explainable AI**: SHAP global feature importance, SHAP summary distribution, per-machine local SHAP contribution chart & plain-English engineer explanation.
6. **Predictive Analytics**: NASA C-MAPSS FD001 RUL model comparison (RMSE/MAE/R2), predicted vs actual RUL scatter, engine degradation cycle trajectories.
7. **Maintenance Management**: Advisory maintenance priorities, work order scheduling, status updates, inspection history.
8. **Industry Analytics**: Cross-sector reliability, downtime hours, maintenance spend, and modeled outage savings across Automobile, Power Plants, Oil & Gas, Pharmaceuticals, and Aerospace.

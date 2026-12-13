"""Automated tests for data preprocessing, ML inference, recommendations, and FastAPI backend."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi.testclient import TestClient

from backend.main import app
from config.settings import MODELS_DIR
from src.data_pipeline.preprocessing import AI4I_FEATURE_COLS, clean_ai4i_dataset, engineer_ai4i_features
from src.iot.sensor_simulator import SensorSimulator
from src.recommendations.maintenance_engine import generate_recommendations


def test_feature_engineering_and_cleaning():
    import pandas as pd

    sample = pd.DataFrame(
        [
            {
                "UDI": 1,
                "Product ID": "M14860",
                "Type": "M",
                "Air temperature [K]": 298.1,
                "Process temperature [K]": 308.6,
                "Rotational speed [rpm]": 1551,
                "Torque [Nm]": 42.8,
                "Tool wear [min]": 10,
                "Machine failure": 0,
            },
            {
                "UDI": 1,
                "Product ID": "M14860",
                "Type": "M",
                "Air temperature [K]": 298.1,
                "Process temperature [K]": 308.6,
                "Rotational speed [rpm]": 1551,
                "Torque [Nm]": 42.8,
                "Tool wear [min]": 10,
                "Machine failure": 0,
            },
        ]
    )
    cleaned, stats = clean_ai4i_dataset(sample)
    assert stats["duplicates_removed"] == 1
    assert len(cleaned) == 1
    feat = engineer_ai4i_features(cleaned)
    for col in AI4I_FEATURE_COLS:
        assert col in feat.columns


def test_simulator_tags_simulated_source():
    sim = SensorSimulator()
    reading = sim.next_reading("AUTO-MTR-01", machine_type="H", health_mode="normal")
    assert reading["data_source"] == "SIMULATED_DEMO"
    assert reading["rpm"] > 0


def test_recommendations_non_diagnostic():
    sensor = {
        "air_temp_k": 304.0,
        "process_temp_k": 312.2,
        "rpm": 1280.0,
        "torque_nm": 64.0,
        "tool_wear_min": 215.0,
        "vibration_mm_s": 8.2,
        "pressure_bar": 9.5,
    }
    pred = {
        "risk_status": "Critical",
        "failure_probability": 0.85,
        "anomaly_score": 0.78,
        "is_anomaly": True,
        "shap_explanation": {"top_contributions": [{"label": "Shaft Torque (Nm)", "shap_value": 1.2}]},
    }
    rec = generate_recommendations(sensor, pred)
    assert "High" in rec["priority"]
    assert len(rec["recommended_actions"]) >= 3
    assert "physical inspection" in rec["disclaimer"].lower()


def test_api_health_auth_and_prediction():
    assert (MODELS_DIR / "best_classifier.joblib").exists(), "Trained classifier artifact missing"
    assert (MODELS_DIR / "isolation_forest.joblib").exists(), "Isolation Forest artifact missing"
    assert (MODELS_DIR / "rul_regressor.joblib").exists(), "RUL regressor artifact missing"

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["ml_models_ready"] is True

        # Unauthenticated request must be rejected
        unauth = client.get("/dashboard/overview")
        assert unauth.status_code == 401

        # Authenticate as AI Engineer
        login_res = client.post("/auth/login", json={"username": "ai_engineer", "password": "AIEng@2026"})
        assert login_res.status_code == 200
        token = login_res.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        ov = client.get("/dashboard/overview", headers=headers)
        assert ov.status_code == 200
        assert ov.json()["kpis"]["total_machines"] >= 15

        pred_res = client.post(
            "/predict",
            headers=headers,
            json={
                "machine_id": "AUTO-MTR-01",
                "machine_type": "H",
                "air_temp_k": 304.5,
                "process_temp_k": 312.5,
                "rpm": 1290.0,
                "torque_nm": 68.0,
                "tool_wear_min": 220.0,
                "vibration_mm_s": 7.9,
                "pressure_bar": 8.0,
                "operating_hours": 3200.0,
                "data_source": "MANUAL_INSPECTION",
                "include_shap": True,
            },
        )
        assert pred_res.status_code == 200
        body = pred_res.json()
        assert body["prediction"]["risk_status"] in {"Healthy", "Warning", "Critical"}
        assert len(body["prediction"]["shap_explanation"]["top_contributions"]) > 0

        # Check model evaluation, SHAP global, RUL analytics, and industry reports
        eval_res = client.get("/models/evaluation", headers=headers)
        assert eval_res.status_code == 200
        assert len(eval_res.json()["classification"]["models"]) == 3

        shap_res = client.get("/explainability/global", headers=headers)
        assert shap_res.status_code == 200
        assert len(shap_res.json()["shap_values"]) > 0

        rul_res = client.get("/analytics/rul", headers=headers)
        assert rul_res.status_code == 200
        assert rul_res.json()["report"]["test_engines_evaluated"] == 100

        ind_res = client.get("/analytics/industry", headers=headers)
        assert ind_res.status_code == 200
        assert len(ind_res.json()["sectors"]) == 5

        rep_res = client.get("/reports/export", headers=headers)
        assert rep_res.status_code == 200
        assert "fleet_kpis" in rep_res.json()


def test_rbac_role_enforcement():
    with TestClient(app) as client:
        # Data Analyst cannot create maintenance work orders or call global SHAP
        analyst_login = client.post("/auth/login", json={"username": "analyst", "password": "Analyst@2026"})
        assert analyst_login.status_code == 200
        analyst_headers = {"Authorization": f"Bearer {analyst_login.json()['access_token']}"}

        forbidden_maint = client.post(
            "/maintenance",
            headers=analyst_headers,
            json={
                "machine_id": "AUTO-MTR-01",
                "priority": "Low / Routine",
                "recommended_action": "Test unauthorized creation",
                "scheduled_date": "2026-12-20",
            },
        )
        assert forbidden_maint.status_code == 403

        forbidden_shap = client.get("/explainability/global", headers=analyst_headers)
        assert forbidden_shap.status_code == 403

        # Data Analyst CAN export reports
        allowed_report = client.get("/reports/export", headers=analyst_headers)
        assert allowed_report.status_code == 200

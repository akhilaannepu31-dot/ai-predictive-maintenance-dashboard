"""FastAPI backend server for the Intelligent Predictive Maintenance System."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import desc

from backend.schemas import (
    LoginRequest,
    MaintenanceCreateRequest,
    MaintenanceUpdateRequest,
    SensorInput,
    SimulationTickRequest,
)
from config.settings import INDUSTRY_SECTORS, MODELS_DIR, PROCESSED_DATA_DIR, ROLES
from src.database.db_manager import (
    Machine,
    MaintenanceRecord,
    PredictionRecord,
    SensorReading,
    SystemEvent,
    User,
    get_db_session,
    get_recent_readings,
    init_db,
    log_system_event,
    save_sensor_and_prediction,
)
from src.iot.mqtt_client import MQTTIoTGateway
from src.iot.sensor_simulator import SensorSimulator
from src.ml.inference_service import get_inference_service
from src.recommendations.maintenance_engine import generate_recommendations
from src.utils.security import create_access_token, verify_access_token, verify_password

logger = logging.getLogger(__name__)


def _handle_mqtt_reading(raw_payload: dict[str, Any]) -> None:
    """Validate incoming MQTT hardware telemetry, run ML inference, and persist to DB."""
    try:
        validated = SensorInput(**{**raw_payload, "data_source": "IOT_HARDWARE_MQTT"})
        payload = validated.model_dump()
        inference = get_inference_service()
        prediction = inference.predict(payload, include_shap=True)
        with get_db_session() as session:
            save_sensor_and_prediction(session, payload, prediction)
    except Exception as exc:
        logger.warning("Failed to process incoming MQTT reading: %s", exc)


simulator = SensorSimulator()
mqtt_gateway = MQTTIoTGateway(on_reading=_handle_mqtt_reading)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    # Warm up ML inference singleton on startup if artifacts exist
    try:
        get_inference_service()
    except Exception as exc:
        logger.warning("ML artifacts not yet loaded on startup: %s", exc)
    yield
    mqtt_gateway.disconnect()


app = FastAPI(
    title="Intelligent Predictive Maintenance AI API",
    version="1.0.0",
    description="Backend API for Industrial Predictive Maintenance, Anomaly Detection, RUL & SHAP XAI.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_current_user(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    """Validate Bearer token from Authorization header."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization Bearer token.",
        )
    token = authorization.split(" ", 1)[1].strip()
    payload = verify_access_token(token)
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Expired or invalid authentication token.",
        )
    return payload


def require_roles(*allowed_roles: str):
    """Dependency factory enforcing RBAC role membership."""

    def _role_guard(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        if user.get("role") not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.get('role')}' does not have permission for this operation.",
            )
        return user

    return _role_guard


def _read_json_artifact(path) -> dict[str, Any]:
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Artifact not found: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Service liveness and artifact readiness check."""
    artifacts_ready = (MODELS_DIR / "best_classifier.joblib").exists()
    return {
        "status": "ok",
        "ml_models_ready": artifacts_ready,
        "mqtt_status": mqtt_gateway.get_status(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/auth/login")
def login(req: LoginRequest) -> dict[str, Any]:
    """Authenticate user credentials and issue a role-scoped HMAC session token."""
    with get_db_session() as session:
        user = session.query(User).filter(User.username == req.username.strip()).first()
        if not user or not user.is_active or not verify_password(req.password, user.password_hash):
            log_system_event(
                session,
                event_type="AUTH_FAILED",
                actor=req.username,
                severity="WARNING",
                details=f"Failed login attempt for username '{req.username}'.",
            )
            raise HTTPException(status_code=401, detail="Invalid username or password.")

        token = create_access_token(user.username, user.role)
        log_system_event(
            session,
            event_type="AUTH_LOGIN",
            actor=user.username,
            severity="INFO",
            details=f"User logged in with role '{user.role}'.",
        )
        return {
            "access_token": token,
            "username": user.username,
            "full_name": user.full_name,
            "role": user.role,
            "allowed_pages": ROLES.get(user.role, {}).get("pages", []),
        }


@app.get("/dashboard/overview")
def dashboard_overview(_user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Return fleet-level KPIs, machine summaries, and recent alerts."""
    with get_db_session() as session:
        machines = session.query(Machine).order_by(Machine.machine_id).all()
        total = len(machines)
        healthy = sum(1 for m in machines if m.health_status == "Healthy")
        warning = sum(1 for m in machines if m.health_status == "Warning")
        critical = sum(1 for m in machines if m.health_status == "Critical")
        avg_health = round(sum(m.last_health_index for m in machines) / max(total, 1), 1)
        avg_avail = round(sum(m.availability_pct for m in machines) / max(total, 1), 2)

        recent_events = (
            session.query(SystemEvent)
            .order_by(desc(SystemEvent.id))
            .limit(15)
            .all()
        )

        return {
            "kpis": {
                "total_machines": total,
                "healthy_machines": healthy,
                "warning_machines": warning,
                "critical_machines": critical,
                "overall_health_index": avg_health,
                "avg_availability_pct": avg_avail,
            },
            "machines": [
                {
                    "machine_id": m.machine_id,
                    "name": m.name,
                    "industry_sector": m.industry_sector,
                    "equipment_type": m.equipment_type,
                    "machine_type": m.machine_type,
                    "location": m.location,
                    "reference_org": m.reference_org,
                    "health_status": m.health_status,
                    "availability_pct": m.availability_pct,
                    "operating_hours": round(m.operating_hours, 1),
                    "last_failure_prob": round(m.last_failure_prob, 4),
                    "last_anomaly_score": round(m.last_anomaly_score, 4),
                    "last_health_index": round(m.last_health_index, 1),
                    "last_data_source": m.last_data_source,
                }
                for m in machines
            ],
            "recent_alerts": [
                {
                    "id": e.id,
                    "timestamp": e.timestamp.isoformat() if e.timestamp else "",
                    "event_type": e.event_type,
                    "machine_id": e.machine_id,
                    "severity": e.severity,
                    "details": e.details,
                }
                for e in recent_events
            ],
        }


@app.get("/machines/{machine_id}/history")
def machine_history(
    machine_id: str,
    limit: int = 40,
    _user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Return recent sensor readings and predictions for a given machine."""
    with get_db_session() as session:
        machine = session.query(Machine).filter(Machine.machine_id == machine_id).first()
        if not machine:
            raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not found.")

        readings = get_recent_readings(session, machine_id, limit=min(limit, 200))
        preds = list(
            reversed(
                session.query(PredictionRecord)
                .filter(PredictionRecord.machine_id == machine_id)
                .order_by(desc(PredictionRecord.id))
                .limit(min(limit, 200))
                .all()
            )
        )
        return {
            "machine_id": machine_id,
            "readings": [
                {
                    "timestamp": r.timestamp.isoformat() if r.timestamp else "",
                    "air_temp_k": r.air_temp_k,
                    "process_temp_k": r.process_temp_k,
                    "rpm": r.rpm,
                    "torque_nm": r.torque_nm,
                    "tool_wear_min": r.tool_wear_min,
                    "vibration_mm_s": r.vibration_mm_s,
                    "pressure_bar": r.pressure_bar,
                    "operating_hours": r.operating_hours,
                    "data_source": r.data_source,
                }
                for r in readings
            ],
            "predictions": [
                {
                    "timestamp": p.timestamp.isoformat() if p.timestamp else "",
                    "model_used": p.model_used,
                    "predicted_failure": p.predicted_failure,
                    "failure_probability": p.failure_probability,
                    "prediction_confidence": p.prediction_confidence,
                    "risk_status": p.risk_status,
                    "anomaly_score": p.anomaly_score,
                    "is_anomaly": p.is_anomaly,
                    "health_index": p.health_index,
                    "top_shap_driver": p.top_shap_driver,
                    "explanation_summary": p.explanation_summary,
                    "data_source": p.data_source,
                }
                for p in preds
            ],
        }


@app.post("/predict")
def predict_and_log(
    sensor_in: SensorInput,
    user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Validate sensor reading, run ML + Anomaly + SHAP inference, generate recommendations, and store in DB."""
    inference = get_inference_service()
    payload = sensor_in.model_dump()
    prediction = inference.predict(payload, include_shap=sensor_in.include_shap)
    recommendations = generate_recommendations(payload, prediction)

    with get_db_session() as session:
        machine = session.query(Machine).filter(Machine.machine_id == sensor_in.machine_id).first()
        if machine:
            save_sensor_and_prediction(session, payload, prediction)
        else:
            log_system_event(
                session,
                event_type="AD_HOC_PREDICTION",
                actor=user["sub"],
                machine_id=sensor_in.machine_id,
                details=f"Ad-hoc prediction run: risk={prediction['risk_status']} ({prediction['failure_probability']:.2%})",
            )

    return {
        "sensor_reading": payload,
        "prediction": prediction,
        "recommendations": recommendations,
    }


@app.post("/live/simulate")
def simulate_live_tick(
    req: SimulationTickRequest,
    _user: dict = Depends(require_roles("Maintenance Engineer", "Factory Manager", "AI Engineer")),
) -> dict[str, Any]:
    """Generate a SIMULATED_DEMO live sensor tick, run ML inference, persist, and return results."""
    with get_db_session() as session:
        machine = session.query(Machine).filter(Machine.machine_id == req.machine_id).first()
        if not machine:
            raise HTTPException(status_code=404, detail=f"Machine '{req.machine_id}' not found.")
        mtype = machine.machine_type

    payload = simulator.next_reading(
        machine_id=req.machine_id,
        machine_type=mtype,
        health_mode=req.health_mode,
        inject_fault=req.inject_fault,
    )
    inference = get_inference_service()
    prediction = inference.predict(payload, include_shap=True)
    recommendations = generate_recommendations(payload, prediction)

    with get_db_session() as session:
        save_sensor_and_prediction(session, payload, prediction)

    return {
        "sensor_reading": payload,
        "prediction": prediction,
        "recommendations": recommendations,
    }


@app.post("/live/simulate/reset")
def reset_simulation(
    req: SimulationTickRequest,
    _user: dict = Depends(require_roles("Maintenance Engineer", "Factory Manager", "AI Engineer")),
) -> dict[str, Any]:
    """Reset simulator state for a given machine."""
    state = simulator.reset_machine(req.machine_id, req.health_mode)
    return {"machine_id": req.machine_id, "health_mode": req.health_mode, "state": state}


@app.get("/iot/mqtt/status")
def get_mqtt_status(_user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Return MQTT hardware broker connection status and buffered messages."""
    status_info = mqtt_gateway.get_status()
    status_info["recent_messages"] = list(mqtt_gateway.recent_messages)[-10:]
    return status_info


@app.post("/iot/mqtt/connect")
def connect_mqtt(
    _user: dict = Depends(require_roles("Maintenance Engineer", "Factory Manager", "AI Engineer")),
) -> dict[str, Any]:
    """Attempt connection to physical MQTT IoT broker."""
    ok, msg = mqtt_gateway.connect()
    return {"initiated": ok, "message": msg, "status": mqtt_gateway.get_status()}


@app.get("/models/evaluation")
def get_model_evaluation(_user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Return actual ML classification, anomaly detection, and RUL evaluation metrics."""
    clf = _read_json_artifact(MODELS_DIR / "classification_report.json")
    anom = _read_json_artifact(MODELS_DIR / "anomaly_report.json")
    rul_path = MODELS_DIR / "rul_report.json"
    rul = json.loads(rul_path.read_text(encoding="utf-8")) if rul_path.exists() else None
    eda = _read_json_artifact(PROCESSED_DATA_DIR / "ai4i_eda_report.json")
    return {
        "classification": clf,
        "anomaly_detection": anom,
        "rul_estimation": rul,
        "eda_summary": eda,
    }


@app.get("/models/test-predictions")
def get_test_predictions(
    limit: int = 200,
    _user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Return held-out AI4I test set predictions for evaluation and anomaly inspection."""
    pred_csv = MODELS_DIR / "ai4i_test_predictions.csv"
    if not pred_csv.exists():
        raise HTTPException(status_code=404, detail="Test predictions file not found.")
    df = pd.read_csv(pred_csv).head(min(limit, 1000))
    return {"count": len(df), "records": df.to_dict(orient="records")}


@app.get("/explainability/global")
def get_global_shap(
    _user: dict = Depends(require_roles("AI Engineer", "Maintenance Engineer")),
) -> dict[str, Any]:
    """Return global SHAP summary and sample SHAP matrix for beeswarm/bar plotting."""
    summary = _read_json_artifact(MODELS_DIR / "shap_summary.json")
    shap_vals = np.load(MODELS_DIR / "shap_eval_values.npy")
    shap_feats = pd.read_csv(MODELS_DIR / "shap_eval_features.csv")
    return {
        "summary": summary,
        "features": shap_feats.columns.tolist(),
        "shap_values": np.round(shap_vals[:200], 5).tolist(),
        "feature_values": shap_feats.head(200).round(3).to_dict(orient="records"),
    }


@app.get("/analytics/rul")
def get_rul_analytics(_user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Return NASA C-MAPSS RUL evaluation, per-engine test predictions, and sample engine trajectory."""
    rul_report = _read_json_artifact(MODELS_DIR / "rul_report.json")
    pred_path = MODELS_DIR / "cmapss_test_rul_predictions.csv"
    train_path = PROCESSED_DATA_DIR / "cmapss_train_processed.csv"

    engine_preds = pd.read_csv(pred_path).to_dict(orient="records") if pred_path.exists() else []
    trajectories: dict[str, list[dict[str, Any]]] = {}
    if train_path.exists():
        tr_df = pd.read_csv(train_path)
        for uid in range(1, 11):
            sub = tr_df[tr_df["unit_id"] == uid][
                ["unit_id", "cycle", "sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "RUL"]
            ]
            if not sub.empty:
                trajectories[f"Engine-{uid}"] = sub.round(3).to_dict(orient="records")

    return {
        "report": rul_report,
        "test_engine_predictions": engine_preds,
        "sample_trajectories": trajectories,
    }


@app.get("/maintenance")
def list_maintenance(_user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """List maintenance schedules, inspections, and historical records."""
    with get_db_session() as session:
        records = (
            session.query(MaintenanceRecord)
            .order_by(desc(MaintenanceRecord.id))
            .all()
        )
        return {
            "records": [
                {
                    "id": r.id,
                    "machine_id": r.machine_id,
                    "priority": r.priority,
                    "status": r.status,
                    "recommended_action": r.recommended_action,
                    "assigned_to": r.assigned_to,
                    "scheduled_date": r.scheduled_date,
                    "completed_date": r.completed_date,
                    "estimated_cost_usd": r.estimated_cost_usd,
                    "downtime_hours": r.downtime_hours,
                    "notes": r.notes,
                }
                for r in records
            ]
        }


@app.post("/maintenance")
def create_maintenance(
    req: MaintenanceCreateRequest,
    user: dict = Depends(require_roles("Maintenance Engineer", "Factory Manager", "AI Engineer")),
) -> dict[str, Any]:
    """Create a new scheduled maintenance or inspection task."""
    with get_db_session() as session:
        machine = session.query(Machine).filter(Machine.machine_id == req.machine_id).first()
        if not machine:
            raise HTTPException(status_code=404, detail=f"Machine '{req.machine_id}' not found.")

        rec = MaintenanceRecord(
            machine_id=req.machine_id,
            priority=req.priority,
            status="Scheduled",
            recommended_action=req.recommended_action,
            assigned_to=req.assigned_to,
            scheduled_date=req.scheduled_date,
            estimated_cost_usd=req.estimated_cost_usd,
            downtime_hours=req.downtime_hours,
            notes=req.notes,
        )
        session.add(rec)
        session.flush()
        log_system_event(
            session,
            event_type="MAINTENANCE_SCHEDULED",
            actor=user["sub"],
            machine_id=req.machine_id,
            details=f"Scheduled {req.priority} task: {req.recommended_action}",
        )
        return {"id": rec.id, "status": "created"}


@app.patch("/maintenance/{record_id}")
def update_maintenance(
    record_id: int,
    req: MaintenanceUpdateRequest,
    user: dict = Depends(require_roles("Maintenance Engineer", "Factory Manager", "AI Engineer")),
) -> dict[str, Any]:
    """Update maintenance record status."""
    with get_db_session() as session:
        rec = session.query(MaintenanceRecord).filter(MaintenanceRecord.id == record_id).first()
        if not rec:
            raise HTTPException(status_code=404, detail="Maintenance record not found.")
        rec.status = req.status
        if req.notes is not None:
            rec.notes = req.notes
        if req.status == "Completed":
            rec.completed_date = str(datetime.now(timezone.utc).date())
        log_system_event(
            session,
            event_type="MAINTENANCE_UPDATED",
            actor=user["sub"],
            machine_id=rec.machine_id,
            details=f"Maintenance #{record_id} updated to '{req.status}'.",
        )
        return {"id": rec.id, "status": rec.status}


@app.get("/analytics/industry")
def industry_analytics(_user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Aggregate fleet health, availability, downtime, and estimated costs by industry sector."""
    with get_db_session() as session:
        machines = session.query(Machine).all()
        maint_records = session.query(MaintenanceRecord).all()

    maint_by_machine: dict[str, list[MaintenanceRecord]] = {}
    for mr in maint_records:
        maint_by_machine.setdefault(mr.machine_id, []).append(mr)

    sector_stats = []
    for sector, meta in INDUSTRY_SECTORS.items():
        sec_machines = [m for m in machines if m.industry_sector == sector]
        count = len(sec_machines)
        avg_health = round(sum(m.last_health_index for m in sec_machines) / max(count, 1), 1)
        avg_avail = round(sum(m.availability_pct for m in sec_machines) / max(count, 1), 2)
        avg_risk = round(sum(m.last_failure_prob for m in sec_machines) / max(count, 1), 4)

        sec_maint = [mr for m in sec_machines for mr in maint_by_machine.get(m.machine_id, [])]
        total_maint_cost = round(sum(mr.estimated_cost_usd for mr in sec_maint), 2)
        total_downtime = round(sum(mr.downtime_hours for mr in sec_maint), 2)
        # Modeled downtime savings if proactive intervention prevents 1 unscheduled 6h outage per critical/warning unit
        at_risk = sum(1 for m in sec_machines if m.health_status in {"Warning", "Critical"})
        estimated_avoided_cost = round(at_risk * 6.0 * meta["hourly_downtime_cost_usd"] * 0.65, 2)

        sector_stats.append(
            {
                "industry_sector": sector,
                "reference_organizations": meta["reference_organizations"],
                "machine_count": count,
                "at_risk_count": at_risk,
                "avg_health_index": avg_health,
                "avg_availability_pct": avg_avail,
                "avg_failure_probability": avg_risk,
                "recorded_maintenance_cost_usd": total_maint_cost,
                "recorded_downtime_hours": total_downtime,
                "estimated_avoided_downtime_cost_usd": estimated_avoided_cost,
            }
        )

    return {
        "sectors": sector_stats,
        "metric_note": (
            "Machine counts, health index, availability, and maintenance logs reflect database records; "
            "avoided downtime cost savings are modeled estimates based on sector hourly downtime benchmarks."
        ),
    }


@app.get("/reports/export")
def export_analytical_report(
    user: dict = Depends(require_roles("Factory Manager", "Data Analyst", "AI Engineer")),
) -> dict[str, Any]:
    """Generate a structured fleet, ML model, and sector impact report for authorized roles."""
    overview = dashboard_overview(user)
    sector_data = industry_analytics(user)
    clf_path = MODELS_DIR / "classification_report.json"
    rul_path = MODELS_DIR / "rul_report.json"
    clf_report = json.loads(clf_path.read_text(encoding="utf-8")) if clf_path.exists() else {}
    rul_report = json.loads(rul_path.read_text(encoding="utf-8")) if rul_path.exists() else {}

    with get_db_session() as session:
        log_system_event(
            session,
            event_type="REPORT_EXPORTED",
            actor=user["sub"],
            severity="INFO",
            details=f"Analytical report exported by role '{user['role']}'.",
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generated_by": user["sub"],
        "role": user["role"],
        "fleet_kpis": overview["kpis"],
        "machines": overview["machines"],
        "sector_analytics": sector_data["sectors"],
        "ml_summary": {
            "best_classifier": clf_report.get("best_model_name"),
            "classifier_metrics": clf_report.get("models", []),
            "best_rul_model": rul_report.get("best_model_name"),
            "rul_metrics": rul_report.get("models", []),
        },
    }

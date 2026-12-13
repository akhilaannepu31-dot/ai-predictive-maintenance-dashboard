"""SQLAlchemy database manager, ORM models, CRUD operations, and event logging."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Generator

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    desc,
)
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from config.settings import DATABASE_URL

Base = declarative_base()

_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=_connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    full_name = Column(String(128), nullable=False)
    role = Column(String(64), nullable=False)
    password_hash = Column(String(256), nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class Machine(Base):
    __tablename__ = "machines"

    id = Column(Integer, primary_key=True, index=True)
    machine_id = Column(String(32), unique=True, nullable=False, index=True)
    name = Column(String(128), nullable=False)
    industry_sector = Column(String(64), nullable=False, index=True)
    equipment_type = Column(String(128), nullable=False)
    machine_type = Column(String(8), default="M", nullable=False)  # L, M, H
    location = Column(String(128), nullable=False)
    reference_org = Column(String(128), nullable=False)
    health_status = Column(String(32), default="Healthy", nullable=False)
    availability_pct = Column(Float, default=99.0, nullable=False)
    operating_hours = Column(Float, default=1200.0, nullable=False)
    last_failure_prob = Column(Float, default=0.05, nullable=False)
    last_anomaly_score = Column(Float, default=0.10, nullable=False)
    last_health_index = Column(Float, default=95.0, nullable=False)
    last_data_source = Column(String(32), default="HISTORICAL_DATASET", nullable=False)
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class SensorReading(Base):
    __tablename__ = "sensor_readings"

    id = Column(Integer, primary_key=True, index=True)
    machine_id = Column(String(32), ForeignKey("machines.machine_id"), nullable=False, index=True)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)
    air_temp_k = Column(Float, nullable=False)
    process_temp_k = Column(Float, nullable=False)
    rpm = Column(Float, nullable=False)
    torque_nm = Column(Float, nullable=False)
    tool_wear_min = Column(Float, nullable=False)
    vibration_mm_s = Column(Float, nullable=False)
    pressure_bar = Column(Float, nullable=False)
    operating_hours = Column(Float, nullable=False)
    data_source = Column(String(32), nullable=False)


class PredictionRecord(Base):
    __tablename__ = "prediction_records"

    id = Column(Integer, primary_key=True, index=True)
    machine_id = Column(String(32), ForeignKey("machines.machine_id"), nullable=False, index=True)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)
    model_used = Column(String(64), nullable=False)
    predicted_failure = Column(Integer, nullable=False)
    failure_probability = Column(Float, nullable=False)
    prediction_confidence = Column(Float, nullable=False)
    risk_status = Column(String(32), nullable=False)
    anomaly_score = Column(Float, nullable=False)
    is_anomaly = Column(Boolean, nullable=False)
    health_index = Column(Float, nullable=False)
    top_shap_driver = Column(String(128), nullable=True)
    explanation_summary = Column(Text, nullable=True)
    data_source = Column(String(32), nullable=False)


class MaintenanceRecord(Base):
    __tablename__ = "maintenance_records"

    id = Column(Integer, primary_key=True, index=True)
    machine_id = Column(String(32), ForeignKey("machines.machine_id"), nullable=False, index=True)
    priority = Column(String(32), nullable=False)
    status = Column(String(32), default="Scheduled", nullable=False)
    recommended_action = Column(Text, nullable=False)
    assigned_to = Column(String(64), nullable=True)
    scheduled_date = Column(String(32), nullable=False)
    completed_date = Column(String(32), nullable=True)
    estimated_cost_usd = Column(Float, default=0.0, nullable=False)
    downtime_hours = Column(Float, default=0.0, nullable=False)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class SystemEvent(Base):
    __tablename__ = "system_events"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)
    event_type = Column(String(64), nullable=False)
    actor = Column(String(64), nullable=False)
    machine_id = Column(String(32), nullable=True)
    severity = Column(String(32), default="INFO", nullable=False)
    details = Column(Text, nullable=False)


def init_db() -> None:
    """Create all database tables if they do not exist."""
    Base.metadata.create_all(bind=engine)


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """Provide a transactional SQLAlchemy session scope."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def log_system_event(
    session: Session,
    event_type: str,
    actor: str,
    details: str,
    severity: str = "INFO",
    machine_id: str | None = None,
) -> None:
    """Persist an audit trail event."""
    session.add(
        SystemEvent(
            event_type=event_type,
            actor=actor,
            machine_id=machine_id,
            severity=severity,
            details=details,
        )
    )


def save_sensor_and_prediction(
    session: Session,
    sensor_payload: dict[str, Any],
    prediction: dict[str, Any],
) -> PredictionRecord:
    """Store validated sensor telemetry, prediction output, and update machine status."""
    machine_id = sensor_payload["machine_id"]
    data_source = sensor_payload.get("data_source", "SIMULATED_DEMO")

    reading = SensorReading(
        machine_id=machine_id,
        air_temp_k=float(sensor_payload["air_temp_k"]),
        process_temp_k=float(sensor_payload["process_temp_k"]),
        rpm=float(sensor_payload["rpm"]),
        torque_nm=float(sensor_payload["torque_nm"]),
        tool_wear_min=float(sensor_payload["tool_wear_min"]),
        vibration_mm_s=float(sensor_payload.get("vibration_mm_s", 2.5)),
        pressure_bar=float(sensor_payload.get("pressure_bar", 6.0)),
        operating_hours=float(sensor_payload.get("operating_hours", 1000.0)),
        data_source=data_source,
    )
    session.add(reading)

    shap_info = prediction.get("shap_explanation") or {}
    top_contribs = shap_info.get("top_contributions") or []
    top_driver = top_contribs[0]["label"] if top_contribs else None
    expl_text = shap_info.get("engineer_explanation")

    pred_rec = PredictionRecord(
        machine_id=machine_id,
        model_used=prediction["model_used"],
        predicted_failure=int(prediction["predicted_failure"]),
        failure_probability=float(prediction["failure_probability"]),
        prediction_confidence=float(prediction["prediction_confidence"]),
        risk_status=prediction["risk_status"],
        anomaly_score=float(prediction["anomaly_score"]),
        is_anomaly=bool(prediction["is_anomaly"]),
        health_index=float(prediction["health_index"]),
        top_shap_driver=top_driver,
        explanation_summary=expl_text,
        data_source=data_source,
    )
    session.add(pred_rec)

    machine = session.query(Machine).filter(Machine.machine_id == machine_id).first()
    if machine is not None:
        machine.health_status = prediction["risk_status"]
        machine.last_failure_prob = float(prediction["failure_probability"])
        machine.last_anomaly_score = float(prediction["anomaly_score"])
        machine.last_health_index = float(prediction["health_index"])
        machine.operating_hours = float(sensor_payload.get("operating_hours", machine.operating_hours))
        machine.last_data_source = data_source
        machine.updated_at = datetime.now(timezone.utc)

    if prediction["risk_status"] == "Critical" or prediction["is_anomaly"]:
        log_system_event(
            session,
            event_type="RISK_ALERT",
            actor="AI_INFERENCE_ENGINE",
            machine_id=machine_id,
            severity="CRITICAL" if prediction["risk_status"] == "Critical" else "WARNING",
            details=(
                f"{machine_id} status={prediction['risk_status']}, "
                f"fail_prob={prediction['failure_probability']:.2%}, "
                f"anomaly_score={prediction['anomaly_score']:.2f} [{data_source}]"
            ),
        )

    return pred_rec


def get_recent_readings(session: Session, machine_id: str, limit: int = 50) -> list[SensorReading]:
    """Fetch recent sensor readings for a machine in chronological order."""
    rows = (
        session.query(SensorReading)
        .filter(SensorReading.machine_id == machine_id)
        .order_by(desc(SensorReading.id))
        .limit(limit)
        .all()
    )
    return list(reversed(rows))

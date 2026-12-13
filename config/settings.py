"""Central configuration and domain constants for the Intelligent Predictive Maintenance System."""

from __future__ import annotations

import os
from pathlib import Path

# Base paths
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
DB_DIR: Path = DATA_DIR / "database"
MODELS_DIR: Path = BASE_DIR / "models" / "artifacts"

for _dir in (RAW_DATA_DIR, PROCESSED_DATA_DIR, DB_DIR, MODELS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Database & Security (loaded from environment variables when provided)
DATABASE_URL: str = os.getenv(
    "PM_DATABASE_URL",
    f"sqlite:///{(DB_DIR / 'predictive_maintenance.db').as_posix()}",
)
AUTH_SECRET_KEY: str = os.getenv(
    "PM_SECRET_KEY",
    "industrial-ai-predictive-maintenance-dev-secret-change-in-prod",
)
API_BASE_URL: str = os.getenv("PM_API_URL", "http://127.0.0.1:8000")

# MQTT Configuration
MQTT_BROKER_HOST: str = os.getenv("PM_MQTT_HOST", "localhost")
MQTT_BROKER_PORT: int = int(os.getenv("PM_MQTT_PORT", "1883"))
MQTT_TOPIC_PREFIX: str = os.getenv("PM_MQTT_TOPIC", "factory/sensors")

# Official Dataset URLs
AI4I_OFFICIAL_URL: str = (
    "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
)
AI4I_DIRECT_CSV_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
)
# NASA C-MAPSS mirrors (official NASA repository zip or public academic mirrors)
CMAPSS_URLS: list[str] = [
    "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
    "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/train_FD001.txt",
    "https://raw.githubusercontent.com/biswajitsahoo1111/rul_codes_open/master/notebooks/data/CMAPSSData.zip",
]

# Risk Classification Thresholds (failure probability)
RISK_WARNING_THRESHOLD: float = 0.30
RISK_CRITICAL_THRESHOLD: float = 0.65

# Supported User Roles and Permissions
ROLES: dict[str, dict] = {
    "Maintenance Engineer": {
        "description": "Monitor machine health, receive alerts, review failure predictions and maintenance recommendations.",
        "pages": [
            "AI Command Center",
            "Live Machine Monitoring",
            "Failure Prediction",
            "Anomaly Detection",
            "Maintenance Management",
        ],
    },
    "Factory Manager": {
        "description": "Monitor all machines, view factory performance, check maintenance priorities, and generate reports.",
        "pages": [
            "AI Command Center",
            "Live Machine Monitoring",
            "Failure Prediction",
            "Predictive Analytics",
            "Maintenance Management",
            "Industry Analytics",
        ],
    },
    "Data Analyst": {
        "description": "Analyse sensor data, compare machine performance, view historical trends and analytical reports.",
        "pages": [
            "AI Command Center",
            "Anomaly Detection",
            "Predictive Analytics",
            "Industry Analytics",
        ],
    },
    "AI Engineer": {
        "description": "Monitor model performance, compare ML algorithms, inspect SHAP explanations, and evaluate predictions.",
        "pages": [
            "AI Command Center",
            "Live Machine Monitoring",
            "Failure Prediction",
            "Anomaly Detection",
            "Explainable AI",
            "Predictive Analytics",
            "Maintenance Management",
            "Industry Analytics",
        ],
    },
}

# Real-world Target Industry Sectors
INDUSTRY_SECTORS: dict[str, dict] = {
    "Automobile Manufacturing": {
        "equipment_types": [
            "Industrial Motor",
            "Robotic Welding Arm",
            "Assembly Line Press",
            "Powertrain Test Engine",
        ],
        "reference_organizations": ["Tata Motors", "Toyota"],
        "hourly_downtime_cost_usd": 4500.0,
    },
    "Power Plants": {
        "equipment_types": [
            "Steam Turbine",
            "Synchronous Generator",
            "High-Voltage Induction Motor",
            "Boiler Feed Pump",
        ],
        "reference_organizations": ["NTPC", "Siemens Energy"],
        "hourly_downtime_cost_usd": 8200.0,
    },
    "Oil and Gas": {
        "equipment_types": [
            "Centrifugal Pipeline Pump",
            "Gas Reinjection Compressor",
            "Offshore Wellhead Valve Actuator",
            "Process Chiller Drive",
        ],
        "reference_organizations": ["ONGC", "Shell"],
        "hourly_downtime_cost_usd": 9500.0,
    },
    "Pharmaceuticals": {
        "equipment_types": [
            "Tablet Compression Machine",
            "Cleanroom HVAC Drive Motor",
            "Bioreactor Agitator",
            "Blister Packaging Unit",
        ],
        "reference_organizations": ["Dr. Reddy's Laboratories", "Sun Pharma"],
        "hourly_downtime_cost_usd": 5200.0,
    },
    "Aerospace": {
        "equipment_types": [
            "Turbofan Test Engine",
            "Autoclave Composite Press",
            "5-Axis CNC Wing Mill",
            "Hydraulic Flight Test Rig",
        ],
        "reference_organizations": ["GE Aerospace", "Airbus"],
        "hourly_downtime_cost_usd": 11000.0,
    },
}

# Canonical Sensor Bounds for Validation
SENSOR_BOUNDS: dict[str, tuple[float, float]] = {
    "air_temp_k": (250.0, 360.0),
    "process_temp_k": (260.0, 380.0),
    "rpm": (500.0, 4000.0),
    "torque_nm": (0.0, 150.0),
    "tool_wear_min": (0.0, 400.0),
    "vibration_mm_s": (0.0, 50.0),
    "pressure_bar": (0.5, 250.0),
    "operating_hours": (0.0, 100000.0),
}

"""Database seeding script for default RBAC users, industrial fleet, and initial baseline."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import pandas as pd

from config.settings import PROCESSED_DATA_DIR
from src.database.db_manager import (
    Machine,
    MaintenanceRecord,
    User,
    get_db_session,
    init_db,
    log_system_event,
    save_sensor_and_prediction,
)
from src.ml.inference_service import get_inference_service
from src.utils.security import hash_password

logger = logging.getLogger(__name__)

DEFAULT_USERS = [
    ("engineer", "Arjun Mehta", "Maintenance Engineer", "Maint@2026"),
    ("manager", "Priya Sharma", "Factory Manager", "Factory@2026"),
    ("analyst", "Rohan Kapoor", "Data Analyst", "Analyst@2026"),
    ("ai_engineer", "Dr. Kavya Nair", "AI Engineer", "AIEng@2026"),
]

# 15 Industrial machines across the 5 target sectors
FLEET_CATALOG = [
    ("AUTO-MTR-01", "Stamping Press Drive Motor", "Automobile Manufacturing", "Industrial Motor", "H", "Pune Assembly Bay A", "Tata Motors / Toyota (Target Sector)"),
    ("AUTO-ROB-02", "Body-in-White Welding Robot", "Automobile Manufacturing", "Robotic Welding Arm", "M", "Pune Weld Line 3", "Tata Motors / Toyota (Target Sector)"),
    ("AUTO-ENG-03", "Powertrain Dyno Test Rig", "Automobile Manufacturing", "Powertrain Test Engine", "H", "Engine Validation Lab", "Tata Motors / Toyota (Target Sector)"),
    ("PWR-TRB-01", "HP Steam Turbine Unit-1", "Power Plants", "Steam Turbine", "H", "Thermal Block 1", "NTPC / Siemens Energy (Target Sector)"),
    ("PWR-GEN-02", "Synchronous Generator G2", "Power Plants", "Synchronous Generator", "H", "Turbine Hall B", "NTPC / Siemens Energy (Target Sector)"),
    ("PWR-MTR-03", "Boiler Feed Pump Motor", "Power Plants", "High-Voltage Induction Motor", "M", "Boiler Aux Bay", "NTPC / Siemens Energy (Target Sector)"),
    ("OIL-PMP-01", "Crude Export Centrifugal Pump", "Oil and Gas", "Centrifugal Pipeline Pump", "H", "Pipeline Booster Station 2", "ONGC / Shell (Target Sector)"),
    ("OIL-CMP-02", "Gas Reinjection Compressor", "Oil and Gas", "Gas Reinjection Compressor", "H", "Offshore Process Deck", "ONGC / Shell (Target Sector)"),
    ("OIL-VLV-03", "Manifold Actuator Assembly", "Oil and Gas", "Valve Actuator Drive", "L", "Refinery Sector C", "ONGC / Shell (Target Sector)"),
    ("PHM-TAB-01", "Rotary Tablet Press TP-40", "Pharmaceuticals", "Tablet Compression Machine", "M", "OSD Cleanroom Line 1", "Dr. Reddy's / Sun Pharma (Target Sector)"),
    ("PHM-HVC-02", "ISO-5 Cleanroom AHU Motor", "Pharmaceuticals", "Cleanroom HVAC Drive Motor", "L", "Sterile Wing North", "Dr. Reddy's / Sun Pharma (Target Sector)"),
    ("PHM-BIO-03", "Bioreactor Agitator Drive", "Pharmaceuticals", "Bioreactor Agitator", "M", "Biopharma Suite 4", "Dr. Reddy's / Sun Pharma (Target Sector)"),
    ("AER-TRB-01", "Turbofan Core Test Cell", "Aerospace", "Turbofan Test Engine", "H", "Propulsion Test Stand 1", "GE Aerospace / Airbus (Target Sector)"),
    ("AER-CNC-02", "5-Axis Wing Spar Mill", "Aerospace", "5-Axis CNC Wing Mill", "H", "Airframe Machining Bay", "GE Aerospace / Airbus (Target Sector)"),
    ("AER-HYD-03", "Landing Gear Hydraulic Rig", "Aerospace", "Hydraulic Flight Test Rig", "M", "Structural Test Hangar", "GE Aerospace / Airbus (Target Sector)"),
]


def seed_database() -> None:
    """Initialize tables and populate users, machines, real AI4I sample readings, and maintenance records."""
    init_db()

    with get_db_session() as session:
        # 1. Seed Users
        for username, full_name, role, password in DEFAULT_USERS:
            if not session.query(User).filter(User.username == username).first():
                session.add(
                    User(
                        username=username,
                        full_name=full_name,
                        role=role,
                        password_hash=hash_password(password),
                    )
                )

        # 2. Seed Machines
        newly_added_machines: list[tuple[str, str]] = []
        for idx, (mid, name, sector, eq_type, mtype, loc, ref_org) in enumerate(FLEET_CATALOG):
            if not session.query(Machine).filter(Machine.machine_id == mid).first():
                avail = round(99.4 - (idx % 4) * 1.1, 1)
                op_hrs = 1250.0 + idx * 340.0
                session.add(
                    Machine(
                        machine_id=mid,
                        name=name,
                        industry_sector=sector,
                        equipment_type=eq_type,
                        machine_type=mtype,
                        location=loc,
                        reference_org=ref_org,
                        availability_pct=avail,
                        operating_hours=op_hrs,
                        last_data_source="HISTORICAL_DATASET",
                    )
                )
                newly_added_machines.append((mid, mtype))

        session.flush()

        # 3. Run real ML inference on sampled AI4I 2020 test rows to seed initial fleet state
        if newly_added_machines:
            test_csv = PROCESSED_DATA_DIR / "ai4i_test.csv"
            inference = get_inference_service()

            if test_csv.exists():
                test_df = pd.read_csv(test_csv)
                failures = test_df[test_df["Machine failure"] == 1]
                healthy = test_df[test_df["Machine failure"] == 0]
            else:
                failures = pd.DataFrame()
                healthy = pd.DataFrame()

            for idx, (mid, mtype) in enumerate(newly_added_machines):
                # Pick mix of actual historical failure rows and healthy rows so fleet shows realistic states
                if not failures.empty and idx in {2, 6, 12}:
                    row = failures.iloc[idx % len(failures)]
                    vib, pres = 8.3, 9.6
                elif not failures.empty and idx in {1, 4, 9, 13}:
                    # Borderline elevated stress sample from dataset
                    high_wear = healthy[healthy["Tool wear (min)"] > 175]
                    src = high_wear if not high_wear.empty else healthy
                    row = src.iloc[idx % len(src)]
                    vib, pres = 5.4, 7.4
                elif not healthy.empty:
                    row = healthy.iloc[(idx * 17) % len(healthy)]
                    vib, pres = 2.1 + (idx % 3) * 0.4, 6.1
                else:
                    continue

                payload = {
                    "machine_id": mid,
                    "machine_type": mtype,
                    "air_temp_k": float(row["Air temperature (K)"]),
                    "process_temp_k": float(row["Process temperature (K)"]),
                    "rpm": float(row["Rotational speed (rpm)"]),
                    "torque_nm": float(row["Torque (Nm)"]),
                    "tool_wear_min": float(row["Tool wear (min)"]),
                    "vibration_mm_s": vib,
                    "pressure_bar": pres,
                    "operating_hours": 1250.0 + idx * 340.0,
                    "data_source": "HISTORICAL_DATASET",
                }
                pred = inference.predict(payload, include_shap=True)
                save_sensor_and_prediction(session, payload, pred)

        # 4. Seed Maintenance History & Scheduled Inspections if empty
        if session.query(MaintenanceRecord).count() == 0:
            today = datetime.now(timezone.utc).date()
            seed_maint = [
                ("AUTO-ENG-03", "High / Immediate Review", "Pending Inspection", "Inspect torque load coupling and review elevated failure risk score.", "Arjun Mehta", str(today), None, 1850.0, 4.5, "Flagged from historical stress profile."),
                ("OIL-PMP-01", "High / Immediate Review", "Scheduled", "Schedule bearing vibration & seal inspection before continuous run.", "Arjun Mehta", str(today + timedelta(days=1)), None, 2400.0, 6.0, "High mechanical torque & thermal load observed."),
                ("AER-TRB-01", "High / Immediate Review", "In Progress", "Verify turbine thermal cooling differential and shaft speed stability.", "Arjun Mehta", str(today), None, 3900.0, 5.0, "Propulsion stand preventive inspection underway."),
                ("PWR-GEN-02", "Medium / Preventive", "Scheduled", "Increase sensor polling and inspect component wear margin.", "Arjun Mehta", str(today + timedelta(days=3)), None, 1100.0, 2.5, "Preventive wear check."),
                ("AUTO-MTR-01", "Low / Routine", "Completed", "Routine lubrication, alignment check, and thermal camera sweep.", "Arjun Mehta", str(today - timedelta(days=12)), str(today - timedelta(days=12)), 480.0, 1.5, "Completed with normal baseline post-check."),
                ("PHM-TAB-01", "Low / Routine", "Completed", "Tooling inspection and cleanroom drive calibration.", "Arjun Mehta", str(today - timedelta(days=8)), str(today - timedelta(days=8)), 620.0, 2.0, "All parameters nominal."),
            ]
            for mid, prio, status, action, assignee, sdate, cdate, cost, dt_hrs, notes in seed_maint:
                session.add(
                    MaintenanceRecord(
                        machine_id=mid,
                        priority=prio,
                        status=status,
                        recommended_action=action,
                        assigned_to=assignee,
                        scheduled_date=sdate,
                        completed_date=cdate,
                        estimated_cost_usd=cost,
                        downtime_hours=dt_hrs,
                        notes=notes,
                    )
                )

            log_system_event(
                session,
                event_type="SYSTEM_SEED",
                actor="SYSTEM",
                severity="INFO",
                details="Initialized industrial fleet, RBAC users, and baseline ML predictions.",
            )

    logger.info("Database seeded successfully.")

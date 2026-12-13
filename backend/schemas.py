"""Pydantic validation schemas for the Predictive Maintenance FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=3, max_length=128)


class SensorInput(BaseModel):
    machine_id: str = Field(..., min_length=2, max_length=32)
    machine_type: Literal["L", "M", "H"] = "M"
    air_temp_k: float = Field(..., ge=250.0, le=360.0)
    process_temp_k: float = Field(..., ge=260.0, le=380.0)
    rpm: float = Field(..., gt=0.0, le=5000.0)
    torque_nm: float = Field(..., ge=0.0, le=200.0)
    tool_wear_min: float = Field(..., ge=0.0, le=500.0)
    vibration_mm_s: float = Field(default=2.5, ge=0.0, le=50.0)
    pressure_bar: float = Field(default=6.0, ge=0.1, le=250.0)
    operating_hours: float = Field(default=1000.0, ge=0.0, le=200000.0)
    data_source: Literal["SIMULATED_DEMO", "IOT_HARDWARE_MQTT", "MANUAL_INSPECTION", "HISTORICAL_DATASET"] = (
        "MANUAL_INSPECTION"
    )
    include_shap: bool = True

    @model_validator(mode="after")
    def validate_thermal_physics(self) -> "SensorInput":
        if self.process_temp_k < self.air_temp_k - 5.0:
            raise ValueError("process_temp_k cannot be more than 5K below air_temp_k.")
        return self


class SimulationTickRequest(BaseModel):
    machine_id: str = Field(..., min_length=2, max_length=32)
    health_mode: Literal["normal", "degrading", "critical"] = "normal"
    inject_fault: bool = False


class MaintenanceCreateRequest(BaseModel):
    machine_id: str = Field(..., min_length=2, max_length=32)
    priority: str = Field(..., min_length=3, max_length=32)
    recommended_action: str = Field(..., min_length=5, max_length=500)
    assigned_to: str = Field(default="Arjun Mehta", max_length=64)
    scheduled_date: str = Field(..., min_length=8, max_length=32)
    estimated_cost_usd: float = Field(default=500.0, ge=0.0)
    downtime_hours: float = Field(default=2.0, ge=0.0)
    notes: str | None = None


class MaintenanceUpdateRequest(BaseModel):
    status: Literal["Scheduled", "In Progress", "Completed", "Pending Inspection"]
    notes: str | None = None

"""Real-time industrial sensor simulator for live demonstration (clearly tagged SIMULATED)."""

from __future__ import annotations

import random
from datetime import datetime, timezone
from typing import Any


class SensorSimulator:
    """Generates continuous, physically plausible sensor telemetry for demonstration machines.

    All outputs are explicitly labeled data_source='SIMULATED_DEMO' so simulated live
    streams are never confused with physical IoT hardware or historical dataset rows.
    """

    def __init__(self) -> None:
        self._rng = random.Random(42)
        self._machine_state: dict[str, dict[str, float]] = {}

    def _init_state(self, machine_id: str, health_mode: str = "normal") -> dict[str, float]:
        if health_mode == "degrading":
            state = {
                "air_temp_k": 302.5,
                "process_temp_k": 311.0,
                "rpm": 1340.0,
                "torque_nm": 56.0,
                "tool_wear_min": 195.0,
                "vibration_mm_s": 5.8,
                "pressure_bar": 7.6,
                "operating_hours": 4120.0,
            }
        elif health_mode == "critical":
            state = {
                "air_temp_k": 304.2,
                "process_temp_k": 312.3,
                "rpm": 1280.0,
                "torque_nm": 65.5,
                "tool_wear_min": 225.0,
                "vibration_mm_s": 8.4,
                "pressure_bar": 9.8,
                "operating_hours": 5890.0,
            }
        else:
            state = {
                "air_temp_k": 298.8,
                "process_temp_k": 309.2,
                "rpm": 1520.0,
                "torque_nm": 38.5,
                "tool_wear_min": 65.0,
                "vibration_mm_s": 2.1,
                "pressure_bar": 6.2,
                "operating_hours": 1450.0,
            }
        self._machine_state[machine_id] = state
        return state

    def next_reading(
        self,
        machine_id: str,
        machine_type: str = "M",
        health_mode: str = "normal",
        inject_fault: bool = False,
    ) -> dict[str, Any]:
        """Advance simulated machine state by one tick and return validated sensor reading."""
        if machine_id not in self._machine_state:
            self._init_state(machine_id, health_mode)
        st = self._machine_state[machine_id]

        # Drift slightly based on mode
        if inject_fault or health_mode == "critical":
            st["air_temp_k"] = min(306.0, st["air_temp_k"] + self._rng.uniform(-0.1, 0.35))
            st["process_temp_k"] = min(314.5, st["process_temp_k"] + self._rng.uniform(-0.1, 0.25))
            st["rpm"] = max(1120.0, st["rpm"] + self._rng.uniform(-25.0, 10.0))
            st["torque_nm"] = min(76.0, st["torque_nm"] + self._rng.uniform(-0.5, 1.8))
            st["tool_wear_min"] = min(255.0, st["tool_wear_min"] + self._rng.uniform(0.5, 2.0))
            st["vibration_mm_s"] = min(12.5, st["vibration_mm_s"] + self._rng.uniform(-0.2, 0.6))
            st["pressure_bar"] = min(14.0, st["pressure_bar"] + self._rng.uniform(-0.2, 0.3))
        elif health_mode == "degrading":
            st["air_temp_k"] = max(296.0, min(305.0, st["air_temp_k"] + self._rng.uniform(-0.15, 0.2)))
            st["process_temp_k"] = max(307.0, min(313.5, st["process_temp_k"] + self._rng.uniform(-0.15, 0.2)))
            st["rpm"] = max(1220.0, min(1650.0, st["rpm"] + self._rng.uniform(-18.0, 14.0)))
            st["torque_nm"] = max(35.0, min(68.0, st["torque_nm"] + self._rng.uniform(-0.8, 1.1)))
            st["tool_wear_min"] = min(240.0, st["tool_wear_min"] + self._rng.uniform(0.3, 1.0))
            st["vibration_mm_s"] = max(1.8, min(9.5, st["vibration_mm_s"] + self._rng.uniform(-0.2, 0.3)))
            st["pressure_bar"] = max(4.5, min(11.0, st["pressure_bar"] + self._rng.uniform(-0.15, 0.15)))
        else:
            st["air_temp_k"] = max(295.0, min(301.5, st["air_temp_k"] + self._rng.uniform(-0.2, 0.2)))
            st["process_temp_k"] = max(306.0, min(311.5, st["process_temp_k"] + self._rng.uniform(-0.2, 0.2)))
            st["rpm"] = max(1380.0, min(1780.0, st["rpm"] + self._rng.uniform(-18.0, 18.0)))
            st["torque_nm"] = max(22.0, min(48.0, st["torque_nm"] + self._rng.uniform(-1.2, 1.2)))
            st["tool_wear_min"] = (st["tool_wear_min"] + self._rng.uniform(0.1, 0.4)) % 150.0
            st["vibration_mm_s"] = max(0.9, min(3.8, st["vibration_mm_s"] + self._rng.uniform(-0.15, 0.15)))
            st["pressure_bar"] = max(5.0, min(7.5, st["pressure_bar"] + self._rng.uniform(-0.1, 0.1)))

        st["operating_hours"] += 0.25

        return {
            "machine_id": machine_id,
            "machine_type": machine_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "air_temp_k": round(st["air_temp_k"], 2),
            "process_temp_k": round(st["process_temp_k"], 2),
            "rpm": round(st["rpm"], 1),
            "torque_nm": round(st["torque_nm"], 2),
            "tool_wear_min": round(st["tool_wear_min"], 1),
            "vibration_mm_s": round(st["vibration_mm_s"], 2),
            "pressure_bar": round(st["pressure_bar"], 2),
            "operating_hours": round(st["operating_hours"], 2),
            "data_source": "SIMULATED_DEMO",
        }

    def reset_machine(self, machine_id: str, health_mode: str = "normal") -> dict[str, float]:
        """Reset a simulated machine's internal state to the requested baseline."""
        return self._init_state(machine_id, health_mode)

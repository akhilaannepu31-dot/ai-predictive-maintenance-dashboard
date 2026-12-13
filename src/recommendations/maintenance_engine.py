"""Data-driven maintenance recommendation engine (advisory, non-diagnostic)."""

from __future__ import annotations

from typing import Any


def generate_recommendations(
    sensor_payload: dict[str, Any],
    prediction: dict[str, Any],
) -> dict[str, Any]:
    """Generate advisory maintenance recommendations from sensor readings, ML risk, and SHAP.

    Recommendations are decision-support advisories based on observed telemetry and
    model outputs, NOT confirmed root-cause diagnoses of hardware faults.
    """
    risk_status: str = prediction["risk_status"]
    fail_prob: float = float(prediction["failure_probability"])
    anomaly_score: float = float(prediction["anomaly_score"])
    is_anomaly: bool = bool(prediction["is_anomaly"])

    air_t = float(sensor_payload["air_temp_k"])
    proc_t = float(sensor_payload["process_temp_k"])
    temp_diff = proc_t - air_t
    rpm = float(sensor_payload["rpm"])
    torque = float(sensor_payload["torque_nm"])
    tool_wear = float(sensor_payload["tool_wear_min"])
    vibration = float(sensor_payload.get("vibration_mm_s", 2.5))
    pressure = float(sensor_payload.get("pressure_bar", 6.0))

    actions: list[str] = []

    if risk_status == "Critical" or fail_prob >= 0.65:
        priority = "High / Immediate Review"
        summary = (
            f"Model estimates elevated failure risk ({fail_prob:.1%}). "
            "Recommend prompt engineering inspection before next production run."
        )
        actions.append("Schedule immediate preventive inspection and verify safety interlocks.")
    elif risk_status == "Warning" or is_anomaly:
        priority = "Medium / Preventive"
        summary = (
            f"Indicative warning condition detected (risk {fail_prob:.1%}, "
            f"anomaly score {anomaly_score:.2f}). Increase monitoring frequency."
        )
        actions.append("Increase sensor polling frequency and plan preventive maintenance check.")
    else:
        priority = "Low / Routine"
        summary = (
            f"Observed telemetry aligns with normal operating baseline (risk {fail_prob:.1%}). "
            "Continue standard preventive schedule."
        )
        actions.append("Continue routine condition monitoring under existing schedule.")

    # Parameter-specific observations (strictly grounded in actual reading values)
    if proc_t >= 312.0 or temp_diff <= 8.6:
        actions.append(
            f"Check thermal dissipation and cooling flow (Process Temp: {proc_t:.1f} K, "
            f"Delta-T: {temp_diff:.1f} K)."
        )
    if vibration >= 4.5:
        actions.append(
            f"Review elevated vibration readings ({vibration:.2f} mm/s); "
            "inspect mounting, shaft balance, or bearing condition."
        )
    if torque >= 52.0 or (torque * rpm * 2 * 3.14159 / 60.0) > 9000.0:
        actions.append(
            f"Inspect mechanical load and drive train (Torque: {torque:.1f} Nm, RPM: {rpm:.0f})."
        )
    if tool_wear >= 180.0:
        actions.append(
            f"Evaluate consumable/tool wear level ({tool_wear:.0f} min cumulative wear) "
            "for upcoming replacement window."
        )
    if pressure < 3.0 or pressure > 18.0:
        actions.append(
            f"Verify hydraulic/pneumatic pressure regulator and line seals ({pressure:.2f} bar)."
        )
    if is_anomaly and anomaly_score >= 0.65:
        actions.append(
            "Unusual multivariate operating pattern flagged by Isolation Forest — "
            "cross-check sensor calibration and operating mode."
        )

    # Include top SHAP factor reference if available
    shap_info = prediction.get("shap_explanation") or {}
    top_contribs = shap_info.get("top_contributions") or []
    positive_drivers = [c["label"] for c in top_contribs if c.get("shap_value", 0) > 0][:2]
    if positive_drivers:
        actions.append(
            f"Key model risk contributors to review: {', '.join(positive_drivers)}."
        )

    return {
        "priority": priority,
        "advisory_summary": summary,
        "recommended_actions": actions,
        "disclaimer": (
            "Advisory notice: Generated from ML risk scores and sensor thresholds; "
            "physical inspection by a qualified engineer is required to confirm any fault."
        ),
    }

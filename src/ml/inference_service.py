"""Unified real-time ML inference service combining classification, anomaly, and SHAP."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config.settings import (
    MODELS_DIR,
    RISK_CRITICAL_THRESHOLD,
    RISK_WARNING_THRESHOLD,
)
from src.data_pipeline.preprocessing import AI4I_FEATURE_COLS, engineer_ai4i_features
from src.ml.anomaly_detector import score_anomaly
from src.ml.explainability import build_shap_explainer, explain_single_prediction


class PredictiveInferenceService:
    """Loads trained ML artifacts and executes unified predictive maintenance inference."""

    def __init__(self) -> None:
        self.scaler = joblib.load(MODELS_DIR / "scaler.joblib")
        self.best_classifier = joblib.load(MODELS_DIR / "best_classifier.joblib")
        self.iso_forest = joblib.load(MODELS_DIR / "isolation_forest.joblib")

        self.classification_report = json.loads(
            (MODELS_DIR / "classification_report.json").read_text(encoding="utf-8")
        )
        self.anomaly_report = json.loads(
            (MODELS_DIR / "anomaly_report.json").read_text(encoding="utf-8")
        )
        self.best_model_name: str = self.classification_report["best_model_name"]

        bg_path = MODELS_DIR / "shap_eval_features.csv"
        bg_df = pd.read_csv(bg_path) if bg_path.exists() else pd.DataFrame(columns=AI4I_FEATURE_COLS)
        self.explainer = build_shap_explainer(self.best_classifier, self.best_model_name, bg_df)

    def _build_feature_frames(self, sensor_payload: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Convert raw sensor dict into engineered unscaled and scaled single-row DataFrames."""
        row = {
            "Type": sensor_payload.get("machine_type", "M"),
            "Air temperature [K]": float(sensor_payload["air_temp_k"]),
            "Process temperature [K]": float(sensor_payload["process_temp_k"]),
            "Rotational speed [rpm]": float(sensor_payload["rpm"]),
            "Torque [Nm]": float(sensor_payload["torque_nm"]),
            "Tool wear [min]": float(sensor_payload["tool_wear_min"]),
        }
        raw_df = pd.DataFrame([row])
        featured_df = engineer_ai4i_features(raw_df)[AI4I_FEATURE_COLS]
        scaled_df = pd.DataFrame(
            self.scaler.transform(featured_df),
            columns=AI4I_FEATURE_COLS,
        )
        return featured_df, scaled_df

    @staticmethod
    def classify_risk(failure_prob: float) -> str:
        """Map failure probability to Healthy, Warning, or Critical status."""
        if failure_prob >= RISK_CRITICAL_THRESHOLD:
            return "Critical"
        if failure_prob >= RISK_WARNING_THRESHOLD:
            return "Warning"
        return "Healthy"

    def predict(self, sensor_payload: dict[str, Any], include_shap: bool = True) -> dict[str, Any]:
        """Run failure prediction, anomaly scoring, and optional SHAP explanation."""
        featured_df, scaled_df = self._build_feature_frames(sensor_payload)
        model_input = scaled_df if self.best_model_name == "Logistic Regression" else featured_df

        probs = self.best_classifier.predict_proba(model_input)[0]
        failure_prob = float(probs[1])
        predicted_failure = int(failure_prob >= 0.5)
        # Confidence reflects distance from the 0.5 decision boundary mapped to [0.5, 1.0]
        prediction_confidence = float(max(failure_prob, 1.0 - failure_prob))
        risk_status = self.classify_risk(failure_prob)

        anomaly_score, is_anomaly, anomaly_severity = score_anomaly(
            self.iso_forest, scaled_df, self.anomaly_report
        )

        # Incorporate auxiliary sensors (vibration, pressure) as transparent rule-based checks
        vibration = float(sensor_payload.get("vibration_mm_s", 2.5))
        pressure = float(sensor_payload.get("pressure_bar", 6.0))
        aux_flags: list[str] = []
        if vibration >= 7.1:
            aux_flags.append(f"Elevated vibration ({vibration:.2f} mm/s >= 7.1 mm/s ISO alarm)")
        elif vibration >= 4.5:
            aux_flags.append(f"Moderate vibration rise ({vibration:.2f} mm/s)")
        if pressure < 3.0 or pressure > 18.0:
            aux_flags.append(f"Out-of-band pressure ({pressure:.2f} bar)")

        # Escalate status to Warning if auxiliary sensors or Isolation Forest detect unusual behavior
        if risk_status == "Healthy" and (is_anomaly or len(aux_flags) > 0):
            risk_status = "Warning"

        shap_result = (
            explain_single_prediction(self.explainer, model_input, featured_df.iloc[0])
            if include_shap
            else None
        )

        health_index = round(
            float(np.clip((1.0 - 0.7 * failure_prob - 0.3 * anomaly_score) * 100.0, 5.0, 100.0)),
            1,
        )

        return {
            "model_used": self.best_model_name,
            "predicted_failure": predicted_failure,
            "failure_probability": round(failure_prob, 4),
            "prediction_confidence": round(prediction_confidence, 4),
            "risk_status": risk_status,
            "health_index": health_index,
            "anomaly_score": anomaly_score,
            "is_anomaly": is_anomaly,
            "anomaly_severity": anomaly_severity,
            "auxiliary_sensor_notes": aux_flags,
            "shap_explanation": shap_result,
            "engineered_features": {
                k: round(float(v), 3) for k, v in featured_df.iloc[0].to_dict().items()
            },
        }


@lru_cache(maxsize=1)
def get_inference_service() -> PredictiveInferenceService:
    """Return cached singleton instance of PredictiveInferenceService."""
    return PredictiveInferenceService()

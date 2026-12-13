"""Explainable AI (SHAP) module for global and per-prediction interpretability."""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from config.settings import MODELS_DIR
from src.data_pipeline.preprocessing import AI4ISplitData

logger = logging.getLogger(__name__)

# Human-readable sensor labels for maintenance engineers
FEATURE_LABELS: dict[str, str] = {
    "Air temperature (K)": "Ambient Air Temperature (K)",
    "Process temperature (K)": "Process Temperature (K)",
    "Rotational speed (rpm)": "Rotational Speed (RPM)",
    "Torque (Nm)": "Shaft Torque (Nm)",
    "Tool wear (min)": "Tool / Component Wear (min)",
    "Type_L": "Machine Duty Class: Low (L)",
    "Type_M": "Machine Duty Class: Medium (M)",
    "Type_H": "Machine Duty Class: High (H)",
    "Temp_diff (K)": "Thermal Gradient (Process - Air Temp)",
    "Power (W)": "Mechanical Power Output (W)",
    "Torque_wear_index": "Torque x Wear Stress Index",
    "Thermal_stress_ratio": "Thermal Stress Ratio",
}


def build_shap_explainer(model: Any, model_name: str, background_df: pd.DataFrame) -> Any:
    """Create the appropriate SHAP explainer for the selected classifier."""
    sample_bg = background_df.sample(min(200, len(background_df)), random_state=42)
    if model_name == "Logistic Regression":
        return shap.LinearExplainer(model, sample_bg)
    return shap.TreeExplainer(model)


def _extract_positive_class_shap(shap_vals: Any) -> np.ndarray:
    """Normalize SHAP output shape across binary TreeExplainer/LinearExplainer versions."""
    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[1], dtype=float)
    else:
        arr = np.asarray(shap_vals, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def generate_global_shap_summary(
    split_data: AI4ISplitData,
    best_model_name: str,
) -> dict[str, Any]:
    """Compute global SHAP importance on held-out test sample and save summary artifacts."""
    best_model = joblib.load(MODELS_DIR / "best_classifier.joblib")
    is_linear = best_model_name == "Logistic Regression"
    X_bg = split_data.X_train_scaled if is_linear else split_data.X_train
    X_eval = (split_data.X_test_scaled if is_linear else split_data.X_test).sample(
        min(400, len(split_data.X_test)), random_state=42
    )

    explainer = build_shap_explainer(best_model, best_model_name, X_bg)
    raw_shap = explainer.shap_values(X_eval)
    shap_matrix = _extract_positive_class_shap(raw_shap)

    mean_abs = np.abs(shap_matrix).mean(axis=0)
    global_importance = {
        feat: round(float(val), 5)
        for feat, val in sorted(
            zip(split_data.feature_names, mean_abs),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    # Persist lightweight SHAP data for instant interactive plotting in Streamlit
    np.save(MODELS_DIR / "shap_eval_values.npy", shap_matrix)
    X_eval.to_csv(MODELS_DIR / "shap_eval_features.csv", index=False)

    summary = {
        "explained_model": best_model_name,
        "sample_size": int(len(X_eval)),
        "global_mean_abs_shap": global_importance,
    }
    (MODELS_DIR / "shap_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Generated global SHAP summary for %s", best_model_name)
    return summary


def explain_single_prediction(
    explainer: Any,
    feature_row: pd.DataFrame,
    raw_feature_values: pd.Series,
    top_k: int = 5,
) -> dict[str, Any]:
    """Compute local SHAP contributions and generate an engineer-friendly explanation."""
    raw_shap = explainer.shap_values(feature_row)
    shap_vec = _extract_positive_class_shap(raw_shap)[0]

    contributions = []
    for feat, sval in zip(feature_row.columns, shap_vec):
        contributions.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "feature_value": round(float(raw_feature_values[feat]), 3),
                "shap_value": round(float(sval), 5),
                "direction": "increases_risk" if sval > 0 else "reduces_risk",
            }
        )

    contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
    top_risk_drivers = [c for c in contributions if c["shap_value"] > 0][:3]

    if top_risk_drivers:
        driver_phrases = [
            f"{c['label']} (value: {c['feature_value']}, +{c['shap_value']:.3f} SHAP impact)"
            for c in top_risk_drivers
        ]
        plain_english = (
            "Failure risk is primarily elevated by: " + "; ".join(driver_phrases) + "."
        )
    else:
        plain_english = (
            "All monitored sensor parameters are currently operating within low-risk bounds "
            "with no strong positive failure drivers."
        )

    return {
        "top_contributions": contributions[:top_k],
        "all_contributions": contributions,
        "engineer_explanation": plain_english,
    }

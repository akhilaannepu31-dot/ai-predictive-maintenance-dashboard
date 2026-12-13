"""Anomaly detection module using Isolation Forest trained on healthy operating baselines."""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from config.settings import MODELS_DIR
from src.data_pipeline.preprocessing import AI4ISplitData

logger = logging.getLogger(__name__)


def train_anomaly_detector(
    split_data: AI4ISplitData,
    contamination: float = 0.035,
) -> dict[str, Any]:
    """Fit Isolation Forest on healthy training samples and calibrate anomaly score thresholds."""
    X_train_scaled = split_data.X_train_scaled
    X_test_scaled = split_data.X_test_scaled
    y_train = split_data.y_train
    y_test = split_data.y_test

    # Fit strictly on normal/healthy training baseline so failures appear out-of-distribution
    healthy_train = X_train_scaled[y_train == 0]

    iso_forest = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        max_samples="auto",
        random_state=42,
        n_jobs=-1,
    )
    iso_forest.fit(healthy_train)

    # Higher raw_score => more anomalous (negate sklearn decision_function)
    train_scores = -iso_forest.decision_function(X_train_scaled)
    test_scores = -iso_forest.decision_function(X_test_scaled)
    test_flags = (iso_forest.predict(X_test_scaled) == -1).astype(int)

    # Calibrate percentile reference bounds on training healthy scores
    healthy_scores = -iso_forest.decision_function(healthy_train)
    p95 = float(np.percentile(healthy_scores, 95))
    p99 = float(np.percentile(healthy_scores, 99))
    min_s = float(healthy_scores.min())
    max_s = float(np.percentile(train_scores, 99.9))

    # Measure how often Isolation Forest flags actual test failures vs healthy test samples
    test_failure_mask = y_test.values == 1
    failure_flagged_rate = float(test_flags[test_failure_mask].mean()) if test_failure_mask.any() else 0.0
    healthy_flagged_rate = float(test_flags[~test_failure_mask].mean()) if (~test_failure_mask).any() else 0.0

    joblib.dump(iso_forest, MODELS_DIR / "isolation_forest.joblib")

    metadata = {
        "model": "Isolation Forest",
        "trained_on_healthy_samples": int(len(healthy_train)),
        "contamination": contamination,
        "threshold_warning_p95": round(p95, 5),
        "threshold_critical_p99": round(p99, 5),
        "score_min": round(min_s, 5),
        "score_max": round(max_s, 5),
        "test_anomalies_detected": int(test_flags.sum()),
        "test_total_samples": int(len(test_flags)),
        "test_failure_anomaly_capture_rate": round(failure_flagged_rate, 4),
        "test_healthy_false_alarm_rate": round(healthy_flagged_rate, 4),
    }
    (MODELS_DIR / "anomaly_report.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    logger.info("Isolation Forest trained and calibrated: %s", metadata)
    return metadata


def score_anomaly(
    iso_forest: IsolationForest,
    X_scaled: pd.DataFrame,
    anomaly_meta: dict[str, Any],
) -> tuple[float, bool, str]:
    """Compute normalized [0, 1] anomaly score, boolean flag, and severity level."""
    raw_score = float(-iso_forest.decision_function(X_scaled)[0])
    is_anomaly = bool(iso_forest.predict(X_scaled)[0] == -1)

    s_min = anomaly_meta.get("score_min", -0.2)
    s_max = anomaly_meta.get("score_max", 0.25)
    denom = max(s_max - s_min, 1e-6)
    norm_score = float(np.clip((raw_score - s_min) / denom, 0.0, 1.0))

    p99 = anomaly_meta.get("threshold_critical_p99", 0.05)
    p95 = anomaly_meta.get("threshold_warning_p95", 0.0)
    if raw_score >= p99:
        severity = "Critical Anomaly"
    elif is_anomaly or raw_score >= p95:
        severity = "Unusual Behaviour"
    else:
        severity = "Normal"

    return round(norm_score, 4), is_anomaly, severity

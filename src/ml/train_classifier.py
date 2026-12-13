"""Machine Learning training, evaluation, and model comparison module."""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from config.settings import MODELS_DIR
from src.data_pipeline.preprocessing import AI4ISplitData

logger = logging.getLogger(__name__)


def _evaluate_binary_model(
    name: str,
    model: Any,
    X_test_input: pd.DataFrame,
    y_test: pd.Series,
    feature_names: list[str],
) -> dict[str, Any]:
    """Compute classification metrics and feature importances on held-out test data."""
    y_pred = model.predict(X_test_input)
    y_prob = model.predict_proba(X_test_input)[:, 1]
    cm = confusion_matrix(y_test, y_pred).tolist()

    if hasattr(model, "feature_importances_"):
        raw_imp = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        raw_imp = np.abs(np.asarray(model.coef_[0], dtype=float))
    else:
        raw_imp = np.zeros(len(feature_names), dtype=float)

    total_imp = raw_imp.sum()
    norm_imp = raw_imp / total_imp if total_imp > 0 else raw_imp
    feature_importance = {
        feat: round(float(val), 5)
        for feat, val in sorted(
            zip(feature_names, norm_imp),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    return {
        "model_name": name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": cm,
        "feature_importance": feature_importance,
    }


def train_and_compare_classifiers(split_data: AI4ISplitData) -> dict[str, Any]:
    """Train Logistic Regression, Random Forest, and XGBoost, then evaluate on test set."""
    X_train = split_data.X_train
    X_test = split_data.X_test
    X_train_scaled = split_data.X_train_scaled
    X_test_scaled = split_data.X_test_scaled
    y_train = split_data.y_train
    y_test = split_data.y_test
    feature_names = split_data.feature_names

    neg_count = int((y_train == 0).sum())
    pos_count = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = neg_count / pos_count

    # 1. Logistic Regression (uses scaled features + balanced class weights)
    lr_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    lr_model.fit(X_train_scaled, y_train)

    # 2. Random Forest Classifier (balanced class weights for high failure recall)
    rf_model = RandomForestClassifier(
        n_estimators=250,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    # 3. XGBoost Classifier (scale_pos_weight calibrated strictly on training target)
    xgb_model = XGBClassifier(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X_train, y_train)

    results = [
        _evaluate_binary_model("Logistic Regression", lr_model, X_test_scaled, y_test, feature_names),
        _evaluate_binary_model("Random Forest", rf_model, X_test, y_test, feature_names),
        _evaluate_binary_model("XGBoost", xgb_model, X_test, y_test, feature_names),
    ]

    # Prioritize Recall heavily (60% Recall + 25% F1 + 15% ROC-AUC) because missed failures are costly
    def _selection_score(m: dict[str, Any]) -> float:
        return 0.60 * m["recall"] + 0.25 * m["f1_score"] + 0.15 * m["roc_auc"]

    best_result = max(results, key=_selection_score)
    best_name = best_result["model_name"]

    model_map = {
        "Logistic Regression": lr_model,
        "Random Forest": rf_model,
        "XGBoost": xgb_model,
    }

    # Persist all trained models, scaler, and test predictions for transparency
    joblib.dump(split_data.scaler, MODELS_DIR / "scaler.joblib")
    joblib.dump(lr_model, MODELS_DIR / "logistic_regression.joblib")
    joblib.dump(rf_model, MODELS_DIR / "random_forest.joblib")
    joblib.dump(xgb_model, MODELS_DIR / "xgboost.joblib")
    joblib.dump(model_map[best_name], MODELS_DIR / "best_classifier.joblib")

    # Save held-out test set sample predictions for dashboard inspection
    best_model = model_map[best_name]
    best_input = X_test_scaled if best_name == "Logistic Regression" else X_test
    test_probs = best_model.predict_proba(best_input)[:, 1]
    test_preds = best_model.predict(best_input)

    test_preview = X_test.copy()
    test_preview["actual_failure"] = y_test.values
    test_preview["predicted_failure"] = test_preds
    test_preview["failure_probability"] = np.round(test_probs, 4)
    test_preview.to_csv(MODELS_DIR / "ai4i_test_predictions.csv", index=False)

    report = {
        "best_model_name": best_name,
        "selection_criterion": "0.60 * Recall + 0.25 * F1-Score + 0.15 * ROC-AUC (Recall-prioritized)",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_failure_rate": round(float(y_train.mean()), 4),
        "test_failure_rate": round(float(y_test.mean()), 4),
        "feature_names": feature_names,
        "models": results,
    }
    (MODELS_DIR / "classification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    logger.info("Classification training complete. Best model: %s", best_name)
    return report

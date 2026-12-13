"""Remaining Useful Life (RUL) estimation module using NASA C-MAPSS FD001."""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from config.settings import MODELS_DIR

logger = logging.getLogger(__name__)


def train_cmapss_rul_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> dict[str, Any]:
    """Train Random Forest & XGBoost regressors on NASA C-MAPSS FD001 and evaluate on last-cycle RUL."""
    X_train = train_df[feature_cols]
    y_train = train_df["RUL"]

    # Standard C-MAPSS benchmark evaluation uses the last observed cycle per test engine unit
    last_cycle_test = test_df.groupby("unit_id").tail(1).reset_index(drop=True)
    X_test_last = last_cycle_test[feature_cols]
    y_test_last = last_cycle_test["RUL"]

    rf_reg = RandomForestRegressor(
        n_estimators=180,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    rf_reg.fit(X_train, y_train)

    xgb_reg = XGBRegressor(
        n_estimators=220,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=-1,
    )
    xgb_reg.fit(X_train, y_train)

    evals = []
    model_map = {"Random Forest Regressor": rf_reg, "XGBoost Regressor": xgb_reg}
    for name, reg in model_map.items():
        preds = np.clip(reg.predict(X_test_last), 0.0, 125.0)
        mae = float(mean_absolute_error(y_test_last, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test_last, preds)))
        r2 = float(r2_score(y_test_last, preds))
        evals.append(
            {
                "model_name": name,
                "mae_cycles": round(mae, 3),
                "rmse_cycles": round(rmse, 3),
                "r2_score": round(r2, 4),
            }
        )

    best_eval = min(evals, key=lambda x: x["rmse_cycles"])
    best_reg = model_map[best_eval["model_name"]]

    joblib.dump(best_reg, MODELS_DIR / "rul_regressor.joblib")
    joblib.dump(feature_cols, MODELS_DIR / "rul_features.joblib")

    # Save per-engine test predictions for visualization
    last_cycle_test["predicted_RUL"] = np.round(
        np.clip(best_reg.predict(X_test_last), 0.0, 125.0), 1
    )
    last_cycle_test[["unit_id", "cycle", "RUL", "predicted_RUL"]].to_csv(
        MODELS_DIR / "cmapss_test_rul_predictions.csv", index=False
    )

    report = {
        "dataset": "NASA C-MAPSS FD001",
        "best_model_name": best_eval["model_name"],
        "rul_cap_cycles": 125,
        "train_cycles": int(len(train_df)),
        "test_engines_evaluated": int(len(last_cycle_test)),
        "models": evals,
        "applicability_note": (
            "RUL estimation is valid ONLY for turbofan/sequential degradation telemetry "
            "matching C-MAPSS cycle structure. Single-snapshot AI4I sensors report failure "
            "risk probability rather than exact RUL cycles."
        ),
    }
    (MODELS_DIR / "rul_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    logger.info("RUL model training complete. Best RUL model: %s", best_eval["model_name"])
    return report

"""Exploratory Data Analysis (EDA) module for AI4I 2020 and NASA C-MAPSS datasets."""

from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd

from config.settings import PROCESSED_DATA_DIR
from src.data_pipeline.preprocessing import AI4I_FAILURE_MODE_COLS, AI4I_TARGET_COL

logger = logging.getLogger(__name__)


def run_ai4i_eda(df: pd.DataFrame, save_json: bool = True) -> dict[str, Any]:
    """Generate comprehensive EDA summary for the AI4I 2020 dataset."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    summary_stats = df[numeric_cols].describe().round(4).to_dict()

    total_rows = len(df)
    failure_count = int(df[AI4I_TARGET_COL].sum())
    failure_rate = round(failure_count / max(total_rows, 1) * 100.0, 3)

    failure_modes = {
        col: int(df[col].sum())
        for col in AI4I_FAILURE_MODE_COLS
        if col in df.columns
    }
    type_distribution = (
        df["Type"].value_counts().to_dict() if "Type" in df.columns else {}
    )
    corr_with_target = (
        df[numeric_cols]
        .corr()[AI4I_TARGET_COL]
        .drop(labels=[AI4I_TARGET_COL], errors="ignore")
        .sort_values(ascending=False)
        .round(4)
        .to_dict()
    )

    eda_report: dict[str, Any] = {
        "dataset": "UCI AI4I 2020 Predictive Maintenance Dataset",
        "total_records": total_rows,
        "failure_count": failure_count,
        "non_failure_count": total_rows - failure_count,
        "failure_rate_pct": failure_rate,
        "failure_mode_breakdown": failure_modes,
        "machine_type_distribution": type_distribution,
        "target_correlations": corr_with_target,
        "summary_statistics": summary_stats,
    }

    if save_json:
        out_path = PROCESSED_DATA_DIR / "ai4i_eda_report.json"
        out_path.write_text(json.dumps(eda_report, indent=2), encoding="utf-8")
        logger.info("Saved AI4I EDA report to %s", out_path)

    return eda_report


def run_cmapss_eda(train_df: pd.DataFrame, save_json: bool = True) -> dict[str, Any]:
    """Generate EDA summary for NASA C-MAPSS FD001 turbofan degradation dataset."""
    unit_lifetimes = train_df.groupby("unit_id")["cycle"].max()
    eda_report: dict[str, Any] = {
        "dataset": "NASA C-MAPSS FD001 Turbofan Engine Degradation",
        "total_cycles": int(len(train_df)),
        "num_engines": int(train_df["unit_id"].nunique()),
        "min_engine_life_cycles": int(unit_lifetimes.min()),
        "max_engine_life_cycles": int(unit_lifetimes.max()),
        "mean_engine_life_cycles": round(float(unit_lifetimes.mean()), 2),
        "median_engine_life_cycles": round(float(unit_lifetimes.median()), 2),
    }

    if save_json:
        out_path = PROCESSED_DATA_DIR / "cmapss_eda_report.json"
        out_path.write_text(json.dumps(eda_report, indent=2), encoding="utf-8")
        logger.info("Saved C-MAPSS EDA report to %s", out_path)

    return eda_report

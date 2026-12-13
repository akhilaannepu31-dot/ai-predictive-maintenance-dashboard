"""Data cleaning, feature engineering, and leak-free train/test splitting."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config.settings import PROCESSED_DATA_DIR

logger = logging.getLogger(__name__)

# Failure mode sub-flags in AI4I 2020 (excluded from model inputs to prevent target leakage!)
AI4I_FAILURE_MODE_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
AI4I_IDENTIFIER_COLS = ["UDI", "Product ID"]
AI4I_TARGET_COL = "Machine failure"

AI4I_NUMERIC_BASE_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

AI4I_FEATURE_COLS = [
    "Air temperature (K)",
    "Process temperature (K)",
    "Rotational speed (rpm)",
    "Torque (Nm)",
    "Tool wear (min)",
    "Type_L",
    "Type_M",
    "Type_H",
    "Temp_diff (K)",
    "Power (W)",
    "Torque_wear_index",
    "Thermal_stress_ratio",
]


@dataclass
class AI4ISplitData:
    """Container holding leak-free split datasets and fitted scaler."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    X_train_scaled: pd.DataFrame
    X_test_scaled: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    scaler: StandardScaler
    cleaned_df: pd.DataFrame
    feature_names: list[str]


def engineer_ai4i_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer domain-specific physics/mechanical features for AI4I 2020 data.

    Note: All engineered features use only observable sensor/type inputs so the
    same transformation can be applied identically at real-time inference time.
    """
    out = df.copy()

    # Rename raw UCI bracketed column names to XGBoost-safe names (preserving compatibility)
    rename_map = {
        "Air temperature [K]": "Air temperature (K)",
        "Process temperature [K]": "Process temperature (K)",
        "Rotational speed [rpm]": "Rotational speed (rpm)",
        "Torque [Nm]": "Torque (Nm)",
        "Tool wear [min]": "Tool wear (min)",
    }
    for old_col, new_col in rename_map.items():
        if old_col in out.columns and new_col not in out.columns:
            out[new_col] = out[old_col]

    # One-hot encode machine quality Type (L, M, H) consistently
    type_series = out["Type"].astype(str).str.upper().str.strip()
    out["Type_L"] = (type_series == "L").astype(float)
    out["Type_M"] = (type_series == "M").astype(float)
    out["Type_H"] = (type_series == "H").astype(float)

    # Physical domain features
    out["Temp_diff (K)"] = out["Process temperature (K)"] - out["Air temperature (K)"]
    # Mechanical Power P = Torque * omega = Torque * (2 * pi * RPM / 60)
    omega = 2.0 * np.pi * out["Rotational speed (rpm)"] / 60.0
    out["Power (W)"] = out["Torque (Nm)"] * omega
    out["Torque_wear_index"] = out["Torque (Nm)"] * out["Tool wear (min)"]
    out["Thermal_stress_ratio"] = out["Process temperature (K)"] / out[
        "Air temperature (K)"
    ].clip(lower=1.0)

    return out


def clean_ai4i_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean raw AI4I 2020 dataset: deduplicate, validate bounds, handle missing values."""
    df = raw_df.copy()
    initial_rows = len(df)

    # Drop exact duplicates
    df = df.drop_duplicates()
    duplicates_removed = initial_rows - len(df)

    # Coerce numeric columns and drop rows with missing target
    for col in AI4I_NUMERIC_BASE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_before = int(df[AI4I_NUMERIC_BASE_COLS].isna().sum().sum())
    # Impute missing sensor values with column median only if needed (AI4I is normally complete)
    if missing_before > 0:
        for col in AI4I_NUMERIC_BASE_COLS:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())

    df = df.dropna(subset=[AI4I_TARGET_COL])
    df[AI4I_TARGET_COL] = df[AI4I_TARGET_COL].astype(int)

    # Remove physically impossible negative RPM or tool wear
    df = df[
        (df["Rotational speed [rpm]"] > 0)
        & (df["Torque [Nm]"] >= 0)
        & (df["Tool wear [min]"] >= 0)
    ].reset_index(drop=True)

    stats = {
        "initial_rows": initial_rows,
        "duplicates_removed": duplicates_removed,
        "missing_values_imputed": missing_before,
        "final_rows": len(df),
    }
    return df, stats


def prepare_ai4i_splits(
    raw_df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
    save_processed: bool = True,
) -> AI4ISplitData:
    """Clean, engineer features, split stratified, and scale WITHOUT data leakage."""
    cleaned_df, clean_stats = clean_ai4i_dataset(raw_df)
    featured_df = engineer_ai4i_features(cleaned_df)

    # Strictly exclude UDI, Product ID, Machine failure, and failure sub-flags (TWF..RNF)
    X = featured_df[AI4I_FEATURE_COLS].copy()
    y = featured_df[AI4I_TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Fit StandardScaler strictly on X_train to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=AI4I_FEATURE_COLS,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=AI4I_FEATURE_COLS,
        index=X_test.index,
    )

    if save_processed:
        featured_df.to_csv(PROCESSED_DATA_DIR / "ai4i_cleaned_featured.csv", index=False)
        pd.concat([X_train, y_train], axis=1).to_csv(
            PROCESSED_DATA_DIR / "ai4i_train.csv", index=False
        )
        pd.concat([X_test, y_test], axis=1).to_csv(
            PROCESSED_DATA_DIR / "ai4i_test.csv", index=False
        )
        logger.info("Saved processed AI4I datasets to %s (stats=%s)", PROCESSED_DATA_DIR, clean_stats)

    return AI4ISplitData(
        X_train=X_train,
        X_test=X_test,
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        y_train=y_train,
        y_test=y_test,
        scaler=scaler,
        cleaned_df=featured_df,
        feature_names=list(AI4I_FEATURE_COLS),
    )


def prepare_cmapss_rul_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rul_series: pd.Series,
    rul_clip: int = 125,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Compute piecewise-linear RUL labels and remove constant/near-zero-variance sensors."""
    train = train_df.copy().drop_duplicates()
    test = test_df.copy().drop_duplicates()

    # Compute true RUL for training trajectories: max_cycle(unit) - cycle
    max_cycles = train.groupby("unit_id")["cycle"].transform("max")
    train["RUL"] = (max_cycles - train["cycle"]).clip(upper=rul_clip)

    # Drop sensors with near-zero variance in training data (standard C-MAPSS FD001 practice)
    candidate_cols = [c for c in train.columns if c.startswith("op_setting_") or c.startswith("sensor_")]
    stds = train[candidate_cols].std()
    informative_cols = stds[stds > 1e-5].index.tolist()

    # Add rolling 5-cycle trend features per engine unit (causal: backward-looking only)
    for df_part in (train, test):
        for col in informative_cols[:6]:
            df_part[f"{col}_roll_mean_5"] = (
                df_part.groupby("unit_id")[col]
                .transform(lambda s: s.rolling(window=5, min_periods=1).mean())
            )

    feature_cols = informative_cols + [f"{col}_roll_mean_5" for col in informative_cols[:6]]

    # Attach test ground-truth RUL at the last observed cycle of each test unit
    test_max_cycle = (
        test.groupby("unit_id")["cycle"].max().rename("test_unit_max").reset_index()
    )
    test_max_cycle["RUL_at_end"] = rul_series.values[: len(test_max_cycle)]
    test = test.merge(test_max_cycle, on="unit_id", how="left")
    # Reconstruct full test RUL per cycle
    test["RUL"] = (test["RUL_at_end"] + (test["test_unit_max"] - test["cycle"])).clip(upper=rul_clip)
    test = test.drop(columns=["RUL_at_end", "test_unit_max"])

    train.to_csv(PROCESSED_DATA_DIR / "cmapss_train_processed.csv", index=False)
    test.to_csv(PROCESSED_DATA_DIR / "cmapss_test_processed.csv", index=False)

    logger.info(
        "Prepared NASA C-MAPSS FD001 RUL data: %d informative features, train=%s, test=%s",
        len(feature_cols),
        train.shape,
        test.shape,
    )
    return train, test, feature_cols

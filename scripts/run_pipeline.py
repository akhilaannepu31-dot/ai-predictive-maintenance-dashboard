"""End-to-end training & seeding pipeline: datasets -> preprocessing -> EDA -> ML/RUL/SHAP -> SQLite."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_pipeline.dataset_loader import load_ai4i_raw, load_cmapss_fd001
from src.data_pipeline.eda import run_ai4i_eda, run_cmapss_eda
from src.data_pipeline.preprocessing import prepare_ai4i_splits, prepare_cmapss_rul_data
from src.database.seed_data import seed_database
from src.ml.anomaly_detector import train_anomaly_detector
from src.ml.explainability import generate_global_shap_summary
from src.ml.rul_predictor import train_cmapss_rul_models
from src.ml.train_classifier import train_and_compare_classifiers

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("pipeline")


def run_full_pipeline(force_download: bool = False) -> None:
    logger.info("Step 1/6: Loading UCI AI4I 2020 dataset...")
    ai4i_raw = load_ai4i_raw(force_download=force_download)

    logger.info("Step 2/6: Cleaning, feature engineering, and leak-free splitting AI4I 2020...")
    split_data = prepare_ai4i_splits(ai4i_raw)
    ai4i_eda = run_ai4i_eda(split_data.cleaned_df)
    logger.info("AI4I EDA: %d rows, failure rate %.2f%%", ai4i_eda["total_records"], ai4i_eda["failure_rate_pct"])

    logger.info("Step 3/6: Training & evaluating Logistic Regression, Random Forest, XGBoost...")
    clf_report = train_and_compare_classifiers(split_data)
    logger.info("Best Classifier selected: %s", clf_report["best_model_name"])

    logger.info("Step 4/6: Training & calibrating Isolation Forest anomaly detector...")
    train_anomaly_detector(split_data)

    logger.info("Step 5/6: Generating global SHAP explainability summary...")
    generate_global_shap_summary(split_data, clf_report["best_model_name"])

    logger.info("Step 6/6: Loading NASA C-MAPSS FD001 & training RUL models...")
    train_cm, test_cm, rul_cm = load_cmapss_fd001(force_download=force_download)
    train_proc, test_proc, rul_feats = prepare_cmapss_rul_data(train_cm, test_cm, rul_cm)
    run_cmapss_eda(train_proc)
    train_cmapss_rul_models(train_proc, test_proc, rul_feats)

    logger.info("Seeding SQLite database with fleet, RBAC users, and baseline ML predictions...")
    seed_database()
    logger.info("Full pipeline completed successfully!")


if __name__ == "__main__":
    run_full_pipeline()

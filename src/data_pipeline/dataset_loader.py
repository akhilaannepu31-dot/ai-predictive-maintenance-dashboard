"""Dataset downloader and loader for UCI AI4I 2020 and NASA C-MAPSS Turbofan datasets."""

from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path

import pandas as pd
import requests

from config.settings import (
    AI4I_DIRECT_CSV_URL,
    AI4I_OFFICIAL_URL,
    CMAPSS_URLS,
    RAW_DATA_DIR,
)

logger = logging.getLogger(__name__)

CMAPSS_INDEX_COLS = ["unit_id", "cycle"]
CMAPSS_SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
CMAPSS_SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
CMAPSS_ALL_COLS = CMAPSS_INDEX_COLS + CMAPSS_SETTING_COLS + CMAPSS_SENSOR_COLS


def download_ai4i_dataset(force: bool = False) -> Path:
    """Download the official UCI AI4I 2020 Predictive Maintenance dataset."""
    target_csv = RAW_DATA_DIR / "ai4i2020.csv"
    if target_csv.exists() and not force:
        logger.info("Using cached AI4I 2020 dataset at %s", target_csv)
        return target_csv

    # Try official UCI ZIP first, then direct UCI CSV URL
    for url in (AI4I_OFFICIAL_URL, AI4I_DIRECT_CSV_URL):
        try:
            logger.info("Downloading AI4I 2020 dataset from %s", url)
            resp = requests.get(url, timeout=45)
            resp.raise_for_status()
            if url.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                    if not csv_names:
                        raise ValueError("No CSV found inside AI4I zip archive.")
                    with zf.open(csv_names[0]) as src:
                        target_csv.write_bytes(src.read())
            else:
                target_csv.write_bytes(resp.content)
            logger.info("Saved AI4I 2020 dataset to %s", target_csv)
            return target_csv
        except Exception as exc:
            logger.warning("Failed to fetch AI4I from %s: %s", url, exc)

    raise RuntimeError(
        "Unable to download AI4I 2020 dataset from UCI repository. "
        "Please check internet connectivity or place ai4i2020.csv in data/raw/."
    )


def load_ai4i_raw(force_download: bool = False) -> pd.DataFrame:
    """Load the raw AI4I 2020 dataset into a pandas DataFrame."""
    csv_path = download_ai4i_dataset(force=force_download)
    df = pd.read_csv(csv_path)
    logger.info("Loaded AI4I 2020 raw data: shape=%s", df.shape)
    return df


def download_cmapss_dataset(force: bool = False) -> Path:
    """Download NASA C-MAPSS FD001 dataset files into data/raw/cmapss/."""
    cmapss_dir = RAW_DATA_DIR / "cmapss"
    cmapss_dir.mkdir(parents=True, exist_ok=True)
    train_file = cmapss_dir / "train_FD001.txt"
    test_file = cmapss_dir / "test_FD001.txt"
    rul_file = cmapss_dir / "RUL_FD001.txt"

    if train_file.exists() and test_file.exists() and rul_file.exists() and not force:
        logger.info("Using cached NASA C-MAPSS FD001 dataset at %s", cmapss_dir)
        return cmapss_dir

    # Try full ZIP archives first
    zip_urls = [u for u in CMAPSS_URLS if u.endswith(".zip")]
    for url in zip_urls:
        try:
            logger.info("Downloading NASA C-MAPSS archive from %s", url)
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                for member in zf.namelist():
                    base = Path(member).name
                    if base in {"train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"}:
                        (cmapss_dir / base).write_bytes(zf.read(member))
            if train_file.exists() and test_file.exists() and rul_file.exists():
                logger.info("Extracted NASA C-MAPSS FD001 files to %s", cmapss_dir)
                return cmapss_dir
        except Exception as exc:
            logger.warning("Failed to fetch C-MAPSS archive from %s: %s", url, exc)

    # Fallback: direct raw text files from mirror
    base_mirror = "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData"
    for fname in ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"):
        url = f"{base_mirror}/{fname}"
        try:
            logger.info("Downloading %s from %s", fname, url)
            resp = requests.get(url, timeout=45)
            resp.raise_for_status()
            (cmapss_dir / fname).write_bytes(resp.content)
        except Exception as exc:
            logger.warning("Failed to download %s: %s", url, exc)

    if train_file.exists() and test_file.exists() and rul_file.exists():
        return cmapss_dir

    raise RuntimeError(
        "Unable to download NASA C-MAPSS FD001 dataset. "
        "Place train_FD001.txt, test_FD001.txt, RUL_FD001.txt in data/raw/cmapss/."
    )


def load_cmapss_fd001(force_download: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load NASA C-MAPSS FD001 train, test, and ground-truth RUL series."""
    cmapss_dir = download_cmapss_dataset(force=force_download)
    train_df = pd.read_csv(
        cmapss_dir / "train_FD001.txt",
        sep=r"\s+",
        header=None,
        names=CMAPSS_ALL_COLS,
    )
    test_df = pd.read_csv(
        cmapss_dir / "test_FD001.txt",
        sep=r"\s+",
        header=None,
        names=CMAPSS_ALL_COLS,
    )
    rul_series = pd.read_csv(
        cmapss_dir / "RUL_FD001.txt",
        sep=r"\s+",
        header=None,
        names=["RUL"],
    )["RUL"]

    logger.info(
        "Loaded NASA C-MAPSS FD001: train=%s, test=%s, rul_units=%d",
        train_df.shape,
        test_df.shape,
        len(rul_series),
    )
    return train_df, test_df, rul_series

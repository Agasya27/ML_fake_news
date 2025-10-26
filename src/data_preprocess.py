# ---------------------------------------------------------------
# PRACTICAL 1 — Data Preprocessing & IQR Outlier Handling
# ---------------------------------------------------------------
from __future__ import annotations
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from . import constants as C
from .text_cleaning import clean_text, polarity_subjectivity
from .utils import ensure_dir


def load_raw_data(path: Path | str = C.RAW_DATA_FILE) -> pd.DataFrame:
    """Load raw data with preference to a single curated CSV.
    Order of precedence:
    1) If `path` (default: data/news.csv) exists, load it.
    2) Else if Kaggle True.csv and Fake.csv exist, combine them.
    Keeps only relevant columns: title, text, subject, date, label.
    """
    data_dir = C.DATA_DIR
    path = Path(path)
    true_path = data_dir / "True.csv"
    fake_path = data_dir / "Fake.csv"

    if path.exists():
        df = pd.read_csv(path)
        df.columns = [c.strip().lower() for c in df.columns]
    elif true_path.exists() and fake_path.exists():
        df_true = pd.read_csv(true_path)
        df_fake = pd.read_csv(fake_path)
        # Normalize columns
        df_true.columns = [c.strip().lower() for c in df_true.columns]
        df_fake.columns = [c.strip().lower() for c in df_fake.columns]
        # Add labels explicitly
        df_true[C.COL_LABEL] = "TRUE"
        df_fake[C.COL_LABEL] = "FAKE"
        df = pd.concat([df_true, df_fake], ignore_index=True)
    else:
        raise FileNotFoundError(f"No dataset found at {path} and no Kaggle True/Fake files in {data_dir}")

    # Ensure required columns exist
    required = {C.COL_TITLE, C.COL_TEXT, C.COL_LABEL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Keep only known columns if present
    keep_cols = [c for c in [C.COL_TITLE, C.COL_TEXT, C.COL_SUBJECT, C.COL_DATE, C.COL_LABEL] if c in df.columns]
    df = df[keep_cols]
    return df


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Drop exact duplicates
    before = len(df)
    df = df.drop_duplicates()
    # Handle nulls in key columns by simple fill/empty text
    df[C.COL_TITLE] = df[C.COL_TITLE].fillna("")
    df[C.COL_TEXT] = df[C.COL_TEXT].fillna("")
    # Keep only FAKE/TRUE labels (unify Kaggle True/False variants)
    df[C.COL_LABEL] = df[C.COL_LABEL].astype(str).str.upper().str.strip()
    # Map any REAL to TRUE to reflect user's preferred terminology
    df[C.COL_LABEL] = df[C.COL_LABEL].replace({"REAL": "TRUE", "TRUE": "TRUE", "FALSE": "FAKE"})
    df = df[df[C.COL_LABEL].isin(["FAKE", "TRUE"])]

    # Derived lengths
    df[C.COL_TITLE_LEN] = df[C.COL_TITLE].astype(str).str.split().str.len()
    df[C.COL_TEXT_LEN] = df[C.COL_TEXT].astype(str).str.split().str.len()

    # Clean and combine text
    df[C.COL_CLEAN_TEXT] = df[C.COL_TEXT].astype(str).apply(clean_text)
    df[C.COL_COMBINED_TEXT] = (df[C.COL_TITLE].astype(str) + " " + df[C.COL_TEXT].astype(str)).apply(clean_text)

    # Sentiment features
    pol_subj = df[C.COL_TEXT].astype(str).apply(polarity_subjectivity)
    df[C.COL_POLARITY] = [ps[0] for ps in pol_subj]
    df[C.COL_SUBJECTIVITY] = [ps[1] for ps in pol_subj]

    return df


def remove_outliers_iqr(df: pd.DataFrame, col: str = C.COL_TEXT_LEN, k: float = 1.5) -> pd.DataFrame:
    """Remove rows where col is an outlier using IQR method."""
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower = max(0, q1 - k * iqr)
    upper = q3 + k * iqr
    mask = (df[col] >= lower) & (df[col] <= upper)
    return df[mask].copy()


def encode_label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label_num"] = df[C.COL_LABEL].map({"FAKE": 0, "TRUE": 1}).astype(int)
    return df


def run_preprocessing(raw_path: Path | str = C.RAW_DATA_FILE, save_path: Path | str = C.CLEAN_DATA_FILE) -> pd.DataFrame:
    """
    Load -> clean -> engineer -> outlier removal -> encode -> save.
    Returns cleaned dataframe.
    """
    ensure_dir(Path(save_path).parent)
    df = load_raw_data(raw_path)
    df = basic_clean(df)
    df = remove_outliers_iqr(df, col=C.COL_TEXT_LEN)
    df = encode_label(df)
    df.to_csv(save_path, index=False)
    return df


if __name__ == "__main__":
    df_clean = run_preprocessing()
    print("Saved:", C.CLEAN_DATA_FILE)
    print(df_clean.head())

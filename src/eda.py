# ---------------------------------------------------------------
# PRACTICAL 1 — Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------
from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend for script execution
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from . import constants as C
from .utils import ensure_dir


sns.set(style="whitegrid")


def eda_summaries(df: pd.DataFrame) -> None:
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print("Head:\n", df.head())
    print("Tail:\n", df.tail())
    print("Describe:\n", df.describe(include='all'))
    print("Nulls:\n", df.isna().sum())


def plot_class_distribution(df: pd.DataFrame, save_dir: Path | str = C.OUTPUTS_DIR) -> Path:
    ensure_dir(save_dir)
    fig, ax = plt.subplots(figsize=(5, 5))
    df[C.COL_LABEL].value_counts().plot(kind='pie', autopct='%1.1f%%', colors=["#5b8def", "#a16ae8"], ax=ax)
    ax.set_ylabel("")
    ax.set_title("Class Distribution")
    p = Path(save_dir) / "class_distribution_pie.png"
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


def plot_length_distributions(df: pd.DataFrame, save_dir: Path | str = C.OUTPUTS_DIR) -> Path:
    ensure_dir(save_dir)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(df[C.COL_TITLE_LEN], kde=True, color="#5b8def", ax=axes[0])
    axes[0].set_title("Title Length Distribution")
    sns.histplot(df[C.COL_TEXT_LEN], kde=True, color="#a16ae8", ax=axes[1])
    axes[1].set_title("Text Length Distribution")
    p = Path(save_dir) / "length_distributions.png"
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


## Word clouds removed to keep only quantitative graphs per user request


def run_eda(clean_path: Path | str = C.CLEAN_DATA_FILE) -> None:
    df = pd.read_csv(clean_path)
    eda_summaries(df)
    plot_class_distribution(df)
    plot_length_distributions(df)
    # Word clouds omitted per request — keep only quantitative graphs


if __name__ == "__main__":
    run_eda()

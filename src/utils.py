# ---------------------------------------------------------------
# PRACTICAL 1 — Utilities (Reproducibility, IO, Plotting)
# ---------------------------------------------------------------
from __future__ import annotations
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

import nltk


def seed_everything(seed: int = 42) -> None:
    """Seed python, numpy and environment for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_dir(path: Path | str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def save_pickle(obj: Any, path: Path | str) -> None:
    ensure_dir(Path(path).parent)
    joblib.dump(obj, path)


def load_pickle(path: Path | str) -> Any:
    return joblib.load(path)


def ensure_nltk_resources() -> None:
    """Download required NLTK data if missing."""
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet')
    try:
        nltk.data.find('corpora/omw-1.4')
    except LookupError:
        nltk.download('omw-1.4')


def plot_confusion_matrix(y_true, y_pred, labels=None, title: str = "Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(4, 4))
    disp = ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=labels, cmap="Blues", ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")

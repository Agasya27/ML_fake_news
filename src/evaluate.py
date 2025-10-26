# ---------------------------------------------------------------
# PRACTICALS 2,4,5,6,8,9 — Evaluation Utilities
# ---------------------------------------------------------------
from __future__ import annotations
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn import metrics as skm

from . import constants as C
from .utils import ensure_dir


# Regression metrics -----------------------------------------------------------

def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    mae = skm.mean_absolute_error(y_true, y_pred)
    mse = skm.mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = skm.r2_score(y_true, y_pred)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


# Classification metrics -------------------------------------------------------

def classification_metrics(y_true, y_pred, average: str = "binary") -> Dict[str, float]:
    acc = skm.accuracy_score(y_true, y_pred)
    prec = skm.precision_score(y_true, y_pred, zero_division=0, average=average)
    rec = skm.recall_score(y_true, y_pred, zero_division=0, average=average)
    f1 = skm.f1_score(y_true, y_pred, zero_division=0, average=average)
    return {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1}


def save_model_comparison(rows: Dict[str, Dict[str, float]], path: Path | str = C.OUTPUTS_DIR / "model_comparison.csv") -> None:
    ensure_dir(Path(path).parent)
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "Model"
    df.sort_values("F1", ascending=False, inplace=True)
    df.to_csv(path)


# Utility to compute probabilities safely -------------------------------------

def predict_proba_safe(model, X):
    """Return probability for positive class if available, else decision_function scaled."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.shape[1] == 2:
            return proba[:, 1]
        return proba.ravel()
    if hasattr(model, "decision_function"):
        z = model.decision_function(X)
        # Min-max scale to [0,1]
        z = (z - z.min()) / (z.max() - z.min() + 1e-8)
        return z
    # Fallback: binary predictions
    return model.predict(X)

# ---------------------------------------------------------------
# PRACTICAL 3 — Find-S Algorithm (toy categorical features)
# ---------------------------------------------------------------
from __future__ import annotations
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

from . import constants as C


@dataclass
class Hypothesis:
    attrs: List[str]

    def __str__(self):
        return f"<Hypothesis {self.attrs}>"


def discretize_features(df: pd.DataFrame, text_len_thresh: int = 150) -> pd.DataFrame:
    """Create simple categorical attributes for Find-S from numeric features."""
    X = pd.DataFrame()
    X['text_len_cat'] = np.where(df[C.COL_TEXT_LEN] >= text_len_thresh, 'long_text', 'short_text')
    X['polarity_cat'] = np.where(df[C.COL_POLARITY] >= 0, 'non_negative', 'negative')
    X['subjectivity_cat'] = np.where(df[C.COL_SUBJECTIVITY] >= 0.5, 'subjective', 'objective')
    return X


def find_s(X: pd.DataFrame, y: pd.Series) -> Hypothesis:
    """
    Learn the most specific hypothesis consistent with all positive examples (label 1 = REAL).
    Attributes are assumed categorical strings.
    """
    attributes = list(X.columns)
    h = [None] * len(attributes)  # start most specific

    for i in range(len(X)):
        if y.iloc[i] == 1:  # positive example (REAL)
            for j, attr in enumerate(attributes):
                val = X.iloc[i][attr]
                if h[j] is None:
                    h[j] = val
                elif h[j] != val:
                    h[j] = '?'  # generalize
    # Replace remaining None with '?' to allow any
    h = ['?' if v is None else v for v in h]
    return Hypothesis(h)


def predict_from_hypothesis(h: Hypothesis, X: pd.DataFrame) -> np.ndarray:
    """Predict 1 (REAL) if all attributes match or are '?', else 0 (FAKE)."""
    preds = []
    for _, row in X.iterrows():
        match = True
        for hv, rv in zip(h.attrs, row.values.tolist()):
            if hv != '?' and hv != rv:
                match = False
                break
        preds.append(1 if match else 0)
    return np.array(preds)

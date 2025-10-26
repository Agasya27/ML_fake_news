# ---------------------------------------------------------------
# PRACTICAL 1 — Feature Extraction (TF-IDF + Engineered)
# ---------------------------------------------------------------
from typing import List, Tuple

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

from .constants import MAX_FEATURES_TFIDF
from .utils import save_pickle


def fit_tfidf(texts: List[str], save_path=None) -> TfidfVectorizer:
    """Fit a TfidfVectorizer and optionally persist it."""
    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES_TFIDF, ngram_range=(1, 2))
    vectorizer.fit(texts)
    if save_path:
        save_pickle(vectorizer, save_path)
    return vectorizer


def transform_texts(vectorizer: TfidfVectorizer, texts: List[str]) -> csr_matrix:
    return vectorizer.transform(texts)


def get_feature_names(vectorizer) -> List[str]:
    try:
        return list(vectorizer.get_feature_names_out())
    except Exception:
        return list(vectorizer.get_feature_names())


def combine_sparse_features(tfidf_matrix: csr_matrix, extra_numeric: np.ndarray) -> csr_matrix:
    """
    Horizontally stack sparse TF-IDF with dense numeric (converted to sparse).
    extra_numeric is shape (n_samples, n_extra_features)
    """
    if not isinstance(extra_numeric, np.ndarray):
        extra_numeric = np.asarray(extra_numeric)
    extra_sparse = csr_matrix(extra_numeric)
    return hstack([tfidf_matrix, extra_sparse], format='csr')

# ---------------------------------------------------------------
# PRACTICAL 2 — Linear & Multiple Linear Regression
# PRACTICAL 4 — Decision Tree Classifier
# PRACTICAL 5 — K-Nearest Neighbors
# PRACTICAL 7 — K-Means Clustering
# PRACTICAL 8 — Random Forest & SVM
# PRACTICAL 9 — Naive Bayes Classifier (NEW)
# ---------------------------------------------------------------
from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score, adjusted_rand_score

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.naive_bayes import MultinomialNB

from . import constants as C
from .evaluate import regression_metrics
from .utils import ensure_dir, save_pickle


# ----------------------------- PRACTICAL 2: Regression ------------------------

def train_linear_regression(df: pd.DataFrame) -> Tuple[LinearRegression, Dict[str, float]]:
    """
    Predict text length from polarity (simple linear regression).
    """
    X = df[[C.COL_POLARITY]].values
    y = df[C.COL_TEXT_LEN].values
    model = LinearRegression()
    model.fit(X, y)
    preds = model.predict(X)
    mets = regression_metrics(y, preds)
    return model, mets


def train_multiple_linear_regression(df: pd.DataFrame) -> Tuple[LinearRegression, Dict[str, float]]:
    """
    Predict text length from multiple features: polarity, subjectivity, title_len.
    """
    X = df[[C.COL_POLARITY, C.COL_SUBJECTIVITY, C.COL_TITLE_LEN]].values
    y = df[C.COL_TEXT_LEN].values
    model = LinearRegression()
    model.fit(X, y)
    preds = model.predict(X)
    mets = regression_metrics(y, preds)
    return model, mets


# ----------------------------- PRACTICAL 4: Decision Tree ---------------------

def train_decision_tree(X: csr_matrix, y: np.ndarray, cv: int = 5) -> DecisionTreeClassifier:
    """
    Grid search Decision Tree.
    Optimize for FAKE (label 0) F1 to reduce false negatives on fake news.
    """
    clf = DecisionTreeClassifier(random_state=C.RANDOM_STATE)
    param_grid = {
        'max_depth': [None, 10, 20, 50],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 3, 5],
        'class_weight': [None, 'balanced'],
    }
    scorer = make_scorer(f1_score, pos_label=0)
    gs = GridSearchCV(clf, param_grid, cv=cv, scoring=scorer, n_jobs=-1)
    gs.fit(X, y)
    best = gs.best_estimator_
    return best


# ----------------------------- PRACTICAL 5: KNN -------------------------------

def train_knn(X: csr_matrix, y: np.ndarray, cv: int = 5) -> KNeighborsClassifier:
    knn = KNeighborsClassifier()
    # Ensure n_neighbors does not exceed available training samples per CV fold
    n_train = X.shape[0]
    n_train_per_fold = max(1, int(np.floor(n_train * (cv - 1) / cv)))
    candidate_neighbors = [1, 3, 5, 7, 11]
    valid_neighbors = sorted({k for k in candidate_neighbors if k <= n_train_per_fold})
    if not valid_neighbors:
        valid_neighbors = [1]
    param_grid = {
        'n_neighbors': valid_neighbors,
        'weights': ['uniform', 'distance']
    }
    gs = GridSearchCV(knn, param_grid, cv=cv, scoring='f1_macro', n_jobs=-1)
    gs.fit(X, y)
    return gs.best_estimator_


# ----------------------------- PRACTICAL 7: K-Means ---------------------------

def run_kmeans(X: csr_matrix, y_true: np.ndarray | None = None) -> Tuple[KMeans, Dict[str, float]]:
    # KMeans on high-dimensional sparse -> use k-means++ with n_init=10
    km = KMeans(n_clusters=2, random_state=C.RANDOM_STATE, n_init=10)
    km.fit(X)
    labels = km.labels_
    metrics: Dict[str, float] = {}
    try:
        sil = silhouette_score(X, labels)
        metrics['silhouette'] = float(sil)
    except Exception:
        metrics['silhouette'] = float('nan')
    if y_true is not None:
        ari = adjusted_rand_score(y_true, labels)
        metrics['adjusted_rand'] = float(ari)
    return km, metrics


def save_kmeans_pca_plot(X: csr_matrix, labels: np.ndarray, save_dir: Path | str = C.OUTPUTS_DIR) -> Path:
    import matplotlib.pyplot as plt
    ensure_dir(save_dir)
    svd = TruncatedSVD(n_components=2, random_state=C.RANDOM_STATE)
    X2 = svd.fit_transform(X)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(X2[:,0], X2[:,1], c=labels, cmap='viridis', s=10, alpha=0.7)
    ax.set_title('KMeans Clusters (SVD 2D)')
    p = Path(save_dir) / 'kmeans_clusters.png'
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


# ----------------------------- PRACTICAL 8: RF & SVM --------------------------

def train_random_forest(X: csr_matrix, y: np.ndarray, cv: int = 5) -> RandomForestClassifier:
    rf = RandomForestClassifier(random_state=C.RANDOM_STATE, n_jobs=-1)
    param_grid = {
        'n_estimators': [100, 200, 400],
        'max_depth': [None, 10, 20]
    }
    gs = GridSearchCV(rf, param_grid, cv=cv, scoring='f1_macro', n_jobs=-1)
    gs.fit(X, y)
    return gs.best_estimator_


def train_svm(X: csr_matrix, y: np.ndarray, cv: int = 5) -> SVC:
    svc = SVC(probability=True, random_state=C.RANDOM_STATE)
    param_grid = {
        'C': [0.5, 1, 2, 5],
        'kernel': ['linear', 'rbf'],
        'gamma': ['scale', 'auto']
    }
    gs = GridSearchCV(svc, param_grid, cv=cv, scoring='f1_macro', n_jobs=-1)
    gs.fit(X, y)
    return gs.best_estimator_


# ----------------------------- PRACTICAL 9: Naive Bayes (NEW) -----------------

def train_naive_bayes(X_train: csr_matrix, y_train: np.ndarray) -> MultinomialNB:
    """
    PRACTICAL 9 — Naive Bayes Classifier (NEW ALGORITHM)
    Trains a Multinomial Naive Bayes model on text data.
    """
    nb = MultinomialNB()
    nb.fit(X_train, y_train)
    # Persist model
    ensure_dir(C.SAVED_MODELS_DIR)
    save_pickle(nb, C.SAVED_MODELS_DIR / 'naive_bayes_model.pkl')
    return nb

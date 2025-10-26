# ---------------------------------------------------------------
# PRACTICALS 4,5,7,8,9 — Evaluate and Compare Trained Models
# ---------------------------------------------------------------
from __future__ import annotations
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import constants as C
from src.data_preprocess import run_preprocessing
from src.feature_extraction import fit_tfidf, transform_texts, combine_sparse_features, get_feature_names
from src.evaluate import classification_metrics, save_model_comparison
from src.utils import load_pickle


def _load_and_prepare():
    # Ensure cleaned data exists
    df = run_preprocessing(C.RAW_DATA_FILE, C.CLEAN_DATA_FILE)
    texts = df[C.COL_COMBINED_TEXT].astype(str).tolist()
    vec = load_pickle(C.VECTORIZER_FILE) if Path(C.VECTORIZER_FILE).exists() else fit_tfidf(texts, C.VECTORIZER_FILE)
    X_tfidf = transform_texts(vec, texts)
    extra = df[[C.COL_POLARITY, C.COL_SUBJECTIVITY, C.COL_TITLE_LEN, C.COL_TEXT_LEN]].values
    X = combine_sparse_features(X_tfidf, extra)
    y = df['label_num'].values
    return train_test_split(X, y, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE, stratify=y)


def main():
    X_train, X_test, y_train, y_test = _load_and_prepare()

    models = {
        'Decision Tree': C.SAVED_MODELS_DIR / 'decision_tree.pkl',
        'KNN': C.SAVED_MODELS_DIR / 'knn.pkl',
        'Random Forest': C.SAVED_MODELS_DIR / 'random_forest.pkl',
        'SVM': C.SAVED_MODELS_DIR / 'svm.pkl',
        'Naive Bayes': C.SAVED_MODELS_DIR / 'naive_bayes_model.pkl',
    }

    rows = {}
    for name, path in models.items():
        if not Path(path).exists():
            print(f"Warning: model not found: {name} -> {path}")
            continue
        mdl = load_pickle(path)
        y_pred = mdl.predict(X_test)
        rows[name] = classification_metrics(y_test, y_pred, average='binary')

    save_model_comparison(rows, C.OUTPUTS_DIR / 'model_comparison.csv')

    # Bar chart of Accuracy and F1
    if rows:
        import matplotlib.pyplot as plt
        import numpy as np
        df = pd.DataFrame.from_dict(rows, orient='index')
        fig, ax = plt.subplots(figsize=(8, 4))
        idx = np.arange(len(df))
        ax.bar(idx - 0.15, df['Accuracy'], width=0.3, label='Accuracy')
        ax.bar(idx + 0.15, df['F1'], width=0.3, label='F1')
        ax.set_xticks(idx); ax.set_xticklabels(df.index, rotation=20)
        ax.set_title('Model Comparison')
        ax.legend()
        p = C.OUTPUTS_DIR / 'model_comparison_bar.png'
        fig.tight_layout(); fig.savefig(p); plt.close(fig)
        print('Saved:', p)


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------
# PRACTICALS 1–9 — Orchestration: Train and Save All Models
# ---------------------------------------------------------------
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import constants as C
from src.data_preprocess import run_preprocessing
from src.eda import run_eda
from src.feature_extraction import fit_tfidf, transform_texts, combine_sparse_features, get_feature_names
from src.evaluate import classification_metrics, save_model_comparison
from src import models as M
from src.nn_model import train_nn
from src.utils import ensure_dir, save_pickle, seed_everything


seed_everything(C.RANDOM_STATE)
ensure_dir(C.SAVED_MODELS_DIR)
ensure_dir(C.OUTPUTS_DIR)


def _prepare_features(df: pd.DataFrame):
    # Use combined_text for TF-IDF; engineered numeric features
    texts = df[C.COL_COMBINED_TEXT].astype(str).tolist()
    vec = fit_tfidf(texts, save_path=C.VECTORIZER_FILE)
    X_tfidf = transform_texts(vec, texts)

    extra = df[[C.COL_POLARITY, C.COL_SUBJECTIVITY, C.COL_TITLE_LEN, C.COL_TEXT_LEN]].values.astype(float)
    X = combine_sparse_features(X_tfidf, extra)
    y = df['label_num'].values
    feature_names = get_feature_names(vec) + [C.COL_POLARITY, C.COL_SUBJECTIVITY, C.COL_TITLE_LEN, C.COL_TEXT_LEN]
    return X, X_tfidf, y, vec, feature_names


def _choose_cv_and_test_size(y):
    import numpy as np
    n = len(y)
    # Determine minimal class count for stratified CV; fallback to 2 if very small
    try:
        import numpy as _np
        # If y is 0/1 array
        unique, counts = _np.unique(y, return_counts=True)
        min_class = int(counts.min()) if len(counts) > 0 else 2
    except Exception:
        min_class = 2
    cv = max(2, min(5, min_class))
    test_size = 0.5 if n < 50 else C.TEST_SIZE
    return cv, test_size


def main():
    # PRACTICAL 1 — Preprocess + EDA
    df = run_preprocessing(C.RAW_DATA_FILE, C.CLEAN_DATA_FILE)
    run_eda(C.CLEAN_DATA_FILE)

    # Split
    X, X_tfidf, y, vec, feature_names = _prepare_features(df)
    cv, test_size = _choose_cv_and_test_size(y)
    # Robust split for tiny datasets
    import numpy as _np
    unique, counts = _np.unique(y, return_counts=True)
    min_class = int(counts.min()) if len(counts) > 0 else 0
    demo_mode = False
    if len(y) < 6 or min_class < 2:
        print("[Info] Dataset is too small or imbalanced for a stratified split. Using full dataset for both train and test (demo mode).")
        X_train, X_test, y_train, y_test = X, X, y, y
        demo_mode = True
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=C.RANDOM_STATE, stratify=y
        )

    # Recompute CV based on the training set to satisfy class-member constraints
    unique_tr, counts_tr = _np.unique(y_train, return_counts=True)
    min_class_tr = int(counts_tr.min()) if len(counts_tr) > 0 else 2
    cv_train = max(2, min(cv, min(5, min_class_tr)))

    # PRACTICAL 2 — Regression (demonstration on full df)
    lr_simple, lr_simple_mets = M.train_linear_regression(df)
    save_pickle(lr_simple, C.SAVED_MODELS_DIR / 'linear_regression_simple.pkl')

    lr_multi, lr_multi_mets = M.train_multiple_linear_regression(df)
    save_pickle(lr_multi, C.SAVED_MODELS_DIR / 'linear_regression_multiple.pkl')

    # PRACTICAL 4 — Decision Tree
    dt = M.train_decision_tree(X_train, y_train, cv=cv_train)
    save_pickle(dt, C.SAVED_MODELS_DIR / 'decision_tree.pkl')

    # PRACTICAL 5 — KNN
    knn = M.train_knn(X_train, y_train, cv=cv_train)
    save_pickle(knn, C.SAVED_MODELS_DIR / 'knn.pkl')

    # PRACTICAL 7 — KMeans
    km, km_mets = M.run_kmeans(X_train, None)
    save_pickle(km, C.SAVED_MODELS_DIR / 'kmeans.pkl')

    # Save KMeans plot on test set for visualization consistency
    M.save_kmeans_pca_plot(X_test, km.predict(X_test))

    # PRACTICAL 8 — RandomForest & SVM
    rf = M.train_random_forest(X_train, y_train, cv=cv_train)
    save_pickle(rf, C.SAVED_MODELS_DIR / 'random_forest.pkl')

    svm = M.train_svm(X_train, y_train, cv=cv_train)
    save_pickle(svm, C.SAVED_MODELS_DIR / 'svm.pkl')

    # PRACTICAL 9 — Naive Bayes (NEW)
    # Use only TF-IDF for Naive Bayes to ensure non-negative inputs
    if demo_mode:
        X_train_nb, X_test_nb, y_train_nb, y_test_nb = X_tfidf, X_tfidf, y, y
    else:
        X_train_nb, X_test_nb, y_train_nb, y_test_nb = train_test_split(
            X_tfidf, y, test_size=test_size, random_state=C.RANDOM_STATE, stratify=y
        )
    nb = M.train_naive_bayes(X_train_nb, y_train_nb)  # saved inside

    # PRACTICAL 6 — Neural Network (use small validation split)
    # PRACTICAL 6 — Neural Network
    # Even on tiny datasets, train a small NN using validation_split so the app has a model to load.
    try:
        if not demo_mode and len(y_train) >= 20 and min_class_tr >= 3:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_train, y_train, test_size=0.1, random_state=C.RANDOM_STATE, stratify=y_train
            )
            nn_model, _ = train_nn(X_tr, y_tr, X_val, y_val, save_path=C.SAVED_MODELS_DIR / 'nn_model.keras')
        else:
            print("[Info] Training Neural Net in tiny-data mode (validation_split=0.2).")
            nn_model, _ = train_nn(X_train, y_train, None, None, save_path=C.SAVED_MODELS_DIR / 'nn_model.keras')
    except Exception as e:
        print(f"[Warn] Neural Net training skipped due to error: {e}")

    # Evaluate on test set (classification metrics)
    rows = {}
    for name, mdl in [
        ("Decision Tree", dt),
        ("KNN", knn),
        ("Random Forest", rf),
        ("SVM", svm),
        ("Naive Bayes", nb),
    ]:
        if name == "Naive Bayes":
            y_pred = mdl.predict(X_test_nb)
        else:
            y_pred = mdl.predict(X_test)
        rows[name] = classification_metrics(y_test, y_pred, average='binary')

    # Save comparison
    save_model_comparison(rows, C.OUTPUTS_DIR / 'model_comparison.csv')

    # Also store regression metrics for reference
    reg_df = pd.DataFrame([
        {"Model": "Linear Regression (simple)", **lr_simple_mets},
        {"Model": "Linear Regression (multiple)", **lr_multi_mets},
    ])
    reg_df.to_csv(C.OUTPUTS_DIR / 'regression_metrics.csv', index=False)

    print("Training complete. Models saved in:", C.SAVED_MODELS_DIR)
    print("Model comparison saved:", C.OUTPUTS_DIR / 'model_comparison.csv')


if __name__ == "__main__":
    main()

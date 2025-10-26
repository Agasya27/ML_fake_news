# ---------------------------------------------------------------
# PRACTICALS 1–9 — Streamlit UI for NewsVerifier
# ---------------------------------------------------------------
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Allow running from repo root
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src import constants as C
from src.text_cleaning import clean_text, polarity_subjectivity
from src.feature_extraction import combine_sparse_features
from src.utils import load_pickle
from src.data_preprocess import run_preprocessing
from src.evaluate import predict_proba_safe

st.set_page_config(page_title=C.APP_TITLE, page_icon="📰", layout="wide")

# Custom CSS
gradient_css = """
<style>
body {background: linear-gradient(135deg, #0f1020 0%, #1b1440 100%); color: #f0f2f6;}
.block-container {padding-top: 2rem;}
header, .stMarkdown, .css-10trblm {color: #f0f2f6;}
.sidebar .sidebar-content {background: #14172a}
.metric-card {background: #14172a; padding: 12px 16px; border-radius: 10px; border: 1px solid #2b2f55;}
hr {border: 1px solid #2b2f55}
</style>
"""
st.markdown(gradient_css, unsafe_allow_html=True)

st.title(C.APP_TITLE)
st.write("Use the sidebar to choose a model and explore insights.")

# Sidebar
st.sidebar.header("Settings")
model_choice = st.sidebar.selectbox(
    "Select Model",
    ["Decision Tree", "Random Forest", "SVM", "KNN", "Neural Net", "Naive Bayes"],
    index=1,  # Default to Random Forest for better stability on tiny demo data
)
st.sidebar.caption("Tip: On the tiny demo dataset, Random Forest is usually the most stable.")

# Load assets
clean_df = run_preprocessing(C.RAW_DATA_FILE, C.CLEAN_DATA_FILE)
if Path(C.VECTORIZER_FILE).exists():
    vectorizer = load_pickle(C.VECTORIZER_FILE)
else:
    st.warning("Vectorizer not found. Please run the training script first.")
    vectorizer = None

models_map = {
    'Decision Tree': C.SAVED_MODELS_DIR / 'decision_tree.pkl',
    'Random Forest': C.SAVED_MODELS_DIR / 'random_forest.pkl',
    'SVM': C.SAVED_MODELS_DIR / 'svm.pkl',
    'KNN': C.SAVED_MODELS_DIR / 'knn.pkl',
    'Naive Bayes': C.SAVED_MODELS_DIR / 'naive_bayes_model.pkl',
}
model = None
if model_choice != 'Neural Net':
    p = models_map.get(model_choice)
    if p and Path(p).exists():
        model = load_pickle(p)
    else:
        st.sidebar.warning(f"{model_choice} model not found. Train first.")
else:
    # Lazy-load NN model to avoid heavy import at start
    try:
        from tensorflow import keras  # type: ignore
        nn_path = C.SAVED_MODELS_DIR / 'nn_model.keras'
        if nn_path.exists():
            model = keras.models.load_model(nn_path)
        else:
            st.sidebar.warning("Neural Net model not found.")
    except Exception as e:
        st.sidebar.error(f"Failed loading NN: {e}")

# Tabs
overview_tab, insights_tab, predict_tab = st.tabs(["Overview", "EDA & Model Insights", "Predict News"]) 

with overview_tab:
    st.subheader("Project Overview")
    st.write(
        """
        This system classifies news text as FAKE or TRUE using NLP features and several ML models.
        It includes thorough preprocessing, EDA, hyperparameter tuning, and a modern UI.
        """
    )
    st.subheader("Dataset Snapshot")
    st.dataframe(clean_df.head())
    st.info("Replace data/news.csv with the full Kaggle dataset for best results.")
    st.subheader("About")
    st.write("Developed by [Your Name], Roll No. [Your Roll No.], Shri Ramdeobaba College of Engineering and Management.")

with insights_tab:
    st.subheader("EDA Plots")
    cols = st.columns(2)
    for i, img in enumerate([
        C.OUTPUTS_DIR / 'class_distribution_pie.png',
        C.OUTPUTS_DIR / 'length_distributions.png',
    ]):
        if Path(img).exists():
            cols[i % 2].image(str(img))
        else:
            cols[i % 2].warning(f"Missing: {img}")
    # Word clouds omitted intentionally to keep only quantitative graphs

    st.subheader("Model Comparison")
    comp_csv = C.OUTPUTS_DIR / 'model_comparison.csv'
    if comp_csv.exists():
        mc = pd.read_csv(comp_csv)
        st.dataframe(mc)
        bar_img = C.OUTPUTS_DIR / 'model_comparison_bar.png'
        if bar_img.exists():
            st.image(str(bar_img))
    else:
        st.warning("Run training/evaluation scripts to generate comparison metrics.")

with predict_tab:
    st.subheader("Predict News")
    title_input = st.text_input("Optional title (recommended for better accuracy)")
    user_text = st.text_area("Enter the news article text", height=200)

    if st.button("Predict"):
        if not user_text.strip():
            st.warning("Please enter some text.")
        elif vectorizer is None:
            st.error("Vectorizer not found. Please run the training script first.")
        elif model is None:
            if model_choice == 'Neural Net':
                st.error("Neural Net model is not trained for the small dataset. Select another model or add more data, then retrain.")
            else:
                st.error(f"{model_choice} model not found. Please run the training script to generate it.")
        else:
            # Use combined title + text if title provided (matches training pipeline)
            combined = (title_input.strip() + " " + user_text.strip()).strip()
            clean = clean_text(combined)
            X_tfidf = vectorizer.transform([clean])
            pol, subj = polarity_subjectivity(user_text)
            # Approximate lengths from user input
            title_len = len(title_input.split()) if title_input.strip() else 0
            text_len = len(user_text.split())
            extra = np.array([[pol, subj, title_len, text_len]], dtype=float)
            X = combine_sparse_features(X_tfidf, extra)

            # Predict
            if model_choice == 'Neural Net':
                Xd = X.toarray() if hasattr(X, 'toarray') else X
                proba = float(model.predict(Xd, verbose=0).ravel()[0])
                pred = int(proba >= 0.5)
            elif model_choice == 'Naive Bayes':
                # NB expects TF-IDF only; if a feature-mismatch occurs (after retrain), reload assets and retry
                try:
                    pred = int(model.predict(X_tfidf)[0])
                    proba = float(predict_proba_safe(model, X_tfidf).ravel()[0])
                except ValueError as e:
                    if 'n_features' in str(e) or 'features' in str(e):
                        # Reload vectorizer and NB model to align with latest training
                        try:
                            vectorizer = load_pickle(C.VECTORIZER_FILE)
                            nb_path = models_map['Naive Bayes']
                            if Path(nb_path).exists():
                                model = load_pickle(nb_path)
                                X_tfidf = vectorizer.transform([clean])
                                pred = int(model.predict(X_tfidf)[0])
                                proba = float(predict_proba_safe(model, X_tfidf).ravel()[0])
                            else:
                                raise FileNotFoundError("Naive Bayes model not found after reload.")
                        except Exception as ie:
                            st.error(f"Assets reload failed: {ie}. Try restarting the app or retraining.")
                            raise
                    else:
                        raise
            else:
                pred = int(model.predict(X)[0])
                proba = float(predict_proba_safe(model, X).ravel()[0])

            label = 'TRUE' if pred == 1 else 'FAKE'
            st.markdown("---")
            c1, c2, c3 = st.columns(3)
            c1.markdown(f"<div class='metric-card'><h3>Prediction</h3><h2>{label}</h2></div>", unsafe_allow_html=True)
            c2.markdown(f"<div class='metric-card'><h3>Confidence</h3><h2>{proba:.2%}</h2></div>", unsafe_allow_html=True)
            c3.markdown(f"<div class='metric-card'><h3>Polarity / Subjectivity</h3><h2>{pol:.2f} / {subj:.2f}</h2></div>", unsafe_allow_html=True)

            # Optional: compare predictions across multiple models to surface disagreements
            show_compare = st.checkbox("Show predictions from all models")
            if show_compare:
                rows = []
                for name, path in models_map.items():
                    try:
                        if not Path(path).exists():
                            continue
                        mdl = load_pickle(path)
                        if name == 'Naive Bayes':
                            pred_i = int(mdl.predict(X_tfidf)[0])
                            proba_i = float(predict_proba_safe(mdl, X_tfidf).ravel()[0])
                        else:
                            pred_i = int(mdl.predict(X)[0])
                            proba_i = float(predict_proba_safe(mdl, X).ravel()[0])
                        rows.append({
                            'Model': name,
                            'Prediction': 'TRUE' if pred_i == 1 else 'FAKE',
                            'Confidence': f"{proba_i:.2%}",
                        })
                    except Exception as e:
                        # Keep UI resilient even if some model lacks predict_proba or errors
                        rows.append({'Model': name, 'Prediction': '—', 'Confidence': '—'})
                if rows:
                    st.markdown("### Model Predictions Comparison")
                    st.dataframe(pd.DataFrame(rows))
                    st.info("Different models can disagree on tiny datasets. For this demo, prefer Random Forest or Naive Bayes.")

            # Confusion matrix with tiny-dataset fallback
            from sklearn.model_selection import train_test_split
            from src.feature_extraction import fit_tfidf, transform_texts, combine_sparse_features
            df = clean_df
            texts = df[C.COL_COMBINED_TEXT].astype(str).tolist()
            X_all_tfidf = vectorizer.transform(texts)
            extra = df[[C.COL_POLARITY, C.COL_SUBJECTIVITY, C.COL_TITLE_LEN, C.COL_TEXT_LEN]].values
            X_all = combine_sparse_features(X_all_tfidf, extra)
            y = df['label_num'].values

            # Determine if we can stratify; else, use full dataset for demo
            unique, counts = np.unique(y, return_counts=True)
            min_class = int(counts.min()) if len(counts) > 0 else 0
            demo_mode = (len(y) < 6) or (min_class < 2)
            if demo_mode:
                X_eval, y_eval = X_all, y
                X_eval_tfidf = X_all_tfidf
            else:
                # Make matching eval splits for both combined and TF-IDF-only representations
                _, X_eval, _, y_eval = train_test_split(
                    X_all, y, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE, stratify=y
                )
                _, X_eval_tfidf, _, _ = train_test_split(
                    X_all_tfidf, y, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE, stratify=y
                )

            if model_choice == 'Neural Net':
                Xd = X_eval.toarray() if hasattr(X_eval, 'toarray') else X_eval
                y_pred = (model.predict(Xd, verbose=0).ravel() >= 0.5).astype(int)
            elif model_choice == 'Naive Bayes':
                try:
                    y_pred = model.predict(X_eval_tfidf)
                except ValueError as e:
                    if 'n_features' in str(e) or 'features' in str(e):
                        # Reload vectorizer and model, then recompute X_eval_tfidf and retry
                        vectorizer = load_pickle(C.VECTORIZER_FILE)
                        nb_path = models_map['Naive Bayes']
                        model = load_pickle(nb_path)
                        X_all_tfidf = vectorizer.transform(texts)
                        if demo_mode:
                            X_eval_tfidf = X_all_tfidf
                        else:
                            _, X_eval_tfidf, _, _ = train_test_split(
                                X_all_tfidf, y, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE, stratify=y
                            )
                        y_pred = model.predict(X_eval_tfidf)
                    else:
                        raise
            else:
                y_pred = model.predict(X_eval)

            st.subheader("Confusion Matrix")
            import matplotlib.pyplot as plt
            from sklearn.metrics import ConfusionMatrixDisplay
            fig, ax = plt.subplots(figsize=(4, 4))
            ConfusionMatrixDisplay.from_predictions(y_eval, y_pred, display_labels=["FAKE", "TRUE"], cmap="Purples", ax=ax)
            st.pyplot(fig)

            # Feature Importance (tree models)
            if model_choice in ("Decision Tree", "Random Forest") and hasattr(model, 'feature_importances_'):
                st.subheader("Top Features by Importance")
                # Build names: tfidf + engineered
                tfidf_names = []
                try:
                    tfidf_names = list(vectorizer.get_feature_names_out())
                except Exception:
                    tfidf_names = list(vectorizer.get_feature_names())
                feat_names = tfidf_names + [C.COL_POLARITY, C.COL_SUBJECTIVITY, C.COL_TITLE_LEN, C.COL_TEXT_LEN]
                importances = model.feature_importances_
                idx = np.argsort(importances)[-15:][::-1]
                top_names = [feat_names[i] for i in idx]
                top_vals = importances[idx]
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.barh(top_names[::-1], top_vals[::-1], color="#a16ae8")
                ax.set_title("Top 15 Features")
                st.pyplot(fig)

st.markdown("---")
st.caption("Developed by [Your Name], Roll No. [Your Roll No.], Shri Ramdeobaba College of Engineering and Management.")

# 📰 NewsVerifier — AI-powered Fake News Detection

A production-ready, modular, and fully runnable Python 3.10+ project that detects fake vs real news using NLP and Machine Learning. Includes data preprocessing, EDA, eight practical algorithms, one new algorithm (Naive Bayes), hyperparameter tuning, unique linguistic features (polarity and subjectivity), and a modern Streamlit GUI.

## Repository Structure
```
NewsVerifier/
├─ data/
│  └─ news.csv                   # Sample dataset (replace with Kaggle dataset)
├─ src/
│  ├─ constants.py               # Global configs and paths
│  ├─ data_preprocess.py         # PRACTICAL 1 — Preprocessing + IQR outlier removal
│  ├─ text_cleaning.py           # PRACTICAL 1 — Text cleaning + lemmatization
│  ├─ feature_extraction.py      # PRACTICAL 1 — TF-IDF + engineered features
│  ├─ eda.py                     # PRACTICAL 1 — EDA + word clouds/plots
│  ├─ find_s.py                  # PRACTICAL 3 — Find-S Algorithm
│  ├─ models.py                  # PRACTICAL 2,4,5,7,8,9 — ML models
│  ├─ nn_model.py                # PRACTICAL 6 — Neural Network (Keras)
│  ├─ evaluate.py                # Metrics, reports, confusion matrix
│  ├─ utils.py                   # Common helpers
│  └─ init.py
├─ scripts/
│  ├─ train_all_models.py        # Orchestrates Practicals 1–9
│  └─ evaluate_models.py         # Loads models, evaluates, compares
├─ streamlit_app/
│  └─ app.py                     # Modern Streamlit UI
├─ saved_models/
├─ outputs/
├─ requirements.txt
├─ README.md
└─ .gitignore
```

## Dataset
- Default: includes a tiny synthetic `data/news.csv` for quick runs.
- Recommended: Replace with Kaggle Fake and Real News Dataset (columns: `title`, `text`, `subject`, `date`, `label`). Label should be `FAKE` or `REAL`.

## Preprocessing Steps (PRACTICAL 1)
- Load CSV, handle nulls and duplicates.
- Derive numeric features: `title_len`, `text_len`.
- Clean text: lowercase, remove punctuation/HTML/URLs/numbers, remove stopwords, lemmatize.
- Unique features: `polarity_score`, `subjectivity_score` (TextBlob).
- Outlier removal: IQR method on `text_len`.
- Save cleaned data to `data/clean_news.csv`.

## Algorithms (Mapped to Practicals)
1. Data Preprocessing & EDA — `data_preprocess.py`, `eda.py`
2. Linear & Multiple Linear Regression — `models.py`
3. Find-S Algorithm — `find_s.py`
4. Decision Tree Classifier — `models.py`
5. K-Nearest Neighbors — `models.py`
6. Neural Network (Keras) — `nn_model.py`
7. K-Means Clustering — `models.py`
8. Random Forest & SVM — `models.py`
9. Naive Bayes (NEW) — `models.py`

## Hyperparameter Tuning
- GridSearchCV with `cv=5`, `scoring='f1_macro'` for: Decision Tree, KNN, RandomForest, SVM.
- `RANDOM_STATE = 42` for reproducibility across the project.

## Innovation — Unique Linguistic Features
- `polarity_score` and `subjectivity_score` from TextBlob added to the dataset and included in model training.
- Why it helps: Fake news often uses emotionally charged or subjective language; these features help capture tone and bias, improving discrimination beyond lexical frequency alone.

## Streamlit GUI
- Tabs: Overview, EDA & Model Insights, Predict News.
- Sidebar: pick model (Decision Tree, Random Forest, SVM, KNN, Neural Net, Naive Bayes).
- Shows prediction (FAKE/REAL), probability, polarity/subjectivity, confusion matrix, and feature importances for tree models.
- Modern gradient theme and footer.

## How to Run
1) Create a virtual environment (PowerShell):
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```
2) (Optional) Download NLTK data once:
```
python -c "import src.utils as u; u.ensure_nltk_resources()"
```
3) Train and evaluate all models:
```
python scripts/train_all_models.py
python scripts/evaluate_models.py
```
4) Launch Streamlit app:
```
streamlit run streamlit_app/app.py
```

## Evaluation Mapping
| Evaluation Criteria | Implemented In |
|---|---|
| Problem Analysis | README + Overview tab |
| Data Preprocessing & EDA | data_preprocess.py, eda.py |
| Model Development & Tuning | models.py, train_all_models.py |
| Innovation | text_cleaning.py (polarity/subjectivity), models.py (Naive Bayes) |
| Project Knowledge & Q&A | Streamlit Overview tab, comments, README |

## Notes
- The included `data/news.csv` is a tiny synthetic sample. For real performance, replace it with the full Kaggle dataset.
- All models, vectorizers, and plots are saved to `saved_models/` and `outputs/` respectively.

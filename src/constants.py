# ---------------------------------------------------------------
# PRACTICAL 1 — Data Preprocessing & Global Constants
# ---------------------------------------------------------------
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SAVED_MODELS_DIR = ROOT / "saved_models"
OUTPUTS_DIR = ROOT / "outputs"

# Files
RAW_DATA_FILE = DATA_DIR / "news.csv"
CLEAN_DATA_FILE = DATA_DIR / "clean_news.csv"
VECTORIZER_FILE = SAVED_MODELS_DIR / "vectorizer.pkl"
SCALER_FILE = SAVED_MODELS_DIR / "scaler.pkl"

# Reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Dataset columns (expected)
COL_TITLE = "title"
COL_TEXT = "text"
COL_SUBJECT = "subject"
COL_DATE = "date"
COL_LABEL = "label"

# Engineered features
COL_TITLE_LEN = "title_len"
COL_TEXT_LEN = "text_len"
COL_POLARITY = "polarity_score"
COL_SUBJECTIVITY = "subjectivity_score"
COL_CLEAN_TEXT = "clean_text"
COL_COMBINED_TEXT = "combined_text"

# Streamlit
APP_TITLE = "📰 NewsVerifier — AI-powered Fake News Detection"

# Other
MAX_FEATURES_TFIDF = 5000

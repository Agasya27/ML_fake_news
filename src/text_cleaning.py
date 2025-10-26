# ---------------------------------------------------------------
# PRACTICAL 1 — Text Cleaning & Lemmatization
# ---------------------------------------------------------------
import re
from typing import Tuple

from textblob import TextBlob

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from .utils import ensure_nltk_resources

# Ensure necessary NLTK resources are present
ensure_nltk_resources()

_STOPWORDS = set(stopwords.words('english'))
_LEMMATIZER = WordNetLemmatizer()


def _strip_html(text: str) -> str:
    # Remove simple HTML tags
    return re.sub(r"<[^>]+>", " ", text)


def _strip_urls(text: str) -> str:
    return re.sub(r"https?://\S+|www\.\S+", " ", text)


def _strip_punctuation_numbers(text: str) -> str:
    text = re.sub(r"[^a-zA-Z\s]", " ", text)  # keep letters and spaces
    text = re.sub(r"\s+", " ", text)  # collapse spaces
    return text.strip()


def clean_text(text: str) -> str:
    """
    Lowercase, remove HTML/URLs/punct/numbers, remove stopwords, and lemmatize.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _strip_html(text)
    text = _strip_urls(text)
    text = _strip_punctuation_numbers(text)

    tokens = [w for w in text.split() if w not in _STOPWORDS and len(w) > 2]
    lemmas = [_LEMMATIZER.lemmatize(tok) for tok in tokens]
    return " ".join(lemmas)


def polarity_subjectivity(text: str) -> Tuple[float, float]:
    """Compute sentiment polarity and subjectivity using TextBlob."""
    if not isinstance(text, str) or not text.strip():
        return 0.0, 0.0
    blob = TextBlob(text)
    return float(blob.sentiment.polarity), float(blob.sentiment.subjectivity)

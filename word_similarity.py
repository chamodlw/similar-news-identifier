"""
Word-similarity booster.

Wraps the `SinhalaNewsScorer` (rare-word / entity overlap scorer, ported
from the sibling `word-similar` project) so it can nudge the SBERT
cosine-similarity score used across this project.

Usage
-----
    from word_similarity import apply_word_boost
    final_score = apply_word_boost(sbert_score, text_a, text_b)

The booster adds up to MAX_BOOST (0.1) on top of the SBERT score, based
on how many rare words / named entities (locations, organisations,
numbers) the two articles share. The combined score is always clamped
to 1.0.
"""
import csv
import threading
from pathlib import Path

from sinhala_scorer import SinhalaNewsScorer

DATA_DIR = Path(__file__).parent
CORPUS_PATH = DATA_DIR / "sinhala_triplets_data set_large.csv"

# Same tuned hyperparameters used in word-similar/predict.py
BEST_PARAMS = {"k1": 1.8, "b": 0.75, "alpha": 3.0}
MAX_BOOST = 0.1

_scorer: SinhalaNewsScorer | None = None
_scorer_lock = threading.Lock()


def _load_corpus_texts() -> list[str]:
    texts = []
    with open(CORPUS_PATH, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            for col in ("anchor", "positive", "negative"):
                val = (row.get(col) or "").strip()
                if val:
                    texts.append(val)
    return texts


def get_word_scorer() -> SinhalaNewsScorer:
    """Lazily build and cache the word-similarity scorer (thread-safe)."""
    global _scorer
    if _scorer is None:
        with _scorer_lock:
            if _scorer is None:
                texts = _load_corpus_texts()
                model = SinhalaNewsScorer(**BEST_PARAMS)
                model.fit(texts)
                model.calibrate_normalization(texts)
                _scorer = model
    return _scorer


def word_similarity(text_a: str, text_b: str) -> float:
    """Raw word-overlap similarity in [0, 1]."""
    return get_word_scorer().score(text_a, text_b)


def apply_word_boost(base_score: float, text_a: str, text_b: str) -> float:
    """
    Add a rare-word/entity-overlap boost (0.0-0.1) to `base_score`,
    clamped so the result never exceeds 1.0.
    """
    boost = word_similarity(text_a, text_b) * MAX_BOOST
    return min(base_score + boost, 1.0)

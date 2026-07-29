# Similar News Identifier (Sinhala)

This project identifies when multiple news outlets are reporting the **same event** in Sinhala. It combines two signals:

1. **Sentence-BERT (SBERT)** — a semantic embedding model that scores how similar two articles' *meaning* is (cosine similarity, `0.0`–`1.0`).
2. **Word-similarity boost** — a lightweight rare-word / named-entity overlap scorer (ported from the sibling `word-similar` project) that adds up to `+0.10` when both articles share rare words, locations, organisations, or numbers — the kind of exact detail that confirms two reports describe the *same* event, not just the same topic.

The final score is `min(sbert_score + word_overlap_score * 0.1, 1.0)` — SBERT does the heavy lifting on meaning, and the word-overlap signal nudges the score up (never down) when there's strong lexical evidence, without ever pushing it past `1.0`.

## Prerequisites

Python 3.10+ is recommended (the codebase uses `X | None` type hints).

## Setup Instructions

1. **Clone or Download** this directory.
2. **Open a terminal** and navigate to this directory.
3. **(Optional but recommended)** Create a virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```
4. **Install the required libraries**:
   ```bash
   pip install -r requirements.txt
   ```
   *(This installs `sentence-transformers`, `torch`, `scikit-learn`, `flask`, `flask-cors`, and `numpy`. The word-similarity booster only uses the Python standard library, so no extra install is needed for it.)*

## How to Use

There are several entry points depending on what you need:

| Script | Purpose | Port |
|---|---|---|
| `flask_similarity_api.py` | JSON API for clustering/comparing articles (`/similar`, `/compare`, `/health`) — the one other services should call | 5002 |
| `app2.py` | Web UI using the fine-tuned `sinhala_sbert_trained` model | 8503 |
| `app.py` | Web UI using the generic `distiluse-base-multilingual-cased-v1` model | 8502 |
| `identify_similar_news.py` | Interactive CLI — paste two sentences, get a score | — |
| `batch_similarity.py` | Score every row of a CSV (`sinhala_test_dataset_30.csv`) | — |

All five apply the same SBERT + word-similarity boost described above.

```bash
cd "Similar News/similar-news-identifier"
venv\Scripts\activate
python flask_similarity_api.py    # JSON API (/similar, /compare, /health), port 5002
python app2.py                    # Web UI, port 8503, uses sinhala_sbert_trained
python app.py                     # Web UI using distiluse-base-multilingual-cased-v1, port 8502
python identify_similar_news.py   # interactive CLI
python batch_similarity.py        # batch CSV scoring
```

### Web UI

1. Run `app.py` or `app2.py` as above.
2. Open the printed URL (`http://localhost:8502` or `:8503`) in your browser.
3. Enter your two Sinhala sentences in the provided text boxes and click "Calculate Similarity".

### JSON API

1. Run `python flask_similarity_api.py`.
2. `POST /similar` with `{"articles": [...], "threshold": 0.8}` to cluster a batch of articles into events.
3. `POST /compare` with `{"reference": {...}, "articles": [...]}` to rank a list of articles against one reference article.
4. Every returned `similarity_score` already includes the word-similarity boost.

### Command Line Script

```bash
python identify_similar_news.py
```
Prompts for two sentences, then prints the boosted similarity score.

## How It Works

1. **Embeddings**: Each article (title + content) is encoded into a vector using an SBERT model (`sinhala_sbert_trained` in most scripts, `distiluse-base-multilingual-cased-v1` in `app.py`).
2. **Cosine similarity**: The base score is the cosine similarity between two embeddings, in `[0, 1]`.
3. **Word-similarity boost** (`word_similarity.py`): A `SinhalaNewsScorer` (see `sinhala_scorer.py`, `sinhala_entities.py`) computes a rare-word/entity-overlap score between the two raw texts, also in `[0, 1]`. This is scaled to `[0, 0.1]` and added to the SBERT score.
4. **Cap**: The combined score is clamped to `1.0`, so the boost can only help borderline cases — it never produces a score above the maximum.

The word-similarity model is fit once (lazily, on first use) against `sinhala_triplets_data set_large.csv` and cached in memory for the life of the process, so repeated calls don't retrain it.

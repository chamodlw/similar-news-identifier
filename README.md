# Similar News Identifier (Sinhala)

This project uses **Sentence-BERT (SBERT)** to identify the similarity between two sentences from different news sources in Sinhala. It helps to automatically identify when multiple news outlets are reporting the same event by analyzing their semantic similarity.

## Prerequisites

Make sure you have Python installed (Python 3.7+ is recommended). 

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
   *(This will install `sentence-transformers`, `torch`, `scikit-learn`, and `streamlit`)*

## How to Use

You have two ways to run the project: a Web UI or a Command Line Script.

### Option 1: Web UI (Recommended)

This gives you a user-friendly browser interface to paste sentences and see the results instantly.

1. Run the Flask app:
   ```bash
   python app.py
   ```
2. It will automatically open your web browser at `http://localhost:8501`.
3. Enter your two Sinhala sentences in the provided text boxes and click "Calculate Similarity".

### Option 2: Command Line Script

You can interactively enter sentences directly into your terminal.

1. Run the script:
   ```bash
   python identify_similar_news.py
   ```
2. The script will prompt you to enter the first sentence, and then the second sentence.
3. After entering both, it will print out the similarity score between them.

## How It Works

1. **Pre-trained Model**: Both the UI and the script use `distiluse-base-multilingual-cased-v1`, a multilingual Sentence-BERT model that supports Sinhala.
2. **Embeddings**: It converts each sentence into a numerical vector (embedding).
3. **Similarity**: It calculates the **cosine similarity** between the two sentences. A score closer to 1.0 means the sentences are highly similar.

### Summary

cd "Similar News/similar-news-identifier"
venv\Scripts\activate
python app2.py                    # Web UI, port 8503, uses sinhala_sbert_trained
python flask_similarity_api.py    # JSON API (/similar, /compare, /health), port 5002
python app.py                     # Web UI using distiluse-base-multilingual-cased-v1, port 8502
python identify_similar_news.py   # interactive CLI
python batch_similarity.py        # batch CSV scoring

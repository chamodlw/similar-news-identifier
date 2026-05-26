---
tags:
- sentence-transformers
- sentence-similarity
- feature-extraction
- generated_from_trainer
- dataset_size:1312
- loss:TripletLoss
base_model: sentence-transformers/distiluse-base-multilingual-cased-v1
pipeline_tag: sentence-similarity
library_name: sentence-transformers
---

# Sinhala SBERT (Fine-Tuned)

This is a [Sentence-Transformers](https://www.SBERT.net) model fine-tuned from **[distiluse-base-multilingual-cased-v1](https://huggingface.co/sentence-transformers/distiluse-base-multilingual-cased-v1)**. It maps Sinhala sentences and paragraphs to a 512-dimensional dense vector space for **semantic similarity** and **news clustering**.

---

## 🏃 Running Steps

### 1. Set Up Environment

**Create a virtual environment** (first time only):
```bash
python -m venv venv
```

**Activate the virtual environment:**
```bash
# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

**Install all dependencies:**
```bash
pip install -r requirements.txt
```

---

### 2. Run via Terminal

Run a batch similarity check directly from the command line:
```bash
python batch_similarity.py
```
This compares news sentences from the dataset and prints similarity scores to the terminal.

---

### 3. Run via UI (Flask Web App)

Start the Flask web interface:
```bash
python app2.py
```
Then open your browser and go to:
```
http://127.0.0.1:8503
```
Paste two Sinhala news sentences into the form and click **Check Similarity**. The app will display the similarity score and tell you if they report the **same** or **different** events.

---

## 🚀 Quick Start (Library)

### Installation
```bash
pip install -U sentence-transformers
```

### Local Usage
You can load and use the model locally:

```python
from sentence_transformers import SentenceTransformer, util

# Load the local fine-tuned model
model = SentenceTransformer("sinhala_sbert_trained")

# Sentences to compare
sentences = [
    "අයහපත් කාලගුණය හේතුවෙන් යාපනය ජනතාවට කඩිනම් සහන සැලසීමට ආපදා කළමනාකරණ මධ්‍යස්ථානය පියවර ගෙන ඇත.",
    "යාපනය ජනතාවගේ දෛනික ජීවිතයට දැඩි බලපෑම් එල්ල කරමින් ධාරානිපාත වර්ෂාවක් ඇද හැලෙමින් පවතී.",
    "යාපනය ප්‍රදේශයේ ප්‍රධාන පාසලක ආපනශාලාවෙන් ආහාර ගත් සිසුන් 216 දෙනෙකුට හදිසි අසනීප තත්ත්වයක් හටගෙන තිබේ."
]

# Generate embeddings
embeddings = model.encode(sentences)

# Get cosine similarity scores
similarity = model.similarity(embeddings, embeddings)
print("Similarity Matrix:\n", similarity)
```

---

## 📊 Model Specifications

| Property | Value |
| :--- | :--- |
| **Model Type** | Sentence Transformer |
| **Base Model** | [distiluse-base-multilingual-cased-v1](https://huggingface.co/sentence-transformers/distiluse-base-multilingual-cased-v1) |
| **Max Sequence Length** | 128 tokens |
| **Output Dimensions** | 512 dimensions |
| **Similarity Function** | Cosine Similarity |

---

## 🏋️ Training Details

- **Dataset Size:** 1,312 training samples
- **Loss Function:** `TripletLoss` with Cosine distance metric (margin = `0.5`)
- **Epochs:** 5
- **Batch Size:** 16
- **Training Time:** 1.4 minutes

---

## 🛠️ Framework Versions

* **Python:** 3.12.13
* **Sentence Transformers:** 5.4.1
* **Transformers:** 5.8.0
* **PyTorch:** 2.5.1
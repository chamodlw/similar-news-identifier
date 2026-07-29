"""
Figure 7.2.2 (Appendix B, Figure B.5)
=====================================
Histogram/density comparing cosine-similarity scores for known matching
article pairs (same event -> anchor/positive) against non-matching pairs
(different event -> anchor/negative), computed with the fine-tuned
'sinhala_sbert_trained' model. The calibrated decision threshold (0.9) is
marked with a vertical reference line.

Data sources (anchor/positive/negative triplets, real labelled news text):
    sinhala_test_dataset_30.csv                                  (30 triplets, this project)
    ../word-similar/sinhala_triplets_data set_large.csv          (~1600 triplets, same domain)

Usage:
    python plot_similarity_distribution.py
"""

import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer, util

MODEL_PATH = "sinhala_sbert_trained"
THRESHOLD = 0.9

TRIPLET_FILES = [
    "sinhala_test_dataset_30.csv",
    "../word-similar/sinhala_triplets_data set_large.csv",
]


def load_triplets():
    frames = []
    for path in TRIPLET_FILES:
        if os.path.exists(path):
            df = pd.read_csv(path, encoding="utf-8-sig")
            frames.append(df[["anchor", "positive", "negative"]])
            print(f"  Loaded {len(df)} triplets from '{path}'")
        else:
            print(f"  [skip] '{path}' not found")
    if not frames:
        raise FileNotFoundError("No triplet CSV files found.")
    combined = pd.concat(frames, ignore_index=True).dropna()
    combined = combined.drop_duplicates(subset=["anchor", "positive", "negative"])
    return combined


def main():
    print("Loading triplet datasets...")
    df = load_triplets()
    print(f"Total triplets after de-dup: {len(df)}")

    print(f"\nLoading fine-tuned model '{MODEL_PATH}'...")
    model = SentenceTransformer(MODEL_PATH)

    anchors   = df["anchor"].tolist()
    positives = df["positive"].tolist()
    negatives = df["negative"].tolist()

    print("Encoding sentences...")
    emb_anchor = model.encode(anchors,   convert_to_tensor=True, show_progress_bar=True)
    emb_pos    = model.encode(positives, convert_to_tensor=True, show_progress_bar=True)
    emb_neg    = model.encode(negatives, convert_to_tensor=True, show_progress_bar=True)

    match_scores    = util.pairwise_cos_sim(emb_anchor, emb_pos).cpu().numpy()
    nonmatch_scores = util.pairwise_cos_sim(emb_anchor, emb_neg).cpu().numpy()

    print(f"\nMatching pairs    (n={len(match_scores)}):    "
          f"mean={match_scores.mean():.3f}  std={match_scores.std():.3f}")
    print(f"Non-matching pairs (n={len(nonmatch_scores)}):    "
          f"mean={nonmatch_scores.mean():.3f}  std={nonmatch_scores.std():.3f}")

    # Simple separation check at the calibrated threshold
    tp = (match_scores >= THRESHOLD).sum()
    fn = (match_scores <  THRESHOLD).sum()
    fp = (nonmatch_scores >= THRESHOLD).sum()
    tn = (nonmatch_scores <  THRESHOLD).sum()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    print(f"\nAt threshold={THRESHOLD}:  precision={precision:.3f}  recall={recall:.3f}  "
          f"(TP={tp} FN={fn} FP={fp} TN={tn})")

    # ── Plot ──────────────────────────────────────────────────────────────────
    bins = np.linspace(0, 1, 41)
    fig, ax = plt.subplots(figsize=(8, 5.5))

    ax.hist(nonmatch_scores, bins=bins, alpha=0.6, density=True,
            label=f"Non-matching pairs (n={len(nonmatch_scores)})", color="#d62728")
    ax.hist(match_scores, bins=bins, alpha=0.6, density=True,
            label=f"Matching pairs (n={len(match_scores)})", color="#1f77b4")

    ax.axvline(THRESHOLD, color="black", linestyle="--", linewidth=1.8,
               label=f"Calibrated threshold = {THRESHOLD}")

    ax.set_xlabel("Cosine similarity score")
    ax.set_ylabel("Density")
    ax.set_title("Cosine-Similarity Distribution: Matching vs Non-Matching Article Pairs")
    ax.set_xlim(0, 1)
    ax.legend(loc="upper left")
    fig.tight_layout()

    out_path = "similarity_distribution.png"
    fig.savefig(out_path, dpi=300)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()

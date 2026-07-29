import threading

import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS
from sentence_transformers import SentenceTransformer, util

from word_similarity import apply_word_boost

app = Flask(__name__)
CORS(app)

_model = None
_model_lock = threading.Lock()

MODEL_PATH = 'sinhala_sbert_trained'
SIMILARITY_THRESHOLD = 0.8


def _get_model():
    global _model
    with _model_lock:
        if _model is None:
            print(f"Loading SBERT model from '{MODEL_PATH}'...")
            _model = SentenceTransformer(MODEL_PATH)
            print("SBERT model loaded!")
    return _model


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int):
        px, py = self.find(x), self.find(y)
        if px != py:
            self.parent[px] = py


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model_loaded': _model is not None})


@app.route('/similar', methods=['POST'])
def find_similar():
    data = request.get_json(force=True)
    articles = data.get('articles', [])
    threshold = float(data.get('threshold', SIMILARITY_THRESHOLD))
    cross_platform = bool(data.get('cross_platform', False))
    ignore_category = bool(data.get('ignore_category', False))

    if not articles:
        return jsonify({'success': True, 'clusters': [], 'total_clusters': 0, 'total_articles_clustered': 0})

    m = _get_model()

    # Group by category (or treat all as one group if ignore_category)
    by_category: dict = {}
    if ignore_category:
        by_category['all'] = articles
    else:
        for a in articles:
            cat = a.get('category', 'unknown')
            by_category.setdefault(cat, []).append(a)

    clusters = []
    cluster_idx = 1

    for category, cat_articles in by_category.items():
        if len(cat_articles) < 2:
            continue

        texts = [a.get('title', '') + ' ' + a.get('content', '') for a in cat_articles]
        embeddings = m.encode(texts, convert_to_tensor=True)
        cos_scores = util.cos_sim(embeddings, embeddings).cpu().numpy()

        # Boost each pair's SBERT score with word-level (rare-word/entity)
        # overlap, capped so the combined score never exceeds 1.0.
        n = len(cat_articles)
        for i in range(n):
            for j in range(i + 1, n):
                boosted = apply_word_boost(float(cos_scores[i][j]), texts[i], texts[j])
                cos_scores[i][j] = boosted
                cos_scores[j][i] = boosted

        uf = _UnionFind(len(cat_articles))
        for i in range(len(cat_articles)):
            for j in range(i + 1, len(cat_articles)):
                # cross_platform: only cluster articles from different sources
                if cross_platform:
                    src_i = cat_articles[i].get('source', '')
                    src_j = cat_articles[j].get('source', '')
                    if src_i == src_j:
                        continue
                if cos_scores[i][j] >= threshold:
                    uf.union(i, j)

        # Collect connected components
        groups: dict = {}
        for i in range(len(cat_articles)):
            root = uf.find(i)
            groups.setdefault(root, []).append(i)

        for member_indices in groups.values():
            if len(member_indices) < 2:
                continue

            # Use the first member as anchor for scoring
            anchor = member_indices[0]
            cluster_articles = []
            for idx in member_indices:
                sim = float(cos_scores[anchor][idx])
                cluster_articles.append({**cat_articles[idx], 'similarity_score': round(sim, 3)})

            cluster_articles.sort(key=lambda x: x['similarity_score'], reverse=True)
            cluster_articles[0]['similarity_score'] = 1.0

            longest_title = max(cluster_articles, key=lambda x: len(x.get('title', '')))
            title = longest_title['title']
            event_label = title[:60] + ('...' if len(title) > 60 else '')

            consensus = sum(a['similarity_score'] for a in cluster_articles) / len(cluster_articles)

            # When ignore_category, derive the category from the most common one in the cluster
            if ignore_category:
                cats = [a.get('category', 'unknown') for a in cluster_articles]
                derived_cat = max(set(cats), key=cats.count) if cats else 'unknown'
            else:
                derived_cat = category

            clusters.append({
                'cluster_id': f"CLU-{str(cluster_idx).zfill(3)}",
                'category': derived_cat,
                'event_label': event_label,
                'articles': cluster_articles,
                'consensus_score': round(min(0.99, consensus), 3),
            })
            cluster_idx += 1

    return jsonify({
        'success': True,
        'clusters': clusters,
        'total_clusters': len(clusters),
        'total_articles_clustered': sum(len(c['articles']) for c in clusters),
    })


@app.route('/compare', methods=['POST'])
def compare_one():
    """Compare one reference article against a list of articles and return similarity scores."""
    data = request.get_json(force=True)
    reference = data.get('reference', {})
    articles = data.get('articles', [])

    if not reference or not articles:
        return jsonify({'success': True, 'results': [], 'reference': reference})

    m = _get_model()

    ref_text = reference.get('title', '') + ' ' + reference.get('content', '')
    article_texts = [a.get('title', '') + ' ' + a.get('content', '') for a in articles]

    all_texts = [ref_text] + article_texts
    embeddings = m.encode(all_texts, convert_to_tensor=True)
    cos_scores = util.cos_sim(embeddings[0:1], embeddings[1:])[0].cpu().numpy()

    results = []
    for i, article in enumerate(articles):
        boosted = apply_word_boost(float(cos_scores[i]), ref_text, article_texts[i])
        results.append({**article, 'similarity_score': round(boosted, 3)})

    results.sort(key=lambda x: x['similarity_score'], reverse=True)

    return jsonify({'success': True, 'results': results, 'reference': reference})


if __name__ == '__main__':
    threading.Thread(target=_get_model, daemon=True).start()
    print("Starting similarity API on http://0.0.0.0:5002 ...")
    app.run(host='0.0.0.0', port=5002, debug=False)

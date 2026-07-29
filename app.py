from flask import Flask, render_template, request
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import threading

from word_similarity import apply_word_boost

app = Flask(__name__)

# Initialize model lazily to save startup time
model = None
model_lock = threading.Lock()

def get_model():
    global model
    with model_lock:
        if model is None:
            model = SentenceTransformer('distiluse-base-multilingual-cased-v1')
    return model

@app.route("/", methods=["GET", "POST"])
def index():
    score = None
    analysis = None
    s1 = ""
    s2 = ""

    if request.method == "POST":
        s1 = request.form.get("sentence1", "").strip()
        s2 = request.form.get("sentence2", "").strip()

        if s1 and s2:
            m = get_model()
            embeddings = m.encode([s1, s2])
            similarity_matrix = cosine_similarity(embeddings)
            score = apply_word_boost(float(similarity_matrix[0][1]), s1, s2)
            
            if score >= 0.9:
                analysis = "These sentences belong to the same news event."
            else:
                analysis = "These sentences do NOT belong to the same news event."

    return render_template("index.html", score=score, analysis=analysis, s1=s1, s2=s2)

if __name__ == "__main__":
    # Preload model in background to avoid long wait on first request
    threading.Thread(target=get_model).start()
    app.run(host="0.0.0.0", port=8502)

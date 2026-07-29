from flask import Flask, render_template, request
from sentence_transformers import SentenceTransformer, util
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
            print("Loading 'sinhala_sbert_trained' model...")
            model = SentenceTransformer("sinhala_sbert_trained")
            print("Model loaded successfully!")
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
            
            # Encode sentences
            e1 = m.encode(s1)
            e2 = m.encode(s2)
            
            # Calculate cosine similarity using util from sentence_transformers,
            # boosted with word-level (rare-word/entity) overlap
            raw_score = float(util.cos_sim(e1, e2).item())
            score = apply_word_boost(raw_score, s1, s2)
            
            # Prediction logic matching your similarity.py script
            if score >= 0.8:
                analysis = "SAME event — both report the same news."
            else:
                analysis = "DIFFERENT events."

    return render_template("index.html", score=score, analysis=analysis, s1=s1, s2=s2)

if __name__ == "__main__":
    # Preload model in background to avoid long wait on first request
    threading.Thread(target=get_model).start()
    print("Starting app2.py on http://127.0.0.1:8503 ...")
    app.run(host="0.0.0.0", port=8503, debug=False)

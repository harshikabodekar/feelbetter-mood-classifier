# ════════════════════════════════════════════════════════════════════
#  feelbetter — Flask API for the mood classifier (fallback service)
#  Exposes the trained ML model at a URL the Next.js app can call.
# ════════════════════════════════════════════════════════════════════

from flask import Flask, request, jsonify
from flask_cors import CORS   # lets your Next.js app (different port) call this
import joblib
import re

app = Flask(__name__)
CORS(app)  # allow cross-origin requests from your Next.js app

# ── load the trained model + vectorizer once at startup ──
print("loading model...")
model = joblib.load("mood_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
print("model loaded ✅")

# ── same cleaning function we trained with (MUST match!) ──
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ── health check route — just to test the server is alive ──
@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "feelbetter mood classifier is running 🌊"})

# ── the main prediction route ──
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        text = data.get("text", "")

        if not text.strip():
            return jsonify({"error": "no text provided"}), 400

        # clean → vectorize → predict
        cleaned = clean_text(text)
        X = vectorizer.transform([cleaned])
        mood = model.predict(X)[0]

        # also get confidence (how sure the model is)
        probs = model.predict_proba(X)[0]
        confidence = float(max(probs))

        return jsonify({
            "mood": mood,
            "confidence": round(confidence, 3),
            "source": "ml-fallback"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── run the server on port 5000 ──
if __name__ == "__main__":
    app.run(port=5000, debug=True)
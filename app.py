from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle, os

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")

try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    print("Model loaded successfully!")
    MODEL_READY = True
except Exception as e:
    print("Model load failed:", e)
    MODEL_READY = False


@app.route("/")
def home():
    return jsonify({"message": "Fake News Detection Backend Running"})


@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL_READY:
        return jsonify({"error": "Model not loaded"}), 500

    data = request.get_json()
    text = data.get("text", "")

    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]

    return jsonify({"prediction": "fake" if pred == 1 else "real"})


if __name__ == "__main__":
    app.run(debug=True)

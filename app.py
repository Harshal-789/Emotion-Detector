"""
app.py — Flask backend for the Emotion Detection web dashboard.
Loads the pre-trained BiLSTM model and serves predictions via /predict API.
"""

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import torch
import pickle
import os

from models.sequence_models import SequenceModel

app = Flask(__name__)
CORS(app)

# ── Load model artifacts ───────────────────────────────────────
model = None
preprocessor = None
class_names = None

EMOTION_EMOJIS = {
    "sadness": "😢",
    "joy": "😊",
    "love": "❤️",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲",
}

EMOTION_COLORS = {
    "sadness": "#3B82F6",
    "joy": "#F59E0B",
    "love": "#EC4899",
    "anger": "#EF4444",
    "fear": "#8B5CF6",
    "surprise": "#10B981",
}


def load_model():
    """Load the trained BiLSTM model and preprocessor from disk."""
    global model, preprocessor, class_names

    if not os.path.exists("best_bilstm.pth"):
        print("[App] WARNING: best_bilstm.pth not found. Run export_model.py first.")
        return False

    with open("preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)
    with open("class_names.pkl", "rb") as f:
        class_names = pickle.load(f)
    with open("model_config.pkl", "rb") as f:
        config = pickle.load(f)

    model = SequenceModel(
        vocab_size=config["vocab_size"],
        embed_dim=config["embed_dim"],
        hidden_dim=config["hidden_dim"],
        num_classes=config["num_classes"],
        model_type="BiLSTM",
        num_layers=config["num_layers"],
        dropout_rate=config["dropout"],
    )
    model.load_state_dict(torch.load("best_bilstm.pth", map_location="cpu", weights_only=True))
    model.eval()
    print("[App] Model loaded successfully!")
    return True


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    data = request.get_json()
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400

    # Preprocess
    input_tensor = preprocessor.text_to_sequence_single(text)

    # Predict
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)

    emotion = class_names[predicted_idx.item()]
    conf = confidence.item()

    return jsonify({
        "emotion": emotion,
        "confidence": round(conf * 100, 1),
        "emoji": EMOTION_EMOJIS.get(emotion, "🤔"),
        "color": EMOTION_COLORS.get(emotion, "#6B7280"),
        "all_scores": {
            name: round(probabilities[0][i].item() * 100, 1)
            for i, name in enumerate(class_names)
        },
    })


if __name__ == "__main__":
    load_model()
    app.run(debug=False, port=5000)

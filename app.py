
import os
import tempfile
import numpy as np
import librosa
import joblib

from flask import Flask, request, jsonify, render_template
from utils import extract_features
from pydub import AudioSegment

# --------------------------------
# PATHS
# --------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates")
)

app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

# --------------------------------
# LOAD MODEL AND LABELS
# --------------------------------

model = joblib.load(os.path.join(BASE_DIR, "cough_model.pkl"))
categories = joblib.load(os.path.join(BASE_DIR, "labels.pkl"))

print("Model loaded successfully")
print("Categories:", categories)
print("Model classes:", model.classes_)

# --------------------------------
# HOME PAGE
# --------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------
# AUDIO PREDICTION
# --------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    if "audio" not in request.files:
        return jsonify({"error": "No audio file received"}), 400

    file = request.files["audio"]

    if not file.filename:
        return jsonify({"error": "No file selected"}), 400

    temp_path = None

    try:
        # Save upload with a temporary unique filename
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False,
            dir=BASE_DIR
        ) as temp:
            temp_path = temp.name
            file.save(temp_path)

        if os.path.getsize(temp_path) == 0:
            return jsonify({"error": "Uploaded audio is empty"}), 400

        # --------------------------------
        # LOAD AUDIO
        # --------------------------------

        try:
            y, sr = librosa.load(
                temp_path,
                sr=22050,
                mono=True
            )

        except Exception as e:
            print("Librosa error:", e)

            audio = AudioSegment.from_file(temp_path)
            audio = audio.set_frame_rate(22050).set_channels(1)

            samples = np.array(
                audio.get_array_of_samples()
            )

            y = samples.astype(np.float32) / 32768.0
            sr = 22050

        if len(y) == 0:
            return jsonify({"error": "No audio data found"}), 400

        # --------------------------------
        # AUDIO VALIDATION
        # --------------------------------

        peak = float(np.max(np.abs(y)))

        print("Sample rate:", sr)
        print("Original duration:", len(y) / sr)
        print("Peak amplitude:", peak)

        if peak < 0.001:
            return jsonify({
                "error": "Audio is too quiet. Please record again."
            }), 400

        # --------------------------------
        # PAD OR TRIM TO 6 SECONDS
        # --------------------------------

        target_len = 6 * sr

        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        else:
            y = y[:target_len]

        # --------------------------------
        # FEATURE EXTRACTION
        # --------------------------------

        features = extract_features(y, sr)

        if features is None:
            return jsonify({
                "error": "Feature extraction failed"
            }), 500

        features = np.asarray(features, dtype=np.float32)

        if features.shape != (42,):
            return jsonify({
                "error": "Unexpected feature shape: " + str(features.shape)
            }), 500

        print("Feature shape:", features.shape)

        # --------------------------------
        # PREDICTION
        # --------------------------------

        pred = model.predict([features])[0]

        if int(pred) < 0 or int(pred) >= len(categories):
            return jsonify({
                "error": "Model returned an unknown class"
            }), 500

        label = categories[int(pred)]

        probs = model.predict_proba([features])[0]

        prob_dict = {
            categories[int(cls)]: round(float(prob) * 100, 2)
            for cls, prob in zip(model.classes_, probs)
        }

        print("\nPrediction:", label)
        print("Probabilities:", prob_dict)

        return jsonify({
            "label": label,
            "probabilities": prob_dict
        })

    except Exception as e:

        print("Prediction error:", repr(e))

        return jsonify({
            "error": str(e)
        }), 500

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# --------------------------------
# FILE SIZE ERROR
# --------------------------------

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "Audio file is too large. Maximum size is 20 MB."
    }), 413


# --------------------------------
# RUN FLASK
# --------------------------------

if __name__ == "__main__":
    app.run(debug=True)

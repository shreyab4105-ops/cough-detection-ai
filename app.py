
import os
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
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")

app = Flask(__name__, template_folder=TEMPLATE_DIR)

AudioSegment.converter = (
    r"C:\Users\ACER\Downloads\ffmpeg-8.1-essentials_build\bin\ffmpeg.exe"
)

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
        return jsonify({"error": "No audio uploaded"}), 400

    file = request.files["audio"]

    temp_path = os.path.join(BASE_DIR, "temp.wav")

    try:

        file.save(temp_path)

        # Load audio
        try:
            y, sr = librosa.load(
                temp_path,
                sr=22050,
                mono=True
            )

        except Exception as audio_error:
            print("Librosa loading error:", audio_error)

            audio = AudioSegment.from_file(temp_path)
            audio = audio.set_frame_rate(22050).set_channels(1)

            y = np.array(
                audio.get_array_of_samples(),
                dtype=np.float32
            )

            y = y / 32768.0
            sr = 22050

        # --------------------------------
        # PAD OR TRIM TO 6 SECONDS
        # --------------------------------

        target_len = 6 * sr

        if len(y) < target_len:
            y = np.pad(
                y,
                (0, target_len - len(y))
            )
        else:
            y = y[:target_len]

        print("\nAudio sample rate:", sr)
        print("Audio duration:", len(y) / sr)
        print("Audio maximum amplitude:", np.max(np.abs(y)))

        # --------------------------------
        # FEATURE EXTRACTION
        # --------------------------------

        features = extract_features(y, sr)

        if features is None:
            return jsonify({
                "error": "Feature extraction failed"
            }), 500

        print("Feature shape:", features.shape)
        print("Feature values:", features)

        # --------------------------------
        # PREDICTION
        # --------------------------------

        pred = model.predict([features])[0]

        label = categories[int(pred)]

        probs = model.predict_proba([features])[0]

        prob_dict = {
            categories[int(cls)]: float(prob)
            for cls, prob in zip(model.classes_, probs)
        }

        # --------------------------------
        # PRINT RESULTS IN TERMINAL
        # --------------------------------

        print("\n------------------------------")
        print("PREDICTION:", label)
        print("------------------------------")

        for category, probability in prob_dict.items():
            print(
                category,
                ":",
                round(probability * 100, 2),
                "%"
            )

        print("------------------------------\n")

        return jsonify({
            "label": label,
            "probabilities": prob_dict
        })

    except Exception as e:

        print("Prediction error:", str(e))

        return jsonify({
            "error": str(e)
        }), 500

    finally:

        if os.path.exists(temp_path):
            os.remove(temp_path)


# --------------------------------
# RUN FLASK
# --------------------------------

if __name__ == "__main__":
    app.run(debug=True)

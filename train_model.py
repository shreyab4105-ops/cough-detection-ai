
import os
import glob
import random
import numpy as np
import librosa
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.utils import shuffle

from utils import extract_features


# =====================================
# 1. PATHS AND CATEGORIES
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "Source")

MODEL_PATH = os.path.join(BASE_DIR, "cough_model.pkl")
LABEL_PATH = os.path.join(BASE_DIR, "labels.pkl")

categories = [
    "Asthama",
    "CROUP",
    "LTRI",
    "NORMAL",
    "PNEUMONIA",
    "URTI"
]

X = []
y = []

random.seed(42)

print("Training categories:", categories)


# =====================================
# 2. LOAD AUDIO FILES
# =====================================

for idx, category in enumerate(categories):

    folder = os.path.join(DATA_DIR, category)

    if not os.path.exists(folder):
        print("Folder not found:", folder)
        continue

    files = (
        glob.glob(os.path.join(folder, "*.wav")) +
        glob.glob(os.path.join(folder, "*.WAV"))
    )

    random.shuffle(files)

    print(category, "files:", len(files))

    for file_path in files:

        try:
            audio, sr = librosa.load(
                file_path,
                sr=22050,
                mono=True
            )

            if len(audio) == 0:
                continue

            # Convert audio to 6 seconds
            target_length = 6 * sr

            if len(audio) < target_length:
                audio = np.pad(
                    audio,
                    (0, target_length - len(audio))
                )
            else:
                audio = audio[:target_length]

            # Extract features
            features = extract_features(audio, sr)

            if features is not None and len(features) == 42:
                X.append(features)
                y.append(idx)

        except Exception as e:
            print("Error processing:", file_path, e)


# =====================================
# 3. CONVERT TO NUMPY ARRAYS
# =====================================

X = np.array(X, dtype=np.float32)
y = np.array(y)

print("\nTotal samples:", len(X))

if len(X) == 0:
    raise ValueError("No audio samples found. Check the Source folder.")

if len(np.unique(y)) < 2:
    raise ValueError("At least two classes are required.")

if X.shape[1] != 42:
    raise ValueError("Expected 42 features, got " + str(X.shape[1]))


# =====================================
# 4. SHUFFLE DATA
# =====================================

X, y = shuffle(
    X,
    y,
    random_state=42
)


# =====================================
# 5. SPLIT DATASET
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# =====================================
# 6. RANDOM FOREST CLASSIFIER
# =====================================

model = RandomForestClassifier(
    n_estimators=500,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining model...")

model.fit(X_train, y_train)


# =====================================
# 7. PREDICTION
# =====================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL ACCURACY ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")


# =====================================
# 8. CLASSIFICATION REPORT
# =====================================

print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_test,
    y_pred,
    labels=list(range(len(categories))),
    target_names=categories,
    zero_division=0
)

print(report)


# =====================================
# 9. CONFUSION MATRIX
# =====================================

print("\n========== CONFUSION MATRIX ==========")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(len(categories)))
)

print(cm)


# =====================================
# 10. CLASS-WISE CORRECT PREDICTIONS
# =====================================

print("\n========== CLASS-WISE RESULTS ==========")

for idx, category in enumerate(categories):

    total = np.sum(y_test == idx)

    correct = np.sum(
        (y_test == idx) & (y_pred == idx)
    )

    if total > 0:
        class_accuracy = (correct / total) * 100
    else:
        class_accuracy = 0

    print(
        category,
        ":",
        round(class_accuracy, 2),
        "% (",
        correct,
        "/",
        total,
        ")"
    )


# =====================================
# 11. SAVE MODEL AND LABELS
# =====================================

joblib.dump(model, MODEL_PATH)
joblib.dump(categories, LABEL_PATH)

print("\n========== SAVING ==========")

print("Model saved:", MODEL_PATH)
print("Labels saved:", LABEL_PATH)

print("\nTraining completed successfully!")

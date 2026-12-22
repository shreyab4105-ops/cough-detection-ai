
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
# 1. DATASET PATH
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "Source")

categories = [
    'Asthama',
    'CROUP',
    'LTRI',
    'NORMAL',
    'PNEUMONIA',
    'URTI'
]

X = []
y = []

random.seed(42)

print("\n========== COUGH DETECTION TRAINING ==========")
print("Training categories:", categories)


# =====================================
# 2. LOAD AUDIO FILES
# =====================================

for idx, cat in enumerate(categories):

    folder = os.path.join(DATA_DIR, cat)

    if not os.path.isdir(folder):
        print("Folder not found:", folder)
        continue

    files = (
        glob.glob(os.path.join(folder, "*.wav")) +
        glob.glob(os.path.join(folder, "*.WAV"))
    )

    random.shuffle(files)

    print(cat, "files:", len(files))

    for f in files:

        try:
            y_audio, sr = librosa.load(
                f,
                sr=22050,
                mono=True
            )

            if len(y_audio) == 0:
                continue

            # Pad or trim audio to 6 seconds
            target_len = 6 * sr

            if len(y_audio) < target_len:
                y_audio = np.pad(
                    y_audio,
                    (0, target_len - len(y_audio))
                )
            else:
                y_audio = y_audio[:target_len]

            # Extract 42 features
            features = extract_features(y_audio, sr)

            if features is not None and len(features) == 42:
                X.append(features)
                y.append(idx)

        except Exception as e:
            print("Error processing:", f, e)


# =====================================
# 3. CONVERT DATA
# =====================================

X = np.array(X, dtype=np.float32)
y = np.array(y)

print("\nTotal samples:", len(X))

if len(X) == 0:
    raise ValueError("No audio files found. Check your Source folder.")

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
# 5. TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# =====================================
# 6. RANDOM FOREST MODEL
# =====================================

model = RandomForestClassifier(
    n_estimators=500,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)


# =====================================
# 7. PREDICTION AND ACCURACY
# =====================================

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)

print("\n========== MODEL ACCURACY ==========")

print("Accuracy:", round(acc * 100, 2), "%")


# =====================================
# 8. CLASSIFICATION REPORT
# =====================================

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred,
        labels=list(range(len(categories))),
        target_names=categories,
        zero_division=0
    )
)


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
# 10. CLASS-WISE ACCURACY
# =====================================

print("\n========== CLASS-WISE ACCURACY ==========")

for idx, cat in enumerate(categories):

    total = np.sum(y_test == idx)

    correct = np.sum(
        (y_test == idx) & (y_pred == idx)
    )

    accuracy = (
        (correct / total) * 100
        if total > 0 else 0
    )

    print(
        f"{cat}: {accuracy:.2f}% "
        f"({correct}/{total})"
    )


# =====================================
# 11. SAVE MODEL AND LABELS
# =====================================

MODEL_PATH = os.path.join(BASE_DIR, "cough_model.pkl")
LABEL_PATH = os.path.join(BASE_DIR, "labels.pkl")

joblib.dump(model, MODEL_PATH)
joblib.dump(categories, LABEL_PATH)

print("\n========== SAVING COMPLETE ==========")

print("Model saved:", MODEL_PATH)
print("Labels saved:", LABEL_PATH)

print("\nTraining completed successfully!")

# ==========================================================
# train_v3_fixed.py
# Multi-dataset Speech Emotion Recognition
# RAVDESS + TESS + CREMA-D
# Unified Labels:
# angry, disgust, fearful, happy, neutral, sad, surprised
# ==========================================================

import os
import glob
import random
import numpy as np
import librosa
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D,
    MaxPooling1D,
    BatchNormalization,
    Dropout,
    Dense,
    LSTM,
    Bidirectional
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)
from tensorflow.keras.utils import to_categorical

# ==========================================================
# CONFIG
# ==========================================================

DATASET_ROOT = "dataset"

RAVDESS_PATH = os.path.join(DATASET_ROOT, "RAVDESS")
TESS_PATH = os.path.join(DATASET_ROOT, "TESS")
CREMA_PATH = os.path.join(DATASET_ROOT, "CREMA-D")

MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "emotion_model_v3.h5")
LABEL_PATH = os.path.join(MODEL_DIR, "label_encoder_v3.pkl")

SAMPLE_RATE = 22050
MFCC_NUM = 40
MAX_PAD_LEN = 174

TEST_SIZE = 0.2
RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = 60

os.makedirs(MODEL_DIR, exist_ok=True)

# ==========================================================
# UNIFIED LABELS
# ==========================================================

VALID_LABELS = [
    "angry",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
    "surprised"
]

# ==========================================================
# AUGMENTATION
# ==========================================================

def add_noise(audio):
    noise = np.random.randn(len(audio))
    return audio + 0.003 * noise


def time_stretch(audio):
    rate = random.uniform(0.9, 1.1)
    return librosa.effects.time_stretch(audio, rate=rate)


def pitch_shift(audio, sr):
    steps = random.uniform(-2, 2)
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=steps)


# ==========================================================
# FEATURE EXTRACTION
# Output shape: (40, 174)
# ==========================================================

def extract_feature(file_path, augment=False):
    try:
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)

        if augment:
            r = random.random()

            if r < 0.33:
                audio = add_noise(audio)
            elif r < 0.66:
                audio = time_stretch(audio)
            else:
                audio = pitch_shift(audio, sr)

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=MFCC_NUM
        )

        if mfcc.shape[1] < MAX_PAD_LEN:
            pad = MAX_PAD_LEN - mfcc.shape[1]
            mfcc = np.pad(
                mfcc,
                pad_width=((0, 0), (0, pad)),
                mode="constant"
            )
        else:
            mfcc = mfcc[:, :MAX_PAD_LEN]

        return mfcc

    except Exception as e:
        print("Feature Error:", file_path, e)
        return None


# ==========================================================
# LABEL PARSERS
# ==========================================================

# ---------- RAVDESS ----------
ravdess_map = {
    "01": "neutral",
    "02": "neutral",     # calm -> neutral
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

def parse_ravdess(file_path):
    name = os.path.basename(file_path)
    parts = name.split("-")

    if len(parts) < 3:
        return None

    code = parts[2]
    return ravdess_map.get(code)


# ---------- TESS ----------
def parse_tess(file_path):
    folder = os.path.basename(os.path.dirname(file_path)).lower()

    if "angry" in folder:
        return "angry"
    if "disgust" in folder:
        return "disgust"
    if "fear" in folder:
        return "fearful"
    if "happy" in folder:
        return "happy"
    if "neutral" in folder:
        return "neutral"
    if "sad" in folder:
        return "sad"
    if "ps" in folder:
        return "surprised"

    return None


# ---------- CREMA-D ----------
crema_map = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fearful",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad"
}

def parse_crema(file_path):
    name = os.path.basename(file_path)
    parts = name.split("_")

    if len(parts) < 3:
        return None

    code = parts[2].upper()
    return crema_map.get(code)


# ==========================================================
# LOAD DATASET
# ==========================================================

X = []
y = []


def add_sample(file_path, label):
    if label not in VALID_LABELS:
        return

    feat = extract_feature(file_path, augment=False)

    if feat is not None:
        X.append(feat)
        y.append(label)

        # Add augmented copy
        feat2 = extract_feature(file_path, augment=True)

        if feat2 is not None:
            X.append(feat2)
            y.append(label)


# ---------- RAVDESS ----------
rav_files = glob.glob(
    os.path.join(RAVDESS_PATH, "Actor_*", "*.wav")
)

for f in rav_files:
    add_sample(f, parse_ravdess(f))


# ---------- TESS ----------
tess_files = glob.glob(
    os.path.join(TESS_PATH, "*", "*.wav")
)

for f in tess_files:
    add_sample(f, parse_tess(f))


# ---------- CREMA-D ----------
crema_files = glob.glob(
    os.path.join(CREMA_PATH, "*.wav")
)

for f in crema_files:
    add_sample(f, parse_crema(f))


# ==========================================================
# PREPARE DATA
# ==========================================================

X = np.array(X)
y = np.array(y)

print("====================================")
print("TOTAL SAMPLES:", len(X))
print("RAW SHAPE:", X.shape)
print("====================================")

# Shuffle
idx = np.random.permutation(len(X))
X = X[idx]
y = y[idx]

# IMPORTANT:
# Convert from (samples, 40, 174)
# to      (samples, 174, 40)
# for Conv1D/LSTM

X = np.transpose(X, (0, 2, 1))

print("MODEL INPUT SHAPE:", X.shape)

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_cat = to_categorical(y_encoded)

joblib.dump(le, LABEL_PATH)

print("CLASSES:", list(le.classes_))


# ==========================================================
# SPLIT DATA
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_cat,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_cat
)


# ==========================================================
# CLASS WEIGHT
# ==========================================================

y_classes = np.argmax(y_train, axis=1)

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_classes),
    y=y_classes
)

class_weights = dict(enumerate(weights))


# ==========================================================
# MODEL
# Input shape = (174 time steps, 40 features)
# ==========================================================

model = Sequential()

model.add(
    Conv1D(
        64,
        3,
        activation="relu",
        input_shape=(MAX_PAD_LEN, MFCC_NUM)
    )
)
model.add(BatchNormalization())
model.add(MaxPooling1D(2))
model.add(Dropout(0.2))

model.add(
    Conv1D(
        128,
        3,
        activation="relu"
    )
)
model.add(BatchNormalization())
model.add(MaxPooling1D(2))
model.add(Dropout(0.2))

model.add(Bidirectional(LSTM(64)))

model.add(Dense(128, activation="relu"))
model.add(Dropout(0.3))

model.add(Dense(len(VALID_LABELS), activation="softmax"))

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ==========================================================
# CALLBACKS
# ==========================================================

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        verbose=1
    ),

    ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
]


# ==========================================================
# TRAIN
# ==========================================================

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    class_weight=class_weights,
    verbose=1
)


# ==========================================================
# EVALUATE
# ==========================================================

loss, acc = model.evaluate(X_test, y_test, verbose=0)

print("====================================")
print("FINAL TEST ACCURACY:", round(acc * 100, 2), "%")
print("MODEL SAVED:", MODEL_PATH)
print("LABEL SAVED:", LABEL_PATH)
print("====================================")
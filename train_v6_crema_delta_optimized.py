import os
import glob
import json
import random
from collections import Counter

import numpy as np
import librosa
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Conv1D,
    MaxPooling1D,
    BatchNormalization,
    Dropout,
    Dense,
    LSTM,
    Bidirectional,
    GlobalAveragePooling1D,
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
    CSVLogger,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical


DATASET_ROOT = "dataset"

RAVDESS_PATH = os.path.join(DATASET_ROOT, "RAVDESS")
TESS_PATH = os.path.join(DATASET_ROOT, "TESS")
CREMA_PATH = os.path.join(DATASET_ROOT, "CREMA_D")

MODEL_DIR = "model"
REPORT_DIR = "reports"

MODEL_PATH = os.path.join(MODEL_DIR, "emotion_model_v6_crema_delta_optimized.h5")
LABEL_PATH = os.path.join(MODEL_DIR, "label_encoder_v6_crema_delta_optimized.pkl")
HISTORY_CSV_PATH = os.path.join(REPORT_DIR, "training_history_v6_crema_delta_optimized.csv")
REPORT_TXT_PATH = os.path.join(REPORT_DIR, "classification_report_v6_crema_delta_optimized.txt")
CONFUSION_MATRIX_PATH = os.path.join(REPORT_DIR, "confusion_matrix_v6_crema_delta_optimized.png")
DATASET_SUMMARY_PATH = os.path.join(REPORT_DIR, "dataset_summary_v6_crema_delta_optimized.json")

SAMPLE_RATE = 22050
MFCC_NUM = 40
FEATURE_NUM = MFCC_NUM * 3
MAX_PAD_LEN = 174

TEST_SIZE = 0.2
VAL_SIZE = 0.1
RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = 80
AUGMENT_PER_TRAIN_SAMPLE = 1
LEARNING_RATE = 3e-4

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

VALID_LABELS = [
    "angry",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
    "surprised",
]


def add_noise(audio):
    noise = np.random.randn(len(audio))
    return audio + 0.0025 * noise


def time_stretch(audio):
    rate = random.uniform(0.92, 1.08)
    return librosa.effects.time_stretch(audio, rate=rate)


def pitch_shift(audio, sr):
    steps = random.uniform(-1.5, 1.5)
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=steps)


def apply_random_augmentation(audio, sr):
    r = random.random()
    if r < 0.34:
        return add_noise(audio)
    if r < 0.67:
        return time_stretch(audio)
    return pitch_shift(audio, sr)


def normalize_feature(feature):
    mean = np.mean(feature, axis=1, keepdims=True)
    std = np.std(feature, axis=1, keepdims=True) + 1e-8
    return (feature - mean) / std


def extract_feature(file_path, augment=False):
    try:
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)

        audio, _ = librosa.effects.trim(audio, top_db=25)
        if len(audio) < 512:
            return None

        if augment:
            audio = apply_random_augmentation(audio, sr)

        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=MFCC_NUM)
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)

        feature = np.vstack([mfcc, delta, delta2])
        feature = normalize_feature(feature)

        if feature.shape[1] < MAX_PAD_LEN:
            pad = MAX_PAD_LEN - feature.shape[1]
            feature = np.pad(feature, pad_width=((0, 0), (0, pad)), mode="constant")
        else:
            feature = feature[:, :MAX_PAD_LEN]

        return feature.T

    except Exception as e:
        print(f"[FEATURE ERROR] {file_path}: {e}")
        return None


ravdess_map = {
    "01": "neutral",
    "02": "neutral",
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
    return ravdess_map.get(parts[2])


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
    if "ps" in folder or "pleasant" in folder or "surprise" in folder:
        return "surprised"

    return None


crema_map = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fearful",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}


def parse_crema(file_path):
    name = os.path.basename(file_path)
    parts = name.split("_")
    if len(parts) < 3:
        return None
    return crema_map.get(parts[2].upper())


def collect_samples():
    samples = []

    for file_path in glob.glob(os.path.join(RAVDESS_PATH, "Actor_*", "*.wav")):
        label = parse_ravdess(file_path)
        if label in VALID_LABELS:
            samples.append({"path": file_path, "label": label, "dataset": "RAVDESS"})

    for file_path in glob.glob(os.path.join(TESS_PATH, "**", "*.wav"), recursive=True):
        label = parse_tess(file_path)
        if label in VALID_LABELS:
            samples.append({"path": file_path, "label": label, "dataset": "TESS"})

    for file_path in glob.glob(os.path.join(CREMA_PATH, "**", "*.wav"), recursive=True):
        label = parse_crema(file_path)
        if label in VALID_LABELS:
            samples.append({"path": file_path, "label": label, "dataset": "CREMA_D"})

    return samples


def build_features(samples, augment_train=False):
    X, y = [], []

    for idx, item in enumerate(samples, start=1):
        feat = extract_feature(item["path"], augment=False)
        if feat is not None:
            X.append(feat)
            y.append(item["label"])

        if augment_train:
            for _ in range(AUGMENT_PER_TRAIN_SAMPLE):
                feat_aug = extract_feature(item["path"], augment=True)
                if feat_aug is not None:
                    X.append(feat_aug)
                    y.append(item["label"])

        if idx % 500 == 0:
            print(f"Processed {idx}/{len(samples)} files...")

    return np.array(X), np.array(y)


def save_dataset_summary(all_samples, train_samples, val_samples, test_samples):
    def count_by_label(samples):
        return dict(Counter([s["label"] for s in samples]))

    def count_by_dataset(samples):
        return dict(Counter([s["dataset"] for s in samples]))

    summary = {
        "total_original_files": len(all_samples),
        "split_config": {
            "test_size": TEST_SIZE,
            "val_size_from_train": VAL_SIZE,
            "random_state": RANDOM_STATE,
            "augment_per_train_sample": AUGMENT_PER_TRAIN_SAMPLE,
            "feature_type": "MFCC + Delta + Delta-Delta + per-file standardization + trim silence",
            "feature_shape": [MAX_PAD_LEN, FEATURE_NUM],
            "learning_rate": LEARNING_RATE,
        },
        "all_by_label": count_by_label(all_samples),
        "train_original_by_label": count_by_label(train_samples),
        "val_original_by_label": count_by_label(val_samples),
        "test_original_by_label": count_by_label(test_samples),
        "all_by_dataset": count_by_dataset(all_samples),
        "train_original_by_dataset": count_by_dataset(train_samples),
        "val_original_by_dataset": count_by_dataset(val_samples),
        "test_original_by_dataset": count_by_dataset(test_samples),
    }

    with open(DATASET_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n========== DATASET SUMMARY ==========")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Saved:", DATASET_SUMMARY_PATH)
    print("=====================================\n")


def build_model():
    inputs = Input(shape=(MAX_PAD_LEN, FEATURE_NUM))

    x = Conv1D(96, 5, activation="relu", padding="same")(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.25)(x)

    x = Conv1D(192, 5, activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.30)(x)

    x = Conv1D(256, 3, activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = Dropout(0.30)(x)

    x = Bidirectional(LSTM(96, return_sequences=True))(x)
    x = GlobalAveragePooling1D()(x)

    x = Dense(192, activation="relu")(x)
    x = BatchNormalization()(x)
    x = Dropout(0.40)(x)

    x = Dense(96, activation="relu")(x)
    x = Dropout(0.30)(x)

    outputs = Dense(len(VALID_LABELS), activation="softmax")(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def main():
    all_samples = collect_samples()

    if not all_samples:
        raise RuntimeError("Không tìm thấy dữ liệu. Kiểm tra dataset/RAVDESS, dataset/TESS, dataset/CREMA_D.")

    print("TOTAL ORIGINAL FILES:", len(all_samples))
    print("DATASET COUNTS:", dict(Counter([s["dataset"] for s in all_samples])))
    print("LABEL COUNTS:", dict(Counter([s["label"] for s in all_samples])))

    labels_for_split = [s["label"] for s in all_samples]

    train_val_samples, test_samples = train_test_split(
        all_samples,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels_for_split,
    )

    labels_train_val = [s["label"] for s in train_val_samples]

    train_samples, val_samples = train_test_split(
        train_val_samples,
        test_size=VAL_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels_train_val,
    )

    save_dataset_summary(all_samples, train_samples, val_samples, test_samples)

    X_train, y_train_text = build_features(train_samples, augment_train=True)
    X_val, y_val_text = build_features(val_samples, augment_train=False)
    X_test, y_test_text = build_features(test_samples, augment_train=False)

    print("========== FEATURE SHAPES ==========")
    print("X_train:", X_train.shape, "y_train:", y_train_text.shape)
    print("X_val:  ", X_val.shape, "y_val:  ", y_val_text.shape)
    print("X_test: ", X_test.shape, "y_test: ", y_test_text.shape)
    print("====================================\n")

    le = LabelEncoder()
    le.fit(VALID_LABELS)

    y_train_encoded = le.transform(y_train_text)
    y_val_encoded = le.transform(y_val_text)
    y_test_encoded = le.transform(y_test_text)

    y_train = to_categorical(y_train_encoded, num_classes=len(VALID_LABELS))
    y_val = to_categorical(y_val_encoded, num_classes=len(VALID_LABELS))
    y_test = to_categorical(y_test_encoded, num_classes=len(VALID_LABELS))

    joblib.dump(le, LABEL_PATH)

    print("CLASSES:", list(le.classes_))
    print("Label encoder saved:", LABEL_PATH)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train_encoded),
        y=y_train_encoded,
    )
    class_weights = dict(enumerate(weights))
    print("CLASS WEIGHTS:", class_weights)

    model = build_model()

    print("\n========== MODEL SUMMARY ==========")
    model.summary()
    print("===================================\n")

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1,
        ),
        ModelCheckpoint(
            MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        CSVLogger(HISTORY_CSV_PATH),
    ]

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1,
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=0)

    print("\n========== FINAL HELD-OUT TEST RESULT ==========")
    print("TEST LOSS:", round(float(loss), 4))
    print("TEST ACCURACY:", round(float(acc) * 100, 2), "%")
    print("MODEL SAVED:", MODEL_PATH)
    print("LABEL SAVED:", LABEL_PATH)
    print("TRAINING HISTORY SAVED:", HISTORY_CSV_PATH)
    print("================================================\n")

    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = np.argmax(y_test, axis=1)

    report = classification_report(
        y_true,
        y_pred,
        target_names=list(le.classes_),
        digits=4,
        zero_division=0,
    )

    print("========== CLASSIFICATION REPORT ==========")
    print(report)

    with open(REPORT_TXT_PATH, "w", encoding="utf-8") as f:
        f.write("FINAL HELD-OUT TEST RESULT\n")
        f.write(f"TEST LOSS: {round(float(loss), 4)}\n")
        f.write(f"TEST ACCURACY: {round(float(acc) * 100, 2)}%\n\n")
        f.write(report)

    print("Classification report saved:", REPORT_TXT_PATH)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(le.classes_))

    fig, ax = plt.subplots(figsize=(10, 8))
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=True)
    plt.title("Confusion Matrix - Voice Tone Model v6 Optimized")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=200)
    plt.close()

    print("Confusion matrix saved:", CONFUSION_MATRIX_PATH)


if __name__ == "__main__":
    main()

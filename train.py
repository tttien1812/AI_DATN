import os
import glob
import numpy as np
import librosa
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, MaxPooling1D, Flatten, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# ===============================
# CONFIG
# ===============================
DATASET_PATH = "dataset/RAVDESS"
MODEL_PATH = "model/emotion_model.h5"
LABEL_PATH = "model/label_encoder.pkl"

SAMPLE_RATE = 22050
MFCC_NUM = 40
MAX_PAD_LEN = 174   # fixed length

# ===============================
# LABEL MAP
# ===============================
emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

# ===============================
# EXTRACT FEATURE
# ===============================
def extract_feature(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=MFCC_NUM
        )

        # padding / truncate
        if mfcc.shape[1] < MAX_PAD_LEN:
            pad_width = MAX_PAD_LEN - mfcc.shape[1]
            mfcc = np.pad(mfcc, pad_width=((0,0),(0,pad_width)), mode='constant')
        else:
            mfcc = mfcc[:, :MAX_PAD_LEN]

        return mfcc

    except Exception as e:
        print("Error:", file_path, e)
        return None

# ===============================
# LOAD DATASET
# ===============================
X = []
y = []

files = glob.glob(os.path.join(DATASET_PATH, "Actor_*", "*.wav"))

print("Found files:", len(files))

for file in files:
    filename = os.path.basename(file)

    parts = filename.split("-")
    emotion_code = parts[2]

    label = emotion_map.get(emotion_code)

    feature = extract_feature(file)

    if feature is not None:
        X.append(feature)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("X shape:", X.shape)
print("y shape:", y.shape)

# reshape for CNN
X = X.reshape(X.shape[0], X.shape[1], X.shape[2])

# ===============================
# ENCODE LABEL
# ===============================
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_cat = to_categorical(y_encoded)

# save encoder
os.makedirs("model", exist_ok=True)
joblib.dump(le, LABEL_PATH)

# ===============================
# SPLIT DATA
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat,
    test_size=0.2,
    random_state=42,
    stratify=y_cat
)

# ===============================
# MODEL
# ===============================
model = Sequential()

model.add(Conv1D(64, 3, activation='relu', input_shape=(MFCC_NUM, MAX_PAD_LEN)))
model.add(MaxPooling1D(2))

model.add(Conv1D(128, 3, activation='relu'))
model.add(MaxPooling1D(2))

model.add(Flatten())

model.add(Dense(128, activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(y_cat.shape[1], activation='softmax'))

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ===============================
# TRAIN
# ===============================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=32,
    callbacks=[early_stop]
)

# ===============================
# EVALUATE
# ===============================
loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)

# ===============================
# SAVE MODEL
# ===============================
model.save(MODEL_PATH)

print("Saved model:", MODEL_PATH)
print("Saved label encoder:", LABEL_PATH)
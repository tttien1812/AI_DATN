# import sys
# import json
# import numpy as np
# import librosa
# import joblib
# from tensorflow.keras.models import load_model

# # ==========================
# # CONFIG
# # ==========================
# MODEL_PATH = "model/emotion_model_v3.h5"
# LABEL_PATH = "model/label_encoder_v3.pkl"

# SAMPLE_RATE = 22050
# MFCC_NUM = 40
# MAX_PAD_LEN = 174

# # ==========================
# # LOAD
# # ==========================
# model = load_model(MODEL_PATH)
# label_encoder = joblib.load(LABEL_PATH)

# # ==========================
# # FEATURE
# # ==========================
# def extract_feature(file_path):
#     audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)

#     mfcc = librosa.feature.mfcc(
#         y=audio,
#         sr=sr,
#         n_mfcc=MFCC_NUM
#     )

#     if mfcc.shape[1] < MAX_PAD_LEN:
#         pad = MAX_PAD_LEN - mfcc.shape[1]
#         mfcc = np.pad(mfcc, ((0,0),(0,pad)), mode="constant")
#     else:
#         mfcc = mfcc[:, :MAX_PAD_LEN]

#     return mfcc.T   # (174,40)

# # ==========================
# # PREDICT
# # ==========================
# def predict_emotion(file_path):
#     feature = extract_feature(file_path)

#     X = np.expand_dims(feature, axis=0)   # (1,174,40)

#     pred = model.predict(X, verbose=0)[0]

#     index = np.argmax(pred)
#     emotion = label_encoder.inverse_transform([index])[0]
#     confidence = float(pred[index])

#     return emotion, confidence

# # ==========================
# # MAIN
# # ==========================
# if __name__ == "__main__":

#     if len(sys.argv) < 2:
#         print(json.dumps({
#             "errCode": 1,
#             "message": "Missing audio path"
#         }))
#         sys.exit()

#     audio_file = sys.argv[1]

#     emotion, confidence = predict_emotion(audio_file)

#     print(json.dumps({
#         "errCode": 0,
#         "emotion": emotion,
#         "confidence": round(confidence, 4)
#     }))
##########################################################################

import sys
import json
import numpy as np
import librosa
import joblib
from tensorflow.keras.models import load_model
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==========================
# CONFIG
# ==========================
MODEL_PATH = "model/emotion_model_v3.h5"
LABEL_PATH = "model/label_encoder_v3.pkl"

SAMPLE_RATE = 22050
MFCC_NUM = 40
MAX_PAD_LEN = 174

CONF_THRESHOLD = 0.55
TEMPERATURE = 1.5

# ==========================
# LOAD
# ==========================
model = load_model(MODEL_PATH)
label_encoder = joblib.load(LABEL_PATH)
labels = label_encoder.classes_

def debug_log(label, data):
    try:
        logger.info(f"[DEBUG] {label}: {json.dumps(data, ensure_ascii=False)}")
    except:
        logger.info(f"[DEBUG] {label}: {data}")
# ==========================
# FEATURE (MATCH TRAIN !!!)
# ==========================
def extract_feature(file_path):
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=MFCC_NUM
    )

    if mfcc.shape[1] < MAX_PAD_LEN:
        pad = MAX_PAD_LEN - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, pad)), mode="constant")
    else:
        mfcc = mfcc[:, :MAX_PAD_LEN]

    return mfcc.T  # (174, 40)

# ==========================
# TEMPERATURE SCALING
# ==========================
def temperature_scale(pred, T=1.5):
    pred = np.log(pred + 1e-9) / T
    exp = np.exp(pred)
    return exp / np.sum(exp)

# ==========================
# BALANCED SCORE
# ==========================
def calculate_score(probs):
    weights = {
        "happy": 0.9,
        "surprised": 0.4,
        "neutral": 0.0,
        "sad": -0.5,
        "fearful": -0.4,
        "angry": -0.7,
        "disgust": -0.6
    }

    total = 0
    sum_prob = 0

    for emo, prob in probs.items():
        w = weights.get(emo, 0)
        total += prob * w
        sum_prob += prob

    if sum_prob == 0:
        return 0.5

    raw = total / sum_prob
    score = (raw + 1) / 2

    return float(max(0, min(1, score)))

# ==========================
# PREDICT
# ==========================
def predict_emotion(file_path):
    try:
        feature = extract_feature(file_path)
        X = np.expand_dims(feature, axis=0)

        pred = model.predict(X, verbose=0)[0]
        debug_log("RAW_PRED", pred.tolist())

        # 🔥 giảm overconfident
        pred = temperature_scale(pred, TEMPERATURE)
        debug_log("SCALED_PRED", pred.tolist())
        # ===== FULL PROBABILITY =====
        # probs = {
        #     labels[i]: float(pred[i])
        #     for i in range(len(labels))
        # }
        probs = {
            str(labels[i]): float(pred[i])   # ✅ FIX KEY
            for i in range(len(labels))
        }
        debug_log("PROBS", probs)
        # ===== ARGMAX =====
        idx = np.argmax(pred)
        # emotion = labels[idx]
        emotion = str(labels[idx])
        confidence = float(pred[idx])

        # 🔥 tránh đoán bừa
        if confidence < CONF_THRESHOLD:
            emotion = "neutral"

        # ===== FINAL SCORE =====
        score = calculate_score(probs)

        debug_log("FINAL", {
            "emotion": emotion,
            "confidence": confidence,
            "score": score
        })

        return {
            "errCode": 0,
            "emotion": emotion,
            "confidence": round(confidence, 4),
            "score": round(score, 4),
            "emotions": probs
        }

    except Exception as e:
        return {
            "errCode": 1,
            "message": str(e)
        }

# ==========================
# MAIN
# ==========================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({
            "errCode": 1,
            "message": "Missing audio path"
        }))
        sys.exit()

    audio_file = sys.argv[1]
    result = predict_emotion(audio_file)

    print(json.dumps(result, ensure_ascii=False))
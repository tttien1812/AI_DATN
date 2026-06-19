# import sys
# import json
# import numpy as np
# import librosa
# import joblib
# from tensorflow.keras.models import load_model
# import logging

# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)


# # ==========================
# # CONFIG - MATCH TRAIN V7
# # ==========================

# MODEL_PATH = "model/emotion_model_v7_no_crema_delta.h5"
# LABEL_PATH = "model/label_encoder_v7_no_crema_delta.pkl"

# SAMPLE_RATE = 22050
# MFCC_NUM = 40
# FEATURE_NUM = MFCC_NUM * 3  # MFCC + Delta + Delta-Delta = 120
# MAX_PAD_LEN = 174

# CONF_THRESHOLD = 0.55
# TEMPERATURE = 1.5


# # ==========================
# # LOAD MODEL
# # ==========================

# model = load_model(MODEL_PATH)
# label_encoder = joblib.load(LABEL_PATH)
# labels = label_encoder.classes_


# def debug_log(label, data):
#     try:
#         logger.info(f"[DEBUG] {label}: {json.dumps(data, ensure_ascii=False)}")
#     except Exception:
#         logger.info(f"[DEBUG] {label}: {data}")


# # ==========================
# # FEATURE - MATCH TRAIN V7
# # Output shape: (174, 120)
# # ==========================

# def extract_feature(file_path):
#     audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)

#     mfcc = librosa.feature.mfcc(
#         y=audio,
#         sr=sr,
#         n_mfcc=MFCC_NUM,
#     )

#     delta = librosa.feature.delta(mfcc)
#     delta2 = librosa.feature.delta(mfcc, order=2)

#     feature = np.vstack([mfcc, delta, delta2])  # (120, time)

#     if feature.shape[1] < MAX_PAD_LEN:
#         pad = MAX_PAD_LEN - feature.shape[1]
#         feature = np.pad(
#             feature,
#             pad_width=((0, 0), (0, pad)),
#             mode="constant",
#         )
#     else:
#         feature = feature[:, :MAX_PAD_LEN]

#     return feature.T  # (174, 120)


# # ==========================
# # TEMPERATURE SCALING
# # ==========================

# def temperature_scale(pred, T=1.5):
#     pred = np.asarray(pred, dtype=np.float64)
#     pred = np.log(pred + 1e-9) / T
#     exp = np.exp(pred)
#     return exp / np.sum(exp)


# # ==========================
# # EMOTION NORMALIZATION
# # Dùng để hệ thống/backend có thể nhận nhãn thống nhất
# # ==========================

# def normalize_emotion_label(emotion):
#     mapping = {
#         "fearful": "fear",
#         "surprised": "surprise",
#     }

#     return mapping.get(str(emotion), str(emotion))


# # ==========================
# # BALANCED SCORE
# # Score vẫn tính theo nhãn gốc của model
# # ==========================

# def calculate_score(probs):
#     weights = {
#         "happy": 0.9,
#         "surprised": 0.4,
#         "neutral": 0.0,
#         "sad": -0.5,
#         "fearful": -0.4,
#         "angry": -0.7,
#         "disgust": -0.6,
#     }

#     total = 0.0
#     sum_prob = 0.0

#     for emo, prob in probs.items():
#         w = weights.get(emo, 0.0)
#         total += float(prob) * w
#         sum_prob += float(prob)

#     if sum_prob == 0:
#         return 0.5

#     raw = total / sum_prob
#     score = (raw + 1) / 2

#     return float(max(0, min(1, score)))


# # ==========================
# # PREDICT
# # ==========================

# def predict_emotion(file_path):
#     try:
#         feature = extract_feature(file_path)

#         if feature.shape != (MAX_PAD_LEN, FEATURE_NUM):
#             raise ValueError(
#                 f"Invalid feature shape: {feature.shape}, expected {(MAX_PAD_LEN, FEATURE_NUM)}"
#             )

#         X = np.expand_dims(feature, axis=0)

#         raw_pred = model.predict(X, verbose=0)[0]
#         debug_log("RAW_PRED", raw_pred.tolist())

#         scaled_pred = temperature_scale(raw_pred, TEMPERATURE)
#         debug_log("SCALED_PRED", scaled_pred.tolist())

#         probs = {
#             str(labels[i]): float(scaled_pred[i])
#             for i in range(len(labels))
#         }

#         debug_log("PROBS", probs)

#         idx = int(np.argmax(scaled_pred))

#         raw_emotion = str(labels[idx])
#         raw_confidence = float(scaled_pred[idx])

#         final_emotion = raw_emotion

#         # Tránh đoán quá chắc khi confidence thấp
#         if raw_confidence < CONF_THRESHOLD:
#             final_emotion = "neutral"

#         score = calculate_score(probs)

#         # Tạo thêm emotionsNormalized để backend/report dùng nhãn thống nhất nếu cần
#         emotions_normalized = {
#             normalize_emotion_label(k): v
#             for k, v in probs.items()
#         }

#         debug_log("FINAL", {
#             "rawEmotion": raw_emotion,
#             "emotion": final_emotion,
#             "normalizedEmotion": normalize_emotion_label(final_emotion),
#             "confidence": raw_confidence,
#             "score": score,
#         })

#         return {
#             "errCode": 0,

#             # Nhãn chính: giữ nhãn gốc của model để không làm lệch calculate_score
#             "emotion": final_emotion,

#             # Nhãn chuẩn hóa: fear/surprise nếu backend cần
#             "normalizedEmotion": normalize_emotion_label(final_emotion),

#             # Nhãn argmax trước khi ép neutral
#             "rawEmotion": raw_emotion,
#             "rawNormalizedEmotion": normalize_emotion_label(raw_emotion),

#             "confidence": round(raw_confidence, 4),
#             "score": round(score, 4),

#             # Xác suất theo nhãn gốc model
#             "emotions": probs,

#             # Xác suất theo nhãn đã normalize
#             "emotionsNormalized": emotions_normalized,

#             "featureShape": list(feature.shape),
#             "modelVersion": "v7_no_crema_delta",
#         }

#     except Exception as e:
#         return {
#             "errCode": 1,
#             "message": str(e),
#         }


# # ==========================
# # MAIN
# # ==========================

# if __name__ == "__main__":
#     if len(sys.argv) < 2:
#         print(json.dumps({
#             "errCode": 1,
#             "message": "Missing audio path",
#         }, ensure_ascii=False))
#         sys.exit(1)

#     audio_file = sys.argv[1]
#     result = predict_emotion(audio_file)

#     print(json.dumps(result, ensure_ascii=False))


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
# CONFIG - MATCH TRAIN V7
# ==========================

MODEL_PATH = "model/emotion_model_v7_no_crema_delta.h5"
LABEL_PATH = "model/label_encoder_v7_no_crema_delta.pkl"

SAMPLE_RATE = 22050
MFCC_NUM = 40
FEATURE_NUM = MFCC_NUM * 3  # MFCC + Delta + Delta-Delta = 120
MAX_PAD_LEN = 174

CONF_THRESHOLD = 0.55
TEMPERATURE = 1.5


# ==========================
# LOAD MODEL
# ==========================

model = load_model(MODEL_PATH)
label_encoder = joblib.load(LABEL_PATH)
labels = label_encoder.classes_


def debug_log(label, data):
    try:
        logger.info(f"[DEBUG] {label}: {json.dumps(data, ensure_ascii=False)}")
    except Exception:
        logger.info(f"[DEBUG] {label}: {data}")


# ==========================
# FEATURE - MATCH TRAIN V7
# Output shape: (174, 120)
# ==========================

def extract_feature(file_path):
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=MFCC_NUM,
    )

    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    feature = np.vstack([mfcc, delta, delta2])  # (120, time)

    if feature.shape[1] < MAX_PAD_LEN:
        pad = MAX_PAD_LEN - feature.shape[1]
        feature = np.pad(
            feature,
            pad_width=((0, 0), (0, pad)),
            mode="constant",
        )
    else:
        feature = feature[:, :MAX_PAD_LEN]

    return feature.T  # (174, 120)


# ==========================
# TEMPERATURE SCALING
# ==========================

def temperature_scale(pred, T=1.5):
    pred = np.asarray(pred, dtype=np.float64)
    pred = np.log(pred + 1e-9) / T
    exp = np.exp(pred)
    return exp / np.sum(exp)


# ==========================
# EMOTION NORMALIZATION
# Dùng để hệ thống/backend có thể nhận nhãn thống nhất
# ==========================

def normalize_emotion_label(emotion):
    mapping = {
        "fearful": "fear",
        "surprised": "surprise",
    }

    return mapping.get(str(emotion), str(emotion))


# ==========================
# BALANCED SCORE
# Score vẫn tính theo nhãn gốc của model
# ==========================

def calculate_score(probs):
    weights = {
        "happy": 0.9,
        "surprised": 0.4,
        "neutral": 0.0,
        "sad": -0.5,
        "fearful": -0.4,
        "angry": -0.7,
        "disgust": -0.6,
    }

    total = 0.0
    sum_prob = 0.0

    for emo, prob in probs.items():
        w = weights.get(emo, 0.0)
        total += float(prob) * w
        sum_prob += float(prob)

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

        if feature.shape != (MAX_PAD_LEN, FEATURE_NUM):
            raise ValueError(
                f"Invalid feature shape: {feature.shape}, expected {(MAX_PAD_LEN, FEATURE_NUM)}"
            )

        X = np.expand_dims(feature, axis=0)

        raw_pred = model.predict(X, verbose=0)[0]
        debug_log("RAW_PRED", raw_pred.tolist())

        scaled_pred = temperature_scale(raw_pred, TEMPERATURE)
        debug_log("SCALED_PRED", scaled_pred.tolist())

        probs = {
            str(labels[i]): float(scaled_pred[i])
            for i in range(len(labels))
        }

        debug_log("PROBS", probs)

        idx = int(np.argmax(scaled_pred))

        raw_emotion = str(labels[idx])
        raw_confidence = float(scaled_pred[idx])

        final_emotion = raw_emotion

        # Tránh đoán quá chắc khi confidence thấp
        if raw_confidence < CONF_THRESHOLD:
            final_emotion = "neutral"

        # score = calculate_score(probs)

        # Tạo thêm emotionsNormalized để backend/report dùng nhãn thống nhất nếu cần
        emotions_normalized = {
            normalize_emotion_label(k): v
            for k, v in probs.items()
        }

        # debug_log("FINAL", {
        #     "rawEmotion": raw_emotion,
        #     "emotion": final_emotion,
        #     "normalizedEmotion": normalize_emotion_label(final_emotion),
        #     "confidence": raw_confidence,
        #     "score": score,
        # })

        return {
            "errCode": 0,

            "emotion": final_emotion,
            "normalizedEmotion": normalize_emotion_label(final_emotion),

            "rawEmotion": raw_emotion,
            "rawNormalizedEmotion": normalize_emotion_label(raw_emotion),

            "confidence": round(raw_confidence, 4),

            # probability gốc của model
            "emotions": probs,

            # normalize cho BE
            "emotionsNormalized": emotions_normalized,

            "featureShape": list(feature.shape),
            "modelVersion": "v7_no_crema_delta",
        }

    except Exception as e:
        return {
            "errCode": 1,
            "message": str(e),
        }


# ==========================
# MAIN
# ==========================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({
            "errCode": 1,
            "message": "Missing audio path",
        }, ensure_ascii=False))
        sys.exit(1)

    audio_file = sys.argv[1]
    result = predict_emotion(audio_file)

    print(json.dumps(result, ensure_ascii=False))

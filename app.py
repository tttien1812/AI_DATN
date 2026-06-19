# from fastapi import FastAPI
# from pydantic import BaseModel
# from pyannote.audio import Pipeline
# from dotenv import load_dotenv
# import os
# import numpy as np
# import librosa
# import joblib
# import torch
# from tensorflow.keras.models import load_model
# from predict_v7_no_crema_delta import predict_emotion

# print("===================================")
# print("CUDA AVAILABLE:", torch.cuda.is_available())

# if torch.cuda.is_available():
#     print("GPU NAME:", torch.cuda.get_device_name(0))
#     print("CUDA VERSION:", torch.version.cuda)
# else:
#     print("❌ Running on CPU")
# print("===================================")

# load_dotenv()

# app = FastAPI()

# # ==================================================
# # CONFIG
# # ==================================================
# HF_TOKEN = os.getenv("HF_TOKEN")

# MODEL_PATH = "model/emotion_model.h5"
# LABEL_PATH = "model/label_encoder.pkl"

# SAMPLE_RATE = 22050
# MFCC_NUM = 40
# MAX_PAD_LEN = 174

# # ==================================================
# # LOAD MODELS
# # ==================================================
# print("🔥 Loading diarization model...")

# pipeline = Pipeline.from_pretrained(
#     "pyannote/speaker-diarization-3.1",
#     token=HF_TOKEN
# )

# print("✅ Diarization loaded")

# print("🔥 Loading emotion model...")

# emotion_model = load_model(MODEL_PATH)
# label_encoder = joblib.load(LABEL_PATH)

# print("✅ Emotion model loaded")

# # ==================================================
# # REQUEST MODELS
# # ==================================================
# class AudioInput(BaseModel):
#     file_path: str


# # ==================================================
# # FEATURE EXTRACTION
# # ==================================================
# def extract_feature(file_path):
#     audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)

#     mfcc = librosa.feature.mfcc(
#         y=audio,
#         sr=sr,
#         n_mfcc=MFCC_NUM
#     )

#     if mfcc.shape[1] < MAX_PAD_LEN:
#         pad_width = MAX_PAD_LEN - mfcc.shape[1]
#         mfcc = np.pad(
#             mfcc,
#             ((0, 0), (0, pad_width)),
#             mode="constant"
#         )
#     else:
#         mfcc = mfcc[:, :MAX_PAD_LEN]

#     return mfcc


# # ==================================================
# # DIARIZATION API
# # ==================================================
# @app.post("/diarize")
# def diarize(data: AudioInput):
#     try:
#         project_root = os.path.dirname(os.path.dirname(__file__))
#         be_root = os.path.join(project_root, "BE")
#         audio_path = os.path.join(be_root, data.file_path)

#         diarization = pipeline(audio_path)

#         results = []

#         for segment, speaker in diarization.speaker_diarization:
#             results.append({
#                 "start": round(segment.start, 2),
#                 "end": round(segment.end, 2),
#                 "speaker": speaker
#             })

#         return {
#             "errCode": 0,
#             "segments": results
#         }

#     except Exception as e:
#         return {
#             "errCode": 1,
#             "message": str(e)
#         }


# # ==================================================
# # EMOTION TONE API
# # ==================================================
# @app.post("/predict-tone")
# def predict_tone(data: AudioInput):
#     try:
#         project_root = os.path.dirname(os.path.dirname(__file__))
#         be_root = os.path.join(project_root, "BE")
#         audio_path = os.path.join(be_root, data.file_path)

#         # feature = extract_feature(audio_path)

#         # X = np.array([feature])
#         # X = X.reshape(1, MFCC_NUM, MAX_PAD_LEN)

#         # pred = emotion_model.predict(X, verbose=0)[0]

#         # index = np.argmax(pred)
#         # emotion = label_encoder.inverse_transform([index])[0]
#         # confidence = float(pred[index])

#         result = predict_emotion(audio_path)

#         print("🔥 FULL AI RESULT:", result)

#         return result

#         # return {
#         #     "errCode": 0,
#         #     "emotion": emotion,
#         #     "confidence": round(confidence, 4)
#         # }

#     except Exception as e:
#         return {
#             "errCode": 1,
#             "message": str(e)
#         }

from fastapi import FastAPI
from pydantic import BaseModel
from pyannote.audio import Pipeline
from dotenv import load_dotenv
from predict_v7_no_crema_delta import predict_emotion

import os
import torch

# ==================================================
# CHECK GPU
# ==================================================
print("===================================")
print("CUDA AVAILABLE:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU NAME:", torch.cuda.get_device_name(0))
    print("CUDA VERSION:", torch.version.cuda)
else:
    print("❌ Running on CPU")

print("===================================")

# ==================================================
# APP CONFIG
# ==================================================
load_dotenv()

app = FastAPI()

HF_TOKEN = os.getenv("HF_TOKEN")

# ==================================================
# LOAD DIARIZATION MODEL
# ==================================================
print("🔥 Loading diarization model...")

pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    token=HF_TOKEN
)

print("✅ Diarization loaded")


# ==================================================
# REQUEST MODEL
# ==================================================
class AudioInput(BaseModel):
    file_path: str


# ==================================================
# PATH HELPER
# ==================================================
def resolve_audio_path(file_path: str):
    """
    BE có thể gửi:
    - relative path: uploads/xxx.wav
    - absolute path: C:/.../temp.wav

    Nếu là absolute path thì dùng luôn.
    Nếu là relative path thì nối với thư mục BE.
    """

    if os.path.isabs(file_path):
        return file_path

    project_root = os.path.dirname(os.path.dirname(__file__))
    be_root = os.path.join(project_root, "BE")

    return os.path.join(be_root, file_path)


# ==================================================
# HEALTH CHECK
# ==================================================
@app.get("/")
def health_check():
    return {
        "errCode": 0,
        "message": "AI service is running",
        "model": "v7_no_crema_delta"
    }


# ==================================================
# DIARIZATION API
# ==================================================
@app.post("/diarize")
def diarize(data: AudioInput):
    try:
        audio_path = resolve_audio_path(data.file_path)

        print("🎧 DIARIZE AUDIO PATH:", audio_path)
        print("🎧 FILE EXISTS:", os.path.exists(audio_path))

        if not os.path.exists(audio_path):
            return {
                "errCode": 1,
                "message": f"Audio file not found: {audio_path}",
                "segments": []
            }

        output = pipeline(audio_path)

        # pyannote speaker-diarization-3.1 trả về DiarizeOutput
        # speaker_diarization mới là Annotation thật
        diarization = output.speaker_diarization

        results = []

        for turn, _, speaker in diarization.itertracks(yield_label=True):
            results.append({
                "start": round(float(turn.start), 2),
                "end": round(float(turn.end), 2),
                "speaker": str(speaker)
            })

        print("🔥 DIARIZATION RESULT LENGTH:", len(results))
        print("🔥 DIARIZATION RESULT SAMPLE:", results[:10])

        return {
            "errCode": 0,
            "segments": results
        }

    except Exception as e:
        print("❌ DIARIZATION ERROR:", str(e))

        return {
            "errCode": 1,
            "message": str(e),
            "segments": []
        }

# ==================================================
# EMOTION TONE API
# ==================================================
@app.post("/predict-tone")
def predict_tone(data: AudioInput):
    try:
        audio_path = resolve_audio_path(data.file_path)

        print("🎤 PREDICT TONE AUDIO PATH:", audio_path)
        print("🎤 FILE EXISTS:", os.path.exists(audio_path))

        if not os.path.exists(audio_path):
            return {
                "errCode": 1,
                "message": f"Audio file not found: {audio_path}"
            }

        result = predict_emotion(audio_path)

        print("🔥 FULL AI RESULT:", result)

        return result

    except Exception as e:
        print("❌ PREDICT TONE ERROR:", str(e))

        return {
            "errCode": 1,
            "message": str(e)
        }
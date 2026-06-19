from tensorflow.keras.models import load_model

MODEL_PATH = "model/emotion_model_v7_no_crema_delta.h5"

model = load_model(MODEL_PATH)
model.summary()
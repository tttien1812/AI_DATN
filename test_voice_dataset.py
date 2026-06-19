import os
import csv
import random
from predict import predict_emotion

DATASET_ROOT = "dataset"
OUTPUT_CSV = "voice_tone_test_result.csv"

SAMPLE_PER_EMOTION = 5
TARGET_EMOTIONS = ["happy", "angry", "sad", "neutral", "fear", "disgust"]

random.seed(42)

CREMA_MAP = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}

RAVDESS_MAP = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprised",
}

def normalize_label(label):
    mapping = {
        "fearful": "fear",
        "surprise": "surprised",
        "pleasant_surprise": "surprised",
    }
    return mapping.get(label.lower(), label.lower())

def collect_crema(files_by_label):
    crema_dir = os.path.join(DATASET_ROOT, "CREMA_D")
    if not os.path.exists(crema_dir):
        return

    for filename in os.listdir(crema_dir):
        if not filename.lower().endswith(".wav"):
            continue

        parts = filename.split("_")
        if len(parts) < 3:
            continue

        code = parts[2]
        label = CREMA_MAP.get(code)

        if label:
            files_by_label.setdefault(label, []).append(
                os.path.join(crema_dir, filename)
            )

def collect_tess(files_by_label):
    tess_dir = os.path.join(DATASET_ROOT, "TESS")
    if not os.path.exists(tess_dir):
        return

    for folder in os.listdir(tess_dir):
        folder_path = os.path.join(tess_dir, folder)

        if not os.path.isdir(folder_path):
            continue

        folder_lower = folder.lower()

        label = None
        if "angry" in folder_lower:
            label = "angry"
        elif "disgust" in folder_lower:
            label = "disgust"
        elif "fear" in folder_lower:
            label = "fear"
        elif "happy" in folder_lower:
            label = "happy"
        elif "neutral" in folder_lower:
            label = "neutral"
        elif "sad" in folder_lower:
            label = "sad"
        elif "surprise" in folder_lower:
            label = "surprised"

        if not label:
            continue

        for filename in os.listdir(folder_path):
            if filename.lower().endswith(".wav"):
                files_by_label.setdefault(label, []).append(
                    os.path.join(folder_path, filename)
                )

def collect_ravdess(files_by_label):
    ravdess_dir = os.path.join(DATASET_ROOT, "RAVDESS")
    if not os.path.exists(ravdess_dir):
        return

    for actor in os.listdir(ravdess_dir):
        actor_path = os.path.join(ravdess_dir, actor)

        if not os.path.isdir(actor_path):
            continue

        for filename in os.listdir(actor_path):
            if not filename.lower().endswith(".wav"):
                continue

            parts = filename.replace(".wav", "").split("-")
            if len(parts) < 3:
                continue

            emotion_code = parts[2]
            label = RAVDESS_MAP.get(emotion_code)

            if label:
                files_by_label.setdefault(label, []).append(
                    os.path.join(actor_path, filename)
                )

def run_test():
    files_by_label = {}

    collect_crema(files_by_label)
    collect_tess(files_by_label)
    collect_ravdess(files_by_label)

    test_files = []

    for label in TARGET_EMOTIONS:
        files = files_by_label.get(label, [])

        if not files:
            print(f"Không tìm thấy file cho label: {label}")
            continue

        selected = random.sample(files, min(SAMPLE_PER_EMOTION, len(files)))

        for file_path in selected:
            test_files.append((label, file_path))

    results = []
    total = 0
    correct = 0

    summary = {}

    for expected_label, file_path in test_files:
        result = predict_emotion(file_path)

        if result.get("errCode") != 0:
            predicted = "error"
            confidence = 0
            score = 0
            is_correct = False
        else:
            predicted = normalize_label(result["emotion"])
            confidence = result["confidence"]
            score = result["score"]
            is_correct = predicted == normalize_label(expected_label)

        total += 1
        correct += 1 if is_correct else 0

        summary.setdefault(expected_label, {"total": 0, "correct": 0})
        summary[expected_label]["total"] += 1
        summary[expected_label]["correct"] += 1 if is_correct else 0

        results.append({
            "file": file_path,
            "expected": expected_label,
            "predicted": predicted,
            "confidence": confidence,
            "score": score,
            "correct": "yes" if is_correct else "no",
        })

        print(
            f"{os.path.basename(file_path)} | expected={expected_label} | "
            f"predicted={predicted} | confidence={confidence} | "
            f"score={score} | correct={is_correct}"
        )

    accuracy = correct / total if total > 0 else 0

    print("\n===== SUMMARY =====")
    print(f"TOTAL: {total}")
    print(f"CORRECT: {correct}")
    print(f"ACCURACY: {accuracy:.2%}")

    print("\n===== BY EMOTION =====")
    for label, stat in summary.items():
        acc = stat["correct"] / stat["total"] if stat["total"] > 0 else 0
        print(
            f"{label}: {stat['correct']}/{stat['total']} "
            f"({acc:.2%})"
        )

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file",
                "expected",
                "predicted",
                "confidence",
                "score",
                "correct",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved result to {OUTPUT_CSV}")

if __name__ == "__main__":
    run_test()
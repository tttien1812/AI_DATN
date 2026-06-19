from jiwer import wer
import re

TEST_CASES = [
    {
        "name": "Audio 01",
        "ref": "evaluation/wer/audio_01_ref.txt",
        "hyp": "evaluation/wer/audio_01_whisper.txt",
    },
    {
        "name": "Audio 02",
        "ref": "evaluation/wer/audio_02_ref.txt",
        "hyp": "evaluation/wer/audio_02_whisper.txt",
    },
]

def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\sàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

total_wer = 0

for case in TEST_CASES:
    with open(case["ref"], "r", encoding="utf-8") as f:
        ref = normalize_text(f.read())

    with open(case["hyp"], "r", encoding="utf-8") as f:
        hyp = normalize_text(f.read())

    score = wer(ref, hyp)
    total_wer += score

    print(f"{case['name']}")
    print(f"WER: {score * 100:.2f}%")
    print("-" * 30)

avg_wer = total_wer / len(TEST_CASES)
print(f"Average WER: {avg_wer * 100:.2f}%")
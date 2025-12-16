import json
from pathlib import Path
from jiwer import wer, cer
from app.core.asr import transcribe

AUDIO_DIR = Path("data/audio")
REF_PATH = Path("data_eval/refs.json")
OUT_PATH = Path("data_eval/asr_results.json")

refs = json.loads(REF_PATH.read_text(encoding="utf-8"))
results = {}

for audio_file in AUDIO_DIR.glob("*.mp3"):
    name = audio_file.name
    if name not in refs:
        continue

    audio_bytes = audio_file.read_bytes()
    pred = transcribe(audio_bytes)["text"]
    ref = refs[name]

    results[name] = {
        "wer": wer(ref, pred),
        "cer": cer(ref, pred)
    }

OUT_PATH.write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

print("Évaluation terminée.")

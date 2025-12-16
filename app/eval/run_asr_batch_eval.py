import json
import time
from pathlib import Path

import requests
from jiwer import wer, cer

API_URL = "http://127.0.0.1:8000/transcribe"

AUDIO_DIR = Path("data") / "audio"          # adapte si ton dossier audio est ailleurs
REFS_PATH = Path("data_eval") / "refs.json"
OUT_PATH = Path("data_eval") / "asr_benchmark.json"

def call_api(audio_path: Path):
    with audio_path.open("rb") as f:
        files = {"file": (audio_path.name, f.read(), "audio/mpeg")}
    t0 = time.perf_counter()
    res = requests.post(API_URL, files=files, timeout=600)
    latency_ms = (time.perf_counter() - t0) * 1000
    res.raise_for_status()
    return res.json(), latency_ms

def main():
    if not REFS_PATH.exists():
        print("refs.json introuvable:", REFS_PATH)
        return

    refs = json.loads(REFS_PATH.read_text(encoding="utf-8"))
    results = []
    latencies = []

    audio_files = list(AUDIO_DIR.glob("*.mp3")) + list(AUDIO_DIR.glob("*.wav")) + list(AUDIO_DIR.glob("*.m4a"))

    for audio in audio_files:
        name = audio.name
        if name not in refs:
            continue

        data, latency_ms = call_api(audio)
        hyp = data.get("text", "")
        ref = refs[name]

        w = wer(ref, hyp)
        c = cer(ref, hyp)

        results.append({
            "file": name,
            "wer": w,
            "cer": c,
            "latency_ms": latency_ms,
            "language": data.get("language", "unknown"),
        })
        latencies.append(latency_ms)
        print(f"{name} -> WER={w:.3f} CER={c:.3f} latency={latency_ms:.0f}ms")

    summary = {
        "n_files": len(results),
        "avg_latency_ms": (sum(latencies) / len(latencies)) if latencies else None,
        "avg_wer": (sum(r["wer"] for r in results) / len(results)) if results else None,
        "avg_cer": (sum(r["cer"] for r in results) / len(results)) if results else None,
        "by_file": results,
    }

    OUT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("✅ Rapport écrit dans:", OUT_PATH)

if __name__ == "__main__":
    main()

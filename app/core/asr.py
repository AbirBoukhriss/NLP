# app/core/asr.py

import whisper
from typing import Optional, Dict

# 🔹 Charger le modèle UNE SEULE FOIS
_model = whisper.load_model("base")


def transcribe(path: str, language: Optional[str] = None) -> Dict:
    """
    Transcription Whisper avec détection automatique de langue.
    - Si language est None ou 'auto' → auto-détection Whisper
    - Sinon → langue forcée ('fr', 'en', 'ar', ...)
    """

    if language in (None, "auto"):
        result = _model.transcribe(path)
    else:
        result = _model.transcribe(path, language=language)

    return {
        "text": result.get("text", ""),
        "segments": result.get("segments", []),
        "language": result.get("language", "unknown"),
    }

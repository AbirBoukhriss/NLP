# app/core/pipeline.py
from __future__ import annotations

from typing import Dict, List
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from .asr import transcribe
from .semantic import analyze_semantics

from app.core.lang_utils import detect_language, is_french


# ----------------- Stopwords (FR) -----------------

FRENCH_STOP_WORDS = [
    "le", "la", "les", "un", "une", "des", "du", "de",
    "et", "ou", "au", "aux", "en", "pour", "par", "sur",
    "dans", "ce", "cet", "cette", "ces",
    "qui", "que", "quoi", "dont", "où",
    "ne", "pas", "plus", "moins",
    "avec", "sans",
    "je", "tu", "il", "elle", "on", "nous", "vous", "ils", "elles",
    "votre", "vos", "notre", "nos", "leur", "leurs"
]


# ----------------- Utilitaires texte -----------------

def split_sentences(text: str) -> List[str]:
    if not text or not text.strip():
        return []
    sents = re.split(r"(?<=[\.!?])\s+", text.strip())
    return [s.strip() for s in sents if s.strip()]


def simple_summary(text: str, max_sentences: int = 2) -> str:
    """Résumé extractif très simple: 1–2 premières phrases."""
    sentences = split_sentences(text)
    return " ".join(sentences[:max_sentences])


def extract_action_items(text: str) -> List[Dict]:
    """
    Baseline règles simples :
      - task si phrase contient: 'doit', 'devez', 'il faut', 'veuillez', 'merci de'
      - decision si phrase contient: 'sera', 'sera validé', 'sera traité', 'sera appliqué'
    """
    sentences = split_sentences(text)
    items: List[Dict] = []

    TASK_PATTERNS = ["doit", "devez", "il faut", "veuillez", "merci de"]
    DECISION_PATTERNS = ["sera", "sera validé", "sera traité", "sera appliqué"]

    for sent in sentences:
        sent_lower = sent.lower()
        is_task = any(p in sent_lower for p in TASK_PATTERNS)
        is_decision = any(p in sent_lower for p in DECISION_PATTERNS)

        if is_task:
            items.append({"type": "task", "sentence": sent})
        elif is_decision:
            items.append({"type": "decision", "sentence": sent})

    return items


def extract_keywords_and_themes(text: str, lang: str) -> tuple[list[str], list[str]]:
    """
    Keywords/Thèmes TF-IDF.
    - FR: applique stopwords FR
    - Non-FR: pas de stopwords (mode safe)
    """
    if not text or not text.strip():
        return [], []

    stop_words = FRENCH_STOP_WORDS if is_french(lang) else None

    vectorizer = TfidfVectorizer(
        max_features=20,
        ngram_range=(1, 2),
        stop_words=stop_words
    )

    tfidf = vectorizer.fit_transform([text])
    feature_names = vectorizer.get_feature_names_out()

    keywords = list(feature_names)
    themes = keywords[:3]  # top 3 thèmes
    return keywords, themes


# ----------------- Pipeline principal -----------------

def run_minimal_pipeline(audio_path: str, language: str = "auto") -> Dict:
    """
    Pipeline Baseline + Multilingue (Bloc 3):
      1) ASR Whisper (multilingue)
      2) Détection langue (sur texte)
      3) Résumé / actions / keywords / thèmes
      4) Sémantique:
         - FR: NER + relations + SVO + sentiment via spaCy
         - Non-FR: mode safe (NER/relations/SVO vides) pour ne pas casser le projet
    """

    # 1) Transcription Whisper
    asr_result = transcribe(audio_path, language=language)
    text: str = asr_result.get("text", "") or ""
    segments: List[Dict] = asr_result.get("segments", []) or []

    # 2) Détection langue
    detected_lang = detect_language(text)

    # 3) Résumé + Actions + Keywords/Thèmes
    summary = simple_summary(text, max_sentences=2)
    action_items = extract_action_items(text)
    keywords, themes = extract_keywords_and_themes(text, detected_lang)

    # 4) Analyse sémantique (gating)
    if is_french(detected_lang):
        semantic = analyze_semantics(text)  # ton module spaCy FR
        ner = semantic.get("ner", [])
        relations = semantic.get("relations", [])
        sentiment = semantic.get("sentiment", "neutre")
        svo = semantic.get("svo", [])
    else:
        # Mode SAFE: pas de spaCy FR sur AR/Darija
        ner = []
        relations = []
        svo = []
        # sentiment: tu peux garder neutre ou faire un mini-règles plus tard
        sentiment = "neutre"

    # Résultat final
    result: Dict = {
        "text": text,
        "segments": segments,

        "language": detected_lang,         # ✅ important pour Bloc 3
        "requested_language": language,    # utile debug

        "summary": summary,
        "action_items": action_items,

        "keywords": keywords,
        "themes": themes,

        "ner": ner,
        "relations": relations,
        "sentiment": sentiment,
        "svo": svo,
    }

    return result

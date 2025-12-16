from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0  # pour rendre la détection stable

def detect_language(text: str) -> str:
    """
    Retourne: 'fr', 'ar', 'en', etc.
    Si texte vide / erreur => 'unknown'
    """
    if not text or len(text.strip()) < 5:
        return "unknown"
    try:
        return detect(text)
    except Exception:
        return "unknown"

def is_french(lang: str) -> bool:
    return lang == "fr"

def is_arabic_like(lang: str) -> bool:
    # langdetect retourne souvent 'ar' pour arabe
    # darija peut être détectée 'ar' ou parfois 'fr' (mélange)
    return lang == "ar"

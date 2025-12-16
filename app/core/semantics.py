import re
from typing import List, Dict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


# --------- Utilitaires de base ---------

def _split_sentences(text: str) -> List[str]:
    """
    Découpe le texte en phrases simples (FR principalement).
    """
    if not text:
        return []
    text = text.replace("\n", " ")
    parts = re.split(r"([\.!\?])", text)
    sentences = []
    current = ""
    for chunk in parts:
        if chunk in [".", "!", "?"]:
            current += chunk
            sent = current.strip()
            if sent:
                sentences.append(sent)
            current = ""
        else:
            current += chunk
    last = current.strip()
    if last:
        sentences.append(last)
    return [s.strip() for s in sentences if s.strip()]


# Petit stoplist FR pour éviter les mots vides
FRENCH_STOPWORDS = set(
    """
    je tu il elle nous vous ils elles on me te se le la les un une des du de
    et ou mais donc que qui quoi dont où ne pas plus très trop peu
    ce cet cette ces mon ton son ma ta sa mes tes ses nos vos leurs leur
    pour par avec sans sur sous entre dans au aux en
    est sont était étaient être avoir faire peux peut peut-être comme
    si alors quand quel quelle quels quelles
    """.split()
)


# --------- Résumé extractif (Bronze) ---------

def summarize_text(text: str, max_sentences: int = 3) -> str:
    sentences = _split_sentences(text)
    if not sentences:
        return ""

    scored = []
    for s in sentences:
        nb_words = len(s.split())
        scored.append((nb_words, s))

    scored.sort(reverse=True, key=lambda x: x[0])
    selected = [s for _, s in scored[:max_sentences]]

    summary = []
    for sent in sentences:
        if sent in selected:
            summary.append(sent)

    return " ".join(summary)


# --------- Tâches / décisions (règles simples) ---------

TASK_PATTERNS = [
    r"\bvous devez\b",
    r"\bnous devons\b",
    r"\bil faut\b",
    r"\bmerci de\b",
    r"\bveuillez\b",
    r"\bdoit être\b",
    r"\bà faire\b",
]

DECISION_PATTERNS = [
    r"\bnous avons décidé\b",
    r"\bla décision est\b",
    r"\bil a été décidé\b",
    r"\best validé\b",
]


def _match_any(patterns: List[str], sentence: str) -> bool:
    for p in patterns:
        if re.search(p, sentence, flags=re.IGNORECASE):
            return True
    return False


def extract_action_items(text: str) -> List[Dict[str, str]]:
    sentences = _split_sentences(text)
    items: List[Dict[str, str]] = []

    for s in sentences:
        if _match_any(TASK_PATTERNS, s):
            items.append({"type": "task", "sentence": s.strip()})
        elif _match_any(DECISION_PATTERNS, s):
            items.append({"type": "decision", "sentence": s.strip()})

    return items


# --------- Mots-clés & thèmes (TF-IDF simple) ---------

def extract_keywords(text: str, top_k: int = 8) -> List[str]:
    """
    Extraction simple de mots-clés avec TF-IDF (1 et 2-grammes).
    Niveau Bronze+ (sans Transformers).
    """
    sentences = _split_sentences(text)
    if not sentences:
        return []

    vectorizer = TfidfVectorizer(
        stop_words=list(FRENCH_STOPWORDS),
        ngram_range=(1, 2),
        max_features=5000
    )
    tfidf = vectorizer.fit_transform(sentences)

    scores = np.asarray(tfidf.sum(axis=0)).ravel()
    terms = np.array(vectorizer.get_feature_names_out())

    if len(terms) == 0:
        return []

    idx = scores.argsort()[::-1][:top_k]
    return [terms[i] for i in idx]


def infer_themes_from_keywords(keywords: List[str], max_themes: int = 3) -> List[str]:
    """
    Déduit quelques thèmes à partir des mots-clés :
    - on privilégie les expressions de 2 mots
    - sinon on prend les mots-clés les plus forts.
    """
    if not keywords:
        return []

    bigrams = [kw for kw in keywords if " " in kw]
    themes = bigrams if bigrams else keywords
    return themes[:max_themes]

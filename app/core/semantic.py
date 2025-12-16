# app/core/semantic.py

from __future__ import annotations

from typing import List, Dict
import spacy

# On charge le modèle français une seule fois
# (il sera réutilisé à chaque appel sans être rechargé)
try:
    nlp = spacy.load("fr_core_news_md")
except OSError:
    # Si le modèle n'est pas trouvé, message clair (évite un crash bizarre)
    raise RuntimeError(
        "Le modèle spaCy 'fr_core_news_md' n'est pas installé. "
        "Lance : python -m spacy download fr_core_news_md"
    )


def _extract_ner(doc) -> List[Dict]:
    """Extraction des entités nommées (NER)."""
    ents = []
    for ent in doc.ents:
        ents.append(
            {
                "text": ent.text,
                "label": ent.label_,        # PERSON, LOC, ORG, etc.
                "start_char": ent.start_char,
                "end_char": ent.end_char,
            }
        )
    return ents


def _extract_svo_and_relations(doc) -> (List[Dict], List[Dict]):
    """
    Extraction simple :
    - SVO : sujet – verbe – objet
    - relations : head -> relation -> tail
    Basé sur la dépendance grammaticale de spaCy.
    """
    svo_list: List[Dict] = []
    relations: List[Dict] = []

    for token in doc:
        # On ne s'intéresse qu'aux verbes
        if token.pos_ != "VERB":
            continue

        subject = None
        obj = None

        for child in token.children:
            # Sujet (nsubj / nsubj:pass)
            if child.dep_.startswith("nsubj") and subject is None:
                subject = child.text

            # Objet direct / indirect / complément
            if child.dep_ in {"obj", "iobj", "obl"} and obj is None:
                obj = child.text

        if subject and obj:
            verb_lemma = token.lemma_
            svo_list.append(
                {
                    "subject": subject,
                    "verb": verb_lemma,
                    "object": obj,
                }
            )
            relations.append(
                {
                    "head": subject,
                    "relation": verb_lemma,
                    "tail": obj,
                }
            )

    return svo_list, relations


# Petit lexique ultra simple pour le sentiment
POSITIVE_WORDS = {
    "bien",
    "excellent",
    "parfait",
    "correct",
    "satisfait",
    "satisfaisant",
    "ok",
    "conforme",
    "réussi",
    "validé",
}

NEGATIVE_WORDS = {
    "problème",
    "erreur",
    "bug",
    "bloqué",
    "bloquante",
    "annulé",
    "retard",
    "insatisfait",
    "mauvais",
    "incorrect",
    "échec",
    "urgent",
}


def _simple_sentiment(text: str) -> str:
    """
    Mini analyse de sentiment basée sur un lexique de mots positifs/négatifs.
    Ce n’est pas du deep learning, mais suffisant pour un baseline explicable.
    """
    text_lower = text.lower()
    score = 0

    for w in POSITIVE_WORDS:
        if w in text_lower:
            score += 1

    for w in NEGATIVE_WORDS:
        if w in text_lower:
            score -= 1

    if score > 0:
        return "positif"
    if score < 0:
        return "négatif"
    return "neutre"


def analyze_semantics(text: str) -> Dict:
    """
    Fonction principale appelée par le pipeline.
    Retourne :
      - ner : liste d'entités
      - relations : liste de relations head–relation–tail
      - sentiment : label global
      - svo : liste des triplets Sujet–Verbe–Objet
    """
    if not text or not text.strip():
        return {
            "ner": [],
            "relations": [],
            "sentiment": "neutre",
            "svo": [],
        }

    doc = nlp(text)

    ner = _extract_ner(doc)
    svo_list, relations = _extract_svo_and_relations(doc)
    sentiment = _simple_sentiment(text)

    return {
        "ner": ner,
        "relations": relations,
        "sentiment": sentiment,
        "svo": svo_list,
    }

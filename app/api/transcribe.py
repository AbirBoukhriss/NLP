from fastapi import APIRouter, UploadFile, File
from app.core.asr import transcribe
from app.core.summarizer import generate_summary
from app.core.keywords import extract_keywords
from app.core.action_items import detect_action_items
from app.core.themes import extract_themes

import spacy
from transformers import pipeline

router = APIRouter()

# ---------- SpaCy NER + SVO ----------
nlp = spacy.load("fr_core_news_md")  # modèle français moyen

# ---------- Sentiment HUGGINGFACE ----------
sentiment_model = pipeline("sentiment-analysis", model="nlptown/bert-base-multilingual-uncased-sentiment")


def extract_ner(text):
    doc = nlp(text)
    return [{"text": ent.text, "label": ent.label_} for ent in doc.ents]


def extract_svo(text):
    doc = nlp(text)
    svos = []

    for token in doc:
        if token.dep_ == "ROOT" and token.pos_ == "VERB":
            subj = [word.text for word in token.lefts if word.dep_ in ("nsubj", "nsubj:pass")]
            obj = [word.text for word in token.rights if word.dep_ in ("obj", "dobj", "iobj")]

            if subj and obj:
                svos.append({
                    "subject": " ".join(subj),
                    "verb": token.text,
                    "object": " ".join(obj)
                })

    return svos


def extract_relations(text):
    doc = nlp(text)
    relations = []

    for token in doc:
        if token.dep_ == "ROOT" and token.pos_ == "VERB":
            subj = [w.text for w in token.lefts if w.dep_ == "nsubj"]
            obj = [w.text for w in token.rights if w.dep_ == "obj"]

            if subj and obj:
                relations.append({
                    "head": subj[0],
                    "relation": token.lemma_,
                    "tail": obj[0]
                })

    return relations


def analyze_sentiment(text):
    try:
        result = sentiment_model(text[:510])[0]  # tronque long texte
        return result["label"]
    except:
        return None


# ---------------- API principal ------------------

@router.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    # 1) Lecture du fichier audio
    audio_bytes = await file.read()

    # 2) ASR
    result = transcribe(audio_bytes)
    text = result["text"]
    segments = result["segments"]

    # 3) Résumé
    summary = generate_summary(text)

    # 4) Action items
    action_items = detect_action_items(text)

    # 5) Keywords
    keywords = extract_keywords(text)

    # 6) Thèmes
    themes = extract_themes(text)

    # 7) NER
    ner = extract_ner(text)

    # 8) Relations syntaxiques
    relations = extract_relations(text)

    # 9) Sentiment
    sentiment = analyze_sentiment(text)

    # 10) SVO
    svo = extract_svo(text)

    return {
        "text": text,
        "segments": segments,
        "summary": summary,
        "action_items": action_items,
        "keywords": keywords,
        "themes": themes,

        # Nouveaux champs
        "ner": ner,
        "relations": relations,
        "sentiment": sentiment,
        "svo": svo
    }

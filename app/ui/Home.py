import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import requests
import streamlit as st
from jiwer import cer, wer


# ----------------------------
# CONFIG
# ----------------------------
APP_TITLE = "🎧 TranscriptoSense — Baseline"
API_URL = "http://127.0.0.1:8000/transcribe"

# Home.py est dans: app/ui/Home.py
# data_eval/refs.json est à la racine du projet: transcriptosense/data_eval/refs.json
EVAL_REF_PATH = Path(__file__).resolve().parents[2] / "data_eval" / "refs.json"


# ----------------------------
# UTILS: refs.json
# ----------------------------
def normalize_name(s: str) -> str:
    return (
        s.lower()
        .strip()
        .replace(" ", "")
        .replace("(", "")
        .replace(")", "")
        .replace("[", "")
        .replace("]", "")
    )


def read_refs() -> Dict[str, str]:
    if not EVAL_REF_PATH.exists():
        return {}
    try:
        return json.loads(EVAL_REF_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def write_refs(refs: Dict[str, str]) -> None:
    EVAL_REF_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_REF_PATH.write_text(
        json.dumps(refs, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_reference_for(filename: str) -> Optional[str]:
    refs = read_refs()
    if not refs:
        return None

    # 1) direct
    if filename in refs:
        return refs[filename]

    # 2) normalisé
    base = normalize_name(filename)
    for key, val in refs.items():
        if normalize_name(key) == base:
            return val

    # 3) match sur le "nom sans extension"
    stem = Path(filename).stem
    for key, val in refs.items():
        if Path(key).stem == stem:
            return val

    return None


def save_reference(filename: str, ref_text: str) -> None:
    refs = read_refs()
    refs[filename] = ref_text.strip()
    write_refs(refs)


# ----------------------------
# UTILS: API
# ----------------------------
def call_api_transcribe(file_name: str, file_bytes: bytes, mime_type: str) -> Tuple[bool, Any]:
    """Retourne (ok, data_or_error)"""
    files = {"file": (file_name, file_bytes, mime_type)}
    try:
        res = requests.post(API_URL, files=files, timeout=600)
    except Exception as e:
        return False, f"Erreur réseau / API : {e}"

    if res.status_code != 200:
        try:
            return False, res.json()
        except Exception:
            return False, res.text

    try:
        return True, res.json()
    except Exception:
        return False, "Réponse API invalide (JSON non lisible)."


# ----------------------------
# STREAMLIT UI
# ----------------------------
st.set_page_config(page_title="TranscriptoSense", page_icon="🎧", layout="centered")

st.title(APP_TITLE)
st.caption("Pipeline audio → transcription Whisper → analyse sémantique + évaluation ASR (WER/CER).")

# Upload
audio_file = st.file_uploader(
    "Choisir un fichier audio (.wav / .mp3 / .m4a)",
    type=["wav", "mp3", "m4a"],
)

if audio_file is not None:
    st.audio(audio_file, format=audio_file.type or "audio/mpeg")

st.divider()

# ----------------------------
# SECTION: Référence (Ground Truth)
# ----------------------------
with st.expander("📌 Référence (Ground Truth) pour l’évaluation ASR (WER/CER)", expanded=False):
    st.write(
        "Colle ici la **transcription correcte** (faite manuellement). "
        "Elle sera sauvegardée dans `data_eval/refs.json`."
    )

    ref_existing = load_reference_for(audio_file.name) if audio_file else ""
    ref_input = st.text_area(
        "Transcription de référence",
        value=ref_existing or "",
        height=130,
        placeholder="Ex: Bonjour, aujourd'hui nous allons ...",
        disabled=(audio_file is None),
    )

    col_a, col_b = st.columns([1, 1])
    with col_a:
        save_btn = st.button("💾 Sauvegarder la référence", disabled=(audio_file is None))
    with col_b:
        st.caption(f"📁 Fichier refs : `{EVAL_REF_PATH}`")

    if save_btn:
        if audio_file is None:
            st.warning("Veuillez d'abord uploader un fichier audio.")
            st.stop()

        if not ref_input.strip():
            st.warning("Veuillez coller une référence avant de sauvegarder.")
            st.stop()

        try:
            save_reference(audio_file.name, ref_input)
            st.success(f"✅ Référence sauvegardée pour : {audio_file.name}")
        except Exception as e:
            st.error(f"Erreur lors de la sauvegarde : {e}")

st.divider()

# ----------------------------
# SECTION: Transcription
# ----------------------------
transcribe_btn = st.button("🧠 Transcrire l'audio", disabled=(audio_file is None))

if transcribe_btn:
    if audio_file is None:
        st.warning("Veuillez uploader un fichier audio.")
        st.stop()

    with st.spinner("Transcription en cours..."):
        ok, result = call_api_transcribe(
            file_name=audio_file.name,
            file_bytes=audio_file.getvalue(),
            mime_type=audio_file.type or "audio/mpeg",
        )

    if not ok:
        st.error("❌ Erreur lors de l'appel API /transcribe")
        st.write(result)
        st.stop()

    st.success("✅ Transcription terminée")

    # ✅ Langue détectée (Bloc 3)
    lang = result.get("language", "unknown")
    st.info(f"🌍 Langue détectée : **{lang}**")

    # Champs API
    text = result.get("text", "")
    segments = result.get("segments", [])
    summary = result.get("summary", "")
    action_items = result.get("action_items", [])
    keywords = result.get("keywords", [])
    themes = result.get("themes", [])
    ner = result.get("ner", [])
    relations = result.get("relations", [])
    sentiment = result.get("sentiment", "")
    svo = result.get("svo", [])

    # ----------------------------
    # AFFICHAGE: Résultats
    # ----------------------------
    st.subheader("📝 Texte complet")
    st.write(text if text else "—")

    st.subheader("🟤 Résumé automatique (Bronze)")
    st.write(summary if summary else "—")

    st.subheader("✅ Tâches / Décisions détectées (règles simples)")
    if action_items:
        for i, item in enumerate(action_items, start=1):
            label = "Tâche" if item.get("type") == "task" else "Décision"
            st.markdown(f"**{i}. {label} :** {item.get('sentence', '')}")
    else:
        st.write("—")

    st.subheader("🏷️ Thèmes principaux")
    st.write(", ".join(themes) if themes else "—")

    st.subheader("🔑 Mots-clés (TF-IDF)")
    if keywords:
        for kw in keywords:
            st.markdown(f"- {kw}")
    else:
        st.write("—")

    st.subheader("👤 Entités nommées (NER)")
    if ner:
        for ent in ner:
            st.markdown(f"- **{ent.get('text','')}** — *{ent.get('label','')}*")
    else:
        st.write("—")

    st.subheader("🔗 Relations détectées")
    if relations:
        for r in relations:
            st.markdown(f"- **{r.get('head','')} → {r.get('relation','')} → {r.get('tail','')}**")
    else:
        st.write("—")

    st.subheader("🙂 Analyse de sentiment")
    st.write(f"Sentiment global : **{sentiment}**" if sentiment else "—")

    st.subheader("🧩 Extraction syntaxique (SVO)")
    if svo:
        for triple in svo:
            st.markdown(
                f"- **{triple.get('subject','')} — {triple.get('verb','')} — {triple.get('object','')}**"
            )
    else:
        st.write("—")

    # ----------------------------
    # ÉVALUATION ASR
    # ----------------------------
    st.subheader("📊 Évaluation ASR (WER / CER)")
    ref_text = load_reference_for(audio_file.name)

    if ref_text and text:
        try:
            w = wer(ref_text, text) * 100
            c = cer(ref_text, text) * 100

            col1, col2 = st.columns(2)
            with col1:
                st.metric("WER", f"{w:.2f} %")
            with col2:
                st.metric("CER", f"{c:.2f} %")

            with st.expander("Voir la référence utilisée"):
                st.write(ref_text)

        except Exception as e:
            st.error(f"Erreur lors du calcul WER/CER : {e}")
    else:
        st.info(
            "Aucune référence trouvée pour ce fichier. "
            "Ajoute-la dans l’expander **Référence (Ground Truth)** pour activer WER/CER."
        )

    # ----------------------------
    # SEGMENTS
    # ----------------------------
    st.subheader("⏱️ Segments (Whisper)")
    if segments:
        for idx, seg in enumerate(segments, start=1):
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", 0.0))
            seg_text = seg.get("text", "")
            st.markdown(f"**{idx}. [{start:.2f}s → {end:.2f}s]** {seg_text}")
    else:
        st.write("—")

        

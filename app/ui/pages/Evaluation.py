import json
from pathlib import Path
import streamlit as st

st.set_page_config(page_title="Évaluation", page_icon="📊", layout="centered")

st.title("📊 TranscriptoSense — Évaluation")
st.caption("Métriques ASR (WER/CER/latence) + Sémantique (F1 NER, F1 Actions).")

# Racine du projet : .../transcriptosense
ROOT = Path(__file__).resolve().parents[3]

ASR_PATH = ROOT / "data_eval" / "asr_benchmark.json"
SEM_PATH = ROOT / "data_eval" / "semantic_results.json"


def read_json(path: Path):
    if not path.exists():
        return None, f"Fichier introuvable : {path}"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except Exception as e:
        return None, f"Erreur lecture JSON ({path.name}) : {e}"


# =========================
# ASR METRICS
# =========================
st.subheader("🎙️ Évaluation ASR (WER / CER / latence)")

asr_data, asr_err = read_json(ASR_PATH)
if asr_err:
    st.error(asr_err)
else:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Nb fichiers", asr_data.get("n_files", 0))
    with col2:
        avg_wer = asr_data.get("avg_wer")
        st.metric("WER moyen", f"{avg_wer*100:.2f} %" if avg_wer is not None else "—")
    with col3:
        avg_cer = asr_data.get("avg_cer")
        st.metric("CER moyen", f"{avg_cer*100:.2f} %" if avg_cer is not None else "—")

    st.write(f"⏱️ Latence moyenne : **{asr_data.get('avg_latency_ms', 0):.0f} ms**")

    with st.expander("Détails ASR par fichier"):
        for row in asr_data.get("by_file", []):
            st.markdown(
                f"- **{row.get('file')}** | lang={row.get('language')} | "
                f"WER={row.get('wer',0)*100:.2f}% | CER={row.get('cer',0)*100:.2f}% | "
                f"latence={row.get('latency_ms',0):.0f}ms"
            )

st.divider()


# =========================
# SEMANTIC METRICS
# =========================
st.subheader("🧠 Évaluation Sémantique (F1 NER / F1 Actions)")

sem_data, sem_err = read_json(SEM_PATH)
if sem_err:
    st.warning(
        "Le fichier sémantique n'existe pas encore.\n\n"
        f"➡️ À créer plus tard : **{SEM_PATH}**"
    )
else:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Nb fichiers", sem_data.get("n_files", 0))
    with col2:
        avg_ner_f1 = sem_data.get("avg_ner_f1")
        st.metric("F1 NER moyen", f"{avg_ner_f1:.3f}" if avg_ner_f1 is not None else "—")
    with col3:
        avg_act_f1 = sem_data.get("avg_actions_f1")
        st.metric("F1 Actions moyen", f"{avg_act_f1:.3f}" if avg_act_f1 is not None else "—")

    with st.expander("Détails sémantiques par fichier"):
        for row in sem_data.get("by_file", []):
            if row.get("skipped"):
                st.warning(f"{row.get('file')} — skipped ({row.get('reason')})")
                continue

            ner = row.get("ner", {})
            act = row.get("actions", {})

            st.markdown(
                f"### {row.get('file')} (lang={row.get('language')})\n"
                f"- **NER** : P={ner.get('precision',0):.2f} | R={ner.get('recall',0):.2f} | F1={ner.get('f1',0):.2f}\n"
                f"- **Actions** : P={act.get('precision',0):.2f} | R={act.get('recall',0):.2f} | F1={act.get('f1',0):.2f}\n"
                f"- Latence pipeline : **{row.get('latency_ms',0):.0f} ms**"
            )

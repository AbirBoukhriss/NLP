from docx import Document
from pathlib import Path

def export_docx(text, summary, actions, filename):
    doc = Document()
    doc.add_heading("TranscriptoSense – Compte rendu", 1)

    doc.add_heading("Transcription", 2)
    doc.add_paragraph(text)

    doc.add_heading("Résumé", 2)
    doc.add_paragraph(summary)

    doc.add_heading("Actions / Décisions", 2)
    for a in actions:
        doc.add_paragraph(f"- {a['sentence']}")

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    path = out / f"{filename}.docx"
    doc.save(path)

    return str(path)

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from pathlib import Path
import tempfile

from app.core.pipeline import run_minimal_pipeline
from app.core.export_docx import export_docx
from app.core.export_json import export_json

app = FastAPI(title="TranscriptoSense API", version="0.1")


@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    # 1) Sauvegarder le fichier uploadé dans un fichier temporaire
    ext = Path(file.filename).suffix.lower()

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    # 2) Exécuter le pipeline (ASR + sémantique)
    result = run_minimal_pipeline(tmp_path)

    # 3) Exporter DOCX + JSON (Bloc 2)
    filename_stem = Path(file.filename).stem

    try:
        docx_path = export_docx(
            text=result.get("text", ""),
            summary=result.get("summary", ""),
            actions=result.get("action_items", []),
            filename=filename_stem,
        )
    except Exception as e:
        docx_path = None
        result["export_docx_error"] = str(e)

    try:
        json_path = export_json(result, filename_stem)
    except Exception as e:
        json_path = None
        result["export_json_error"] = str(e)

    # 4) Ajouter les chemins des exports dans la réponse
    result["export_docx"] = docx_path
    result["export_json"] = json_path

    return JSONResponse(result)

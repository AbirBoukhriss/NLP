import json
from pathlib import Path

def export_json(data, filename):
    out = Path("outputs")
    out.mkdir(exist_ok=True)

    path = out / f"{filename}.json"
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    return str(path)

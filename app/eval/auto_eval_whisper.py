# app/eval/auto_eval_whisper.py

from pathlib import Path
from typing import List, Tuple

from app.core.pipeline import run_minimal_pipeline
from app.eval.asr_metrics import compute_asr_metrics


# Extensions audio acceptées
AUDIO_EXTS = (".wav", ".mp3", ".m4a")


def find_project_root() -> Path:
    """
    Retourne la racine du projet (dossier transcriptosense).
    __file__ = app/eval/auto_eval_whisper.py
    parents[0] = app/eval
    parents[1] = app
    parents[2] = transcriptosense
    """
    return Path(__file__).resolve().parents[2]


def generate_predictions_and_pairs(data_eval_dir: Path) -> List[Tuple[str, str]]:
    """
    Parcourt le dossier data_eval/, pour chaque audio :
      - lit 01_ref.txt
      - lance run_minimal_pipeline() sur 01.mp3
      - écrit 01_pred.txt automatiquement
      - renvoie la liste (ref, pred) pour calculer WER/CER
    """
    if not data_eval_dir.exists():
        raise FileNotFoundError(f"Dossier introuvable : {data_eval_dir}")

    pairs: List[Tuple[str, str]] = []

    # On cherche tous les fichiers audio : 01.mp3, 02.wav, etc.
    audio_files = sorted(
        [f for f in data_eval_dir.iterdir() if f.suffix.lower() in AUDIO_EXTS]
    )

    if not audio_files:
        print(f"[WARN] Aucun fichier audio trouvé dans {data_eval_dir}")
        return pairs

    print(f"[INFO] {len(audio_files)} fichiers audio détectés pour l'évaluation.\n")

    for audio_path in audio_files:
        base = audio_path.stem  # '01' pour 01.mp3
        ref_path = data_eval_dir / f"{base}_ref.txt"
        pred_path = data_eval_dir / f"{base}_pred.txt"

        if not ref_path.exists():
            print(f"[WARN] Pas de fichier référence : {ref_path.name} → on saute.")
            continue

        print(f"[INFO] Traitement de {audio_path.name} ...")

        # 1) Lire la vérité terrain
        ref_text = ref_path.read_text(encoding="utf-8").strip()

        # 2) Lancer ton pipeline Whisper pour obtenir la transcription
        result = run_minimal_pipeline(str(audio_path))
        hyp_text = (result.get("text") or "").strip()

        if not hyp_text:
            print(f"[WARN] Transcription vide pour {audio_path.name}, on saute.")
            continue

        # 3) Sauver la prédiction dans 01_pred.txt
        pred_path.write_text(hyp_text, encoding="utf-8")

        print(f"    ↳ Fichier prédiction généré : {pred_path.name}")

        # 4) Ajouter à la liste des paires (ref, hyp)
        pairs.append((ref_text, hyp_text))

    return pairs


if __name__ == "__main__":
    root = find_project_root()
    data_eval_dir = root / "data_eval"

    print(f"Dossier d'évaluation : {data_eval_dir}\n")

    pairs = generate_predictions_and_pairs(data_eval_dir)

    if not pairs:
        print("❌ Aucune paire (ref, pred) générée → vérifier data_eval/.")
    else:
        metrics = compute_asr_metrics(pairs)
        print("\n=== Résultats ASR (Whisper auto) ===")
        print(f"  Nb échantillons : {metrics['nb_samples']}")
        print(f"  WER : {metrics['wer'] * 100:.2f}%")
        print(f"  CER : {metrics['cer'] * 100:.2f}%")
        print("\n✅ Évaluation terminée.")

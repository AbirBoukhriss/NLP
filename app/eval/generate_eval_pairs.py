# app/eval/generate_eval_pairs.py

from pathlib import Path
from app.eval.asr_metrics import DATA_EVAL_FOLDER, load_pairs, compute_asr_metrics


def get_next_id(folder: Path) -> str:
    """
    Trouve le prochain ID disponible : 01, 02, 03, ...
    en regardant les fichiers existants *_ref.txt.
    """
    existing = sorted(folder.glob("*_ref.txt"))
    if not existing:
        return "01"

    ids = []
    for f in existing:
        # "01_ref.txt" -> "01" -> 1
        prefix = f.name.split("_")[0]
        try:
            ids.append(int(prefix))
        except ValueError:
            continue

    if not ids:
        return "01"

    return f"{max(ids) + 1:02d}"


def main():
    folder = DATA_EVAL_FOLDER
    folder.mkdir(exist_ok=True)

    print(f"Dossier d'évaluation : {folder}")

    while True:
        print("\n--- Nouvelle paire (ref / pred) ---")
        ref = input("➡ Transcription RÉFÉRENCE (vérité terrain) \n(vide pour arrêter) :\n> ").strip()
        if not ref:
            print("Arrêt de la saisie.")
            break

        hyp = input("\n➡ Transcription PREDICTION (sortie Whisper) :\n> ").strip()
        if not hyp:
            print("⚠ Prédiction vide, paire ignorée.")
            continue

        pair_id = get_next_id(folder)
        ref_path = folder / f"{pair_id}_ref.txt"
        hyp_path = folder / f"{pair_id}_pred.txt"

        ref_path.write_text(ref, encoding="utf-8")
        hyp_path.write_text(hyp, encoding="utf-8")

        print(f"✅ Paires sauvegardées : {ref_path.name} / {hyp_path.name}")

        # Recalcul des métriques globales
        pairs = load_pairs(folder)
        if not pairs:
            print("\n[WARN] Aucune paire valide pour le calcul.")
            continue

        metrics = compute_asr_metrics(pairs)
        print("\n=== Résultats ASR cumulés ===")
        print(f"  Nb échantillons : {metrics['nb_samples']}")
        print(f"  WER : {metrics['wer']*100:.2f} %")
        print(f"  CER : {metrics['cer']*100:.2f} %")


if __name__ == "__main__":
    main()

# app/eval/asr_metrics.py

from pathlib import Path
from typing import List, Tuple
from jiwer import wer, cer

# Dossier où se trouvent les fichiers 01_ref.txt, 01_pred.txt, etc.
DATA_EVAL_FOLDER = Path(__file__).resolve().parents[1] / "data_eval"


def load_pairs(folder: Path = DATA_EVAL_FOLDER) -> List[Tuple[str, str]]:
    """
    Charge des paires (reference, hypothesis) à partir d'un dossier.

    Format :
      data_eval/
        01_ref.txt
        01_pred.txt
        02_ref.txt
        02_pred.txt
        ...
    """
    pairs: List[Tuple[str, str]] = []

    if not folder.exists():
        print(f"[WARN] Le dossier {folder} n'existe pas encore.")
        return pairs

    for ref_file in sorted(folder.glob("*_ref.txt")):
        hyp_file = folder / ref_file.name.replace("_ref.txt", "_pred.txt")
        if not hyp_file.exists():
            print(f"[WARN] Pas de prédiction pour {ref_file.name}, on saute.")
            continue

        ref_text = ref_file.read_text(encoding="utf-8").strip()
        hyp_text = hyp_file.read_text(encoding="utf-8").strip()

        # On ignore les lignes vides (pour éviter l'erreur "empty strings")
        if not ref_text or not hyp_text:
            print(f"[WARN] Fichier vide pour {ref_file.name}, on ignore.")
            continue

        pairs.append((ref_text, hyp_text))

    return pairs


def compute_asr_metrics(pairs: List[Tuple[str, str]]):
    """
    Calcule WER et CER globaux sur toutes les paires.
    """
    if not pairs:
        raise ValueError("Aucune paire (ref, hyp) fournie pour l'évaluation.")

    refs = [p[0] for p in pairs]
    hyps = [p[1] for p in pairs]

    global_wer = wer(refs, hyps)
    global_cer = cer(refs, hyps)

    return {
        "wer": global_wer,
        "cer": global_cer,
        "nb_samples": len(pairs),
    }


if __name__ == "__main__":
    pairs = load_pairs()
    if not pairs:
        print("Aucune paire trouvée dans data_eval/. Ajoute des ref/pred d'abord.")
    else:
        metrics = compute_asr_metrics(pairs)
        print("=== Résultats ASR ===")
        print(f"  Nb échantillons : {metrics['nb_samples']}")
        print(f"  WER : {metrics['wer']:.3f}")
        print(f"  CER : {metrics['cer']:.3f}")

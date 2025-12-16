from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rouge_score import rouge_scorer

from app.core.pipeline import run_minimal_pipeline


# ----------------------------
# CONFIG PATHS
# ----------------------------
ROOT = Path(__file__).resolve().parents[2]  # .../transcriptosense
AUDIO_DIR = ROOT / "data" / "audio"
GOLD_PATH = ROOT / "data_eval" / "sem_gold.json"
OUT_PATH = ROOT / "data_eval" / "semantic_benchmark.json"


# ----------------------------
# NORMALISATION / MATCHING
# ----------------------------
def normalize_text(s: str) -> str:
    """Normalise fort pour comparer : minuscule, sans ponctuation, espaces clean."""
    s = (s or "").lower().strip()
    s = re.sub(r"[“”\"'’`]", "", s)
    s = re.sub(r"[^a-z0-9àâçéèêëîïôûùüÿñæœ\s-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokens(s: str) -> List[str]:
    s = normalize_text(s)
    if not s:
        return []
    return s.split()


def jaccard(a: str, b: str) -> float:
    """Similarité simple basée sur tokens (0..1)."""
    ta = set(tokens(a))
    tb = set(tokens(b))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def greedy_soft_match(
    preds: List[str],
    refs: List[str],
    threshold: float = 0.45,
) -> Tuple[int, int, int]:
    """
    Matching souple 1-1 (greedy) entre deux listes.
    Retourne (tp, fp, fn)
    """
    preds_n = [p for p in preds if normalize_text(p)]
    refs_n = [r for r in refs if normalize_text(r)]

    used_pred = set()
    used_ref = set()
    tp = 0

    # On match chaque ref avec le meilleur pred disponible
    for ri, r in enumerate(refs_n):
        best_pi = None
        best_score = 0.0
        for pi, p in enumerate(preds_n):
            if pi in used_pred:
                continue
            score = jaccard(p, r)
            if score > best_score:
                best_score = score
                best_pi = pi
        if best_pi is not None and best_score >= threshold:
            tp += 1
            used_pred.add(best_pi)
            used_ref.add(ri)

    fp = len(preds_n) - len(used_pred)
    fn = len(refs_n) - len(used_ref)
    return tp, fp, fn


def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def is_supported_for_semantic_eval(lang: str) -> bool:
    """On évalue F1 NER/ACTIONS seulement en FR (baseline spaCy FR)."""
    return (lang or "").lower().startswith("fr")


def ents_to_strings(ner_list: List[Dict[str, Any]]) -> List[str]:
    """
    Convertit ner=[{text,label},...] -> ["text||label", ...]
    (pour matcher avec label)
    """
    out = []
    for e in ner_list or []:
        t = (e.get("text") or "").strip()
        lab = (e.get("label") or "").strip()
        if t:
            out.append(f"{t}||{lab}")
    return out


def split_ent(s: str) -> Tuple[str, str]:
    if "||" in s:
        t, lab = s.split("||", 1)
        return t.strip(), lab.strip()
    return s.strip(), ""


def ner_match_soft(
    pred_ner: List[Dict[str, Any]],
    ref_ner: List[Dict[str, Any]],
    threshold: float = 0.60,
    require_label: bool = False,
) -> Dict[str, float]:
    """
    Matching NER souple.
    - match texte (containment + jaccard)
    - label optionnel
    """
    pred = ents_to_strings(pred_ner)
    ref = ents_to_strings(ref_ner)

    used_pred = set()
    used_ref = set()
    tp = 0

    for ri, r in enumerate(ref):
        rt, rl = split_ent(r)

        best_pi = None
        best_score = 0.0

        for pi, p in enumerate(pred):
            if pi in used_pred:
                continue
            pt, pl = split_ent(p)

            # si on exige label, mismatch => score 0
            if require_label and rl and pl and rl != pl:
                continue

            # score texte : containment OU jaccard
            nt_r = normalize_text(rt)
            nt_p = normalize_text(pt)
            if not nt_r or not nt_p:
                continue

            containment = 1.0 if (nt_r in nt_p or nt_p in nt_r) else 0.0
            score = max(containment, jaccard(pt, rt))

            # bonus léger si label identique
            if rl and pl and rl == pl:
                score += 0.05

            if score > best_score:
                best_score = score
                best_pi = pi

        if best_pi is not None and best_score >= threshold:
            tp += 1
            used_pred.add(best_pi)
            used_ref.add(ri)

    fp = len(pred) - len(used_pred)
    fn = len(ref) - len(used_ref)
    return prf(tp, fp, fn)


# ----------------------------
# LOADING GOLD
# ----------------------------
def load_gold() -> Dict[str, Any]:
    if not GOLD_PATH.exists():
        raise FileNotFoundError(f"Fichier gold introuvable: {GOLD_PATH}")
    return json.loads(GOLD_PATH.read_text(encoding="utf-8"))


# ----------------------------
# MAIN EVAL
# ----------------------------
def main() -> None:
    gold = load_gold()

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    by_file: List[Dict[str, Any]] = []

    rouge1_fs: List[float] = []
    rouge2_fs: List[float] = []
    rougel_fs: List[float] = []

    act_f1s: List[float] = []   # seulement FR
    ner_f1s: List[float] = []   # seulement FR

    n_files = 0

    for file_name, g in gold.items():
        audio_path = AUDIO_DIR / file_name
        if not audio_path.exists():
            print(f"⚠️ Audio manquant (skip): {audio_path}")
            continue

        n_files += 1

        t0 = time.perf_counter()
        result = run_minimal_pipeline(str(audio_path))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        lang = result.get("language", "unknown")
        pred_summary = result.get("summary", "") or ""
        pred_actions = [it.get("sentence", "") for it in (result.get("action_items") or [])]
        pred_ner = result.get("ner", []) or []

        ref_summary = (g.get("summary_ref") or "")
        ref_actions = g.get("action_items_ref", []) or []
        ref_ner = g.get("ner_ref", []) or []

        # --- ROUGE Summary ---
        scores = scorer.score(ref_summary, pred_summary)
        r1 = scores["rouge1"].fmeasure
        r2 = scores["rouge2"].fmeasure
        rL = scores["rougeL"].fmeasure

        rouge1_fs.append(r1)
        rouge2_fs.append(r2)
        rougel_fs.append(rL)

        # --- Actions / NER (seulement FR) ---
        act_metrics: Optional[Dict[str, float]]
        ner_metrics: Optional[Dict[str, float]]

        if is_supported_for_semantic_eval(lang):
            tp, fp, fn = greedy_soft_match(pred_actions, ref_actions, threshold=0.45)
            act_metrics = prf(tp, fp, fn)

            ner_metrics = ner_match_soft(
                pred_ner=pred_ner,
                ref_ner=ref_ner,
                threshold=0.60,
                require_label=False,  # tu peux passer à True si tu veux être plus strict
            )

            act_f1s.append(act_metrics["f1"])
            ner_f1s.append(ner_metrics["f1"])
        else:
            # Pour AR/Darija : on ne juge pas NER/Actions FR
            act_metrics = None
            ner_metrics = None

        # Stock
        by_file.append(
            {
                "file": file_name,
                "language": lang,
                "latency_ms": latency_ms,
                "rouge1_f": r1,
                "rouge2_f": r2,
                "rougeL_f": rL,
                "action_items_f1": act_metrics,
                "ner_f1": ner_metrics,
            }
        )

        # Log console
        act_f1_show = act_metrics["f1"] if act_metrics else None
        ner_f1_show = ner_metrics["f1"] if ner_metrics else None
        print(
            f"{file_name} -> ROUGE1={r1:.3f} ROUGEL={rL:.3f} | "
            f"ACT_F1={act_f1_show if act_f1_show is not None else 'N/A'} | "
            f"NER_F1={ner_f1_show if ner_f1_show is not None else 'N/A'}"
        )

    report = {
        "n_files": n_files,
        "avg_rouge1_f": sum(rouge1_fs) / len(rouge1_fs) if rouge1_fs else None,
        "avg_rouge2_f": sum(rouge2_fs) / len(rouge2_fs) if rouge2_fs else None,
        "avg_rougeL_f": sum(rougel_fs) / len(rougel_fs) if rougel_fs else None,
        # moyennes seulement FR (sinon None si aucun FR)
        "avg_action_items_f1": sum(act_f1s) / len(act_f1s) if act_f1s else None,
        "avg_ner_f1": sum(ner_f1s) / len(ner_f1s) if ner_f1s else None,
        "by_file": by_file,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ Rapport écrit dans: {OUT_PATH}")


if __name__ == "__main__":
    main()

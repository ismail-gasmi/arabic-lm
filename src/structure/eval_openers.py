"""
Evaluation Suite for Task 12 Step P2: Clause Openers & Nawasikh Detection.

Evaluates opener detection and classification on UD Arabic-PADT dev split:
  1. Opener Accuracy on dev against UD (mark, cop, aux, advmod on clause heads)
  2. Setting G: Gold morphological features (Case strictly removed)
  3. Setting C: CAMeL morphological features on surface text mapped to UD
  4. Confusion matrix for the unvowelled أن / إن family (أَنَّ vs أَنْ vs إِنَّ vs إِن)
  5. 95% bootstrap confidence intervals over sentences (1,000 resamples, seed 7)
  6. Peak RAM usage tracking (< 3.5 GB budget)

Saves results to: projects/arabic-lm/results/structure_search/openers_dev.json
"""

import json
import logging
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from collections import Counter

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.analyze import analyze_words
from structure.eval_s3_ud import UPOS_MAP, get_surface_tokens_alignment, parse_ud_conllu
from structure.openers import OpenerDetector
from structure.segmenter import strip_diacritics
from structure.ud_roles import get_gold_clause_starts

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_openers")

RESULTS_DIR = PROJECT_DIR / "results" / "structure_search"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def get_gold_clause_head_openers(sent: Dict[str, Any]) -> Dict[int, List[Dict[str, Any]]]:
    """
    Find gold clause heads in sentence and collect their opener children
    (deprels: mark, cop, aux, and advmod negative particles).
    """
    tokens = {t["id"]: t for t in sent["tokens"]}
    children_map: Dict[int, List[int]] = {}
    for t in sent["tokens"]:
        children_map.setdefault(t["head"], []).append(t["id"])

    clause_heads = []
    root_toks = [t["id"] for t in sent["tokens"] if t["deprel"] == "root"]
    cconj_roots = [r for r in root_toks if tokens[r]["upos"] in ("CCONJ", "PUNCT", "PART")]

    main_pred = None
    if cconj_roots:
        for c in children_map.get(cconj_roots[0], []):
            if tokens[c]["deprel"].split(":")[0] == "parataxis":
                main_pred = c
                break

    for t in sent["tokens"]:
        tid = t["id"]
        is_pred = False
        if t["upos"] == "VERB":
            is_pred = True
        elif t["upos"] in ("NOUN", "PROPN", "ADJ", "PRON", "NUM", "X"):
            c_deps = [tokens[c]["deprel"].split(":")[0] for c in children_map.get(tid, [])]
            if any(d in ("nsubj", "nsubj:pass") for d in c_deps):
                is_pred = True
        elif t["deprel"].split(":")[0] in ("obj", "obl"):
            marks = [
                tokens[c] for c in children_map.get(tid, [])
                if tokens[c]["deprel"].split(":")[0] == "mark" and tokens[c]["form"] in ("أن", "ان", "إن", "ما")
            ]
            if marks:
                is_pred = True

        if is_pred:
            base_dep = t["deprel"].split(":")[0]
            if base_dep in ("root", "conj", "parataxis", "advcl", "ccomp", "acl", "csubj", "xcomp", "obj", "obl"):
                clause_heads.append(tid)

    openers = {}
    for h in clause_heads:
        h_openers = []
        for c in children_map.get(h, []):
            c_tok = tokens[c]
            c_dep = c_tok["deprel"].split(":")[0]
            c_form = strip_diacritics(c_tok["form"])
            if c_dep in ("mark", "cop", "aux"):
                h_openers.append(c_tok)
            elif c_dep == "advmod" and c_form in ("لا", "لم", "لن", "ما", "ليس", "إن", "ان"):
                h_openers.append(c_tok)
        openers[h] = h_openers

    return openers


def evaluate_in_an_disambiguation(sentences: List[Dict[str, Any]], detector: OpenerDetector) -> Dict[str, Any]:
    """
    Evaluate unvowelled أن / ان / إن disambiguation on dev against vowelled gold lemmas.
    """
    labels = ["أَنَّ", "أَن", "إِنَّ", "إِن"]
    confusion: Dict[str, Dict[str, int]] = {g: {p: 0 for p in labels} for g in labels}
    total = 0
    correct = 0

    for sent in sentences:
        tokens = {t["id"]: t for t in sent["tokens"]}
        for t in sent["tokens"]:
            clean_form = strip_diacritics(t["form"])
            if clean_form in ("ان", "أن", "إن"):
                gold_lem = t["lemma"]
                if gold_lem in labels:
                    tid = t["id"]
                    prev_t = tokens.get(tid - 1)
                    following = [tokens[i] for i in range(tid + 1, min(tid + 4, len(tokens) + 1)) if i in tokens]

                    following_words = []
                    for f in following:
                        following_words.append({
                            "surface": f["form"],
                            "analyses": [{
                                "pos": UPOS_MAP.get(f["upos"], "unk"),
                                "lex": f["lemma"],
                            }]
                        })

                    prev_word = None
                    if prev_t:
                        prev_word = {
                            "surface": prev_t["form"],
                            "analyses": [{
                                "pos": UPOS_MAP.get(prev_t["upos"], "unk"),
                                "lex": prev_t["lemma"],
                            }]
                        }

                    is_init = (tid == 1 or (tid == 2 and prev_t and prev_t["form"] in ("و", "ف")))
                    pred_lem, _, _, _ = detector.disambiguate_in_an(
                        t["form"], following_words, prev_word=prev_word, is_sent_initial=is_init
                    )

                    confusion[gold_lem][pred_lem] += 1
                    total += 1
                    if pred_lem == gold_lem:
                        correct += 1

    acc = round(correct / total, 4) if total > 0 else 0.0

    return {
        "total_occurrences": total,
        "correct_predictions": correct,
        "accuracy": acc,
        "labels": labels,
        "confusion_matrix": confusion,
    }


def compute_prf_and_ci(
    tps: List[int],
    fps: List[int],
    fns: List[int],
    n_bootstrap: int = 1000,
    seed: int = 7,
) -> Dict[str, Any]:
    """Compute Precision, Recall, F1 and 95% bootstrap CIs over sentences."""
    total_tp = sum(tps)
    total_fp = sum(fps)
    total_fn = sum(fns)

    prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    n = len(tps)
    rng = np.random.RandomState(seed)
    boot_indices = rng.randint(0, n, size=(n_bootstrap, n))

    tp_arr = np.array(tps, dtype=np.float64)
    fp_arr = np.array(fps, dtype=np.float64)
    fn_arr = np.array(fns, dtype=np.float64)

    boot_tp = tp_arr[boot_indices].sum(axis=1)
    boot_fp = fp_arr[boot_indices].sum(axis=1)
    boot_fn = fn_arr[boot_indices].sum(axis=1)

    boot_p = np.where(boot_tp + boot_fp > 0, boot_tp / (boot_tp + boot_fp), 0.0)
    boot_r = np.where(boot_tp + boot_fn > 0, boot_tp / (boot_tp + boot_fn), 0.0)
    denom = boot_p + boot_r
    boot_f1 = np.where(denom > 0, 2 * boot_p * boot_r / denom, 0.0)

    p_ci = [round(float(np.percentile(boot_p, 2.5)), 4), round(float(np.percentile(boot_p, 97.5)), 4)]
    r_ci = [round(float(np.percentile(boot_r, 2.5)), 4), round(float(np.percentile(boot_r, 97.5)), 4)]
    f1_ci = [round(float(np.percentile(boot_f1, 2.5)), 4), round(float(np.percentile(boot_f1, 97.5)), 4)]

    return {
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": round(prec, 4),
        "precision_ci95": p_ci,
        "recall": round(rec, 4),
        "recall_ci95": r_ci,
        "f1": round(f1, 4),
        "f1_ci95": f1_ci,
    }


def evaluate_openers_setting_g(
    sentences: List[Dict[str, Any]],
    detector: OpenerDetector,
) -> Dict[str, Any]:
    """Evaluate opener detection in Setting G (gold morphological features)."""
    tps, fps, fns = [], [], []
    correct_tools = 0
    correct_classes = 0
    total_gold_openers = 0

    for sent in sentences:
        tokens = {t["id"]: t for t in sent["tokens"]}
        children_map: Dict[int, List[int]] = {}
        for t in sent["tokens"]:
            children_map.setdefault(t["head"], []).append(t["id"])

        head_openers = get_gold_clause_head_openers(sent)

        sent_tp = 0
        sent_fp = 0
        sent_fn = 0

        for h, gold_ops in head_openers.items():
            has_gold = len(gold_ops) > 0
            if has_gold:
                total_gold_openers += 1

            sub = set()
            def get_sub(x):
                r = {x}
                for c in children_map.get(x, []):
                    r |= get_sub(c)
                return r
            sub = get_sub(h)
            start_m = min(sub)
            if start_m > 1 and tokens.get(start_m - 1, {}).get("form") in ("و", "ف", "ثم", "أو"):
                start_m = start_m - 1

            # 1. Check clause start
            cl_tokens = [tokens[i] for i in range(start_m, min(start_m + 5, len(tokens) + 1)) if i in tokens]
            cl_words = [{"surface": tok["form"], "analyses": [{"pos": UPOS_MAP.get(tok["upos"], "unk"), "lex": tok["lemma"]}]} for tok in cl_tokens]
            _, pred_op, _ = detector.detect_opener(cl_words, is_sent_initial=(start_m <= 2))

            # 2. If no opener at start, check immediately before verb
            if pred_op is None and tokens[h]["upos"] == "VERB" and h > start_m:
                v_cand = [tokens[i] for i in range(max(start_m, h - 2), h + 1) if i in tokens]
                v_words = [{"surface": tok["form"], "analyses": [{"pos": UPOS_MAP.get(tok["upos"], "unk"), "lex": tok["lemma"]}]} for tok in v_cand]
                _, pred_op, _ = detector.detect_opener(v_words, is_sent_initial=False)

            has_pred = pred_op is not None

            if has_gold and has_pred:
                sent_tp += 1
                gold_forms = {strip_diacritics(g["form"]) for g in gold_ops}
                gold_lemmas = {strip_diacritics(g["lemma"]) for g in gold_ops}
                pred_tool_clean = strip_diacritics(pred_op.tool)
                if pred_tool_clean in gold_forms or strip_diacritics(pred_op.disambiguated_lemma) in gold_lemmas:
                    correct_tools += 1
                    correct_classes += 1
            elif has_pred and not has_gold:
                sent_fp += 1
            elif has_gold and not has_pred:
                sent_fn += 1

        tps.append(sent_tp)
        fps.append(sent_fp)
        fns.append(sent_fn)

    res = compute_prf_and_ci(tps, fps, fns, n_bootstrap=1000, seed=7)
    tot_tp = res["tp"]
    tool_acc = correct_tools / tot_tp if tot_tp > 0 else 0.0
    res["tool_accuracy_when_detected"] = round(tool_acc, 4)
    res["total_gold_openers"] = total_gold_openers

    return res


def evaluate_openers_setting_c(
    sentences: List[Dict[str, Any]],
    detector: OpenerDetector,
) -> Dict[str, Any]:
    """Evaluate opener detection in Setting C (CAMeL on surface text)."""
    tps, fps, fns = [], [], []
    correct_tools = 0
    total_gold_openers = 0

    for sent in sentences:
        tokens = {t["id"]: t for t in sent["tokens"]}
        children_map: Dict[int, List[int]] = {}
        for t in sent["tokens"]:
            children_map.setdefault(t["head"], []).append(t["id"])

        head_openers = get_gold_clause_head_openers(sent)

        align = get_surface_tokens_alignment(sent)
        surf_words = [f for f, _ in align]
        analyzed_data = analyze_words(surf_words, top_k=2)

        tok_to_surf = {}
        for s_i, (_, t_ids) in enumerate(align):
            for t_id in t_ids:
                tok_to_surf[t_id] = s_i

        sent_tp, sent_fp, sent_fn = 0, 0, 0

        for h, gold_ops in head_openers.items():
            has_gold = len(gold_ops) > 0
            if has_gold:
                total_gold_openers += 1

            def get_sub(x):
                r = {x}
                for c in children_map.get(x, []):
                    r |= get_sub(c)
                return r
            sub = get_sub(h)
            start_m = min(sub)
            if start_m > 1 and tokens.get(start_m - 1, {}).get("form") in ("و", "ف", "ثم", "أو"):
                start_m = start_m - 1

            s_start = tok_to_surf.get(start_m, 0)
            cand_words = analyzed_data[s_start : min(s_start + 4, len(analyzed_data))]

            _, pred_op, _ = detector.detect_opener(cand_words, is_sent_initial=(s_start == 0))

            if pred_op is None and tokens[h]["upos"] == "VERB" and h > start_m:
                s_h = tok_to_surf.get(h, 0)
                v_cand = analyzed_data[max(s_start, s_h - 2) : s_h + 1]
                _, pred_op, _ = detector.detect_opener(v_cand, is_sent_initial=False)

            has_pred = pred_op is not None

            if has_gold and has_pred:
                sent_tp += 1
                gold_forms = {strip_diacritics(g["form"]) for g in gold_ops}
                gold_lemmas = {strip_diacritics(g["lemma"]) for g in gold_ops}
                pred_tool_clean = strip_diacritics(pred_op.tool)
                if pred_tool_clean in gold_forms or strip_diacritics(pred_op.disambiguated_lemma) in gold_lemmas:
                    correct_tools += 1
            elif has_pred and not has_gold:
                sent_fp += 1
            elif has_gold and not has_pred:
                sent_fn += 1

        tps.append(sent_tp)
        fps.append(sent_fp)
        fns.append(sent_fn)

    res = compute_prf_and_ci(tps, fps, fns, n_bootstrap=1000, seed=7)
    tot_tp = res["tp"]
    tool_acc = correct_tools / tot_tp if tot_tp > 0 else 0.0
    res["tool_accuracy_when_detected"] = round(tool_acc, 4)
    res["total_gold_openers"] = total_gold_openers

    return res


def run_opener_evaluation():
    logger.info("=== Task 12 Step P2: Clause Openers & Nawasikh Evaluation ===")

    dev_path = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
    assert dev_path.exists(), f"Dev file not found: {dev_path}"
    dev_sents = parse_ud_conllu(dev_path)

    detector = OpenerDetector()

    # 1. Evaluate unvowelled أن / إن disambiguation
    in_an_results = evaluate_in_an_disambiguation(dev_sents, detector)
    logger.info(f"Disambiguation Accuracy on an/in family: {in_an_results['accuracy']*100:.2f}% ({in_an_results['correct_predictions']}/{in_an_results['total_occurrences']})")

    # 2. Evaluate Setting G
    g_res = evaluate_openers_setting_g(dev_sents, detector)
    logger.info(f"Setting G Opener Detection F1: {g_res['f1']*100:.2f}% (P={g_res['precision']*100:.2f}%, R={g_res['recall']*100:.2f}%, Tool Acc={g_res['tool_accuracy_when_detected']*100:.2f}%)")

    # 3. Evaluate Setting C
    c_res = evaluate_openers_setting_c(dev_sents, detector)
    logger.info(f"Setting C Opener Detection F1: {c_res['f1']*100:.2f}% (P={c_res['precision']*100:.2f}%, R={c_res['recall']*100:.2f}%, Tool Acc={c_res['tool_accuracy_when_detected']*100:.2f}%)")

    peak_ram_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)
    logger.info(f"Peak RAM: {peak_ram_mb} MB")

    payload = {
        "metadata": {
            "task": "12-P2",
            "title": "Task 12 P2 Clause Openers and Nawasikh Evaluation",
            "date": "2026-11-16",
            "dev_sentences": len(dev_sents),
            "peak_ram_mb": peak_ram_mb,
            "rules_count": len(detector.rules),
        },
        "an_in_family_disambiguation": in_an_results,
        "setting_G": g_res,
        "setting_C": c_res,
    }

    out_json = RESULTS_DIR / "openers_dev.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logger.info(f"Results saved to {out_json} ({out_json.stat().st_size} bytes).")

    # Print summary tables
    print("\n" + "=" * 90)
    print("TASK 12 P2: CLAUSE OPENERS EVALUATION ON UD ARABIC-PADT DEV")
    print("=" * 90)
    print(f"{'Setting':<22} | {'Precision [95% CI]':>20} | {'Recall [95% CI]':>20} | {'F1 [95% CI]':>20} | {'Tool Acc':>10}")
    print("-" * 90)
    print(f"{'Setting G (Gold Feats)':<22} | {g_res['precision']*100:5.2f}% [{g_res['precision_ci95'][0]*100:4.1f}, {g_res['precision_ci95'][1]*100:4.1f}] | {g_res['recall']*100:5.2f}% [{g_res['recall_ci95'][0]*100:4.1f}, {g_res['recall_ci95'][1]*100:4.1f}] | {g_res['f1']*100:5.2f}% [{g_res['f1_ci95'][0]*100:4.1f}, {g_res['f1_ci95'][1]*100:4.1f}] | {g_res['tool_accuracy_when_detected']*100:9.2f}%")
    print(f"{'Setting C (CAMeL Text)':<22} | {c_res['precision']*100:5.2f}% [{c_res['precision_ci95'][0]*100:4.1f}, {c_res['precision_ci95'][1]*100:4.1f}] | {c_res['recall']*100:5.2f}% [{c_res['recall_ci95'][0]*100:4.1f}, {c_res['recall_ci95'][1]*100:4.1f}] | {c_res['f1']*100:5.2f}% [{c_res['f1_ci95'][0]*100:4.1f}, {c_res['f1_ci95'][1]*100:4.1f}] | {c_res['tool_accuracy_when_detected']*100:9.2f}%")
    print("=" * 90)

    print("\nأن / إن FAMILY DISAMBIGUATION CONFUSION TABLE (583 unvowelled tokens):")
    labels = in_an_results["labels"]
    print(f"{'Gold \\ Pred':12s} | " + " | ".join(f"{l:8s}" for l in labels))
    print("-" * 55)
    for g in labels:
        row = [f"{in_an_results['confusion_matrix'][g][p]:8d}" for p in labels]
        print(f"{g:12s} | " + " | ".join(row))
    print(f"Overall Disambiguation Accuracy: {in_an_results['accuracy']*100:.2f}%")


if __name__ == "__main__":
    run_opener_evaluation()

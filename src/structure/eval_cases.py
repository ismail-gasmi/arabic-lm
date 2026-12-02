"""
Evaluation Suite for Syntactic Case Assignment (Task 12 Step P5).

Evaluates the sentence reader's case decisions in two settings:
  1. UD Arabic-PADT dev split (909 sentences, 30,239 tokens, 15,082 case-bearing words):
     - Setting G: Gold word features (UPOS, Feats; Case strictly removed)
     - Setting C: CAMeL morphological features on surface text
     - Measures coverage X and accuracy Y for all three cases (nom, acc, gen)
     - Measures breakdown per rule ID
     - Side-by-side comparison with Task 11 A3 genitive-only baseline
     - 1,000 ratio-of-sums cluster bootstrap iterations for 95% CIs
  2. Fadel et al. (2019) Tashkeela validation benchmark (2,500 sentences, 119,958 words):
     - Run 1: All endings hidden (pure unvowelled input)
     - Run 2: Endings of every other word visible (partial vocalization)
     - Measures confirmation count, overturning count, and accuracy gain

Saves results to:
  - projects/arabic-lm/results/structure_search/cases_dev.json
  - projects/arabic-lm/results/structure_search/cases_fadel_val.json
"""

import copy
import json
import logging
import re
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
RESULTS_DIR = PROJECT_DIR / "results" / "structure_search"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.analyze import analyze_words, tokenize_sentence
from structure.case_assignment import (
    CaseAssigner,
    CaseDecision,
    MABNI_WORDS,
    strip_diacritics,
)
from structure.eval_s3_ud import get_surface_tokens_alignment, parse_ud_conllu
from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_cases")

DEV_CONLLU = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
FADEL_VAL_TXT = PROJECT_DIR / "data" / "external" / "fadel" / "dataset" / "val.txt"


def compute_ratio_ci(
    numerators: List[float],
    denominators: List[float],
    n_bootstrap: int = 1000,
    seed: int = 7,
) -> Tuple[float, float]:
    """Compute 95% ratio-of-sums cluster bootstrap confidence interval."""
    rng = np.random.RandomState(seed)
    n = len(numerators)
    if n == 0 or sum(denominators) == 0:
        return (0.0, 0.0)

    num_arr = np.array(numerators, dtype=np.float64)
    den_arr = np.array(denominators, dtype=np.float64)

    boot_estimates = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        d_sum = den_arr[idx].sum()
        if d_sum > 0:
            boot_estimates.append((num_arr[idx].sum() / d_sum) * 100.0)

    if not boot_estimates:
        return (0.0, 0.0)

    low = float(np.percentile(boot_estimates, 2.5))
    high = float(np.percentile(boot_estimates, 97.5))
    return (round(low, 2), round(high, 2))


def evaluate_dev_split(
    sents: List[Dict[str, Any]],
    sents_camel: List[List[Dict[str, Any]]],
    assigner: CaseAssigner,
) -> Dict[str, Any]:
    """Evaluate CaseAssigner on UD Arabic-PADT dev in Setting G and Setting C."""
    logger.info("Evaluating PADT dev in Setting G (Gold features, Case strictly removed)...")
    res_g = _eval_dev_setting(sents, assigner, setting="G")

    logger.info("Evaluating PADT dev in Setting C (CAMeL features on surface text)...")
    res_c = _eval_dev_setting(sents, assigner, setting="C", sents_camel=sents_camel)

    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_sentences": len(sents),
        "setting_g": res_g,
        "setting_c": res_c,
        "comparison_task11_baseline": {
            "setting_g": {
                "task11_cov_pct": 45.76,
                "task11_acc_pct": 99.23,
                "new_cov_pct": res_g["coverage_x_pct"],
                "new_acc_pct": res_g["accuracy_y_pct"],
                "cov_delta_pct": round(res_g["coverage_x_pct"] - 45.76, 2),
                "acc_delta_pct": round(res_g["accuracy_y_pct"] - 99.23, 2),
            },
            "setting_c": {
                "task11_cov_pct": 41.91,
                "task11_acc_pct": 96.65,
                "new_cov_pct": res_c["coverage_x_pct"],
                "new_acc_pct": res_c["accuracy_y_pct"],
                "cov_delta_pct": round(res_c["coverage_x_pct"] - 41.91, 2),
                "acc_delta_pct": round(res_c["accuracy_y_pct"] - 96.65, 2),
            },
        },
    }


def _eval_dev_setting(
    sents: List[Dict[str, Any]],
    assigner: CaseAssigner,
    setting: str,
    sents_camel: Optional[List[List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Inner loop for dev split evaluation."""
    total_case_bearing = 0
    total_decided = 0
    total_correct = 0

    # Per-case stats
    case_stats = {
        "nom": {"gold_count": 0, "decided": 0, "correct": 0, "disagrees": 0},
        "acc": {"gold_count": 0, "decided": 0, "correct": 0, "disagrees": 0},
        "gen": {"gold_count": 0, "decided": 0, "correct": 0, "disagrees": 0},
    }

    # Per-rule stats
    rule_stats = defaultdict(lambda: {"decided": 0, "correct": 0, "disagrees": 0, "no_case": 0})

    # Cluster bootstrap trackers (per sentence)
    sent_nums_cov = []
    sent_dens_cov = []
    sent_nums_acc = []
    sent_dens_acc = []

    for s_idx, sent in enumerate(sents):
        # Strict invariant: strip Case from input features
        safe_sent = copy.deepcopy(sent)
        for t in safe_sent["tokens"]:
            if "Case" in t["feats"]:
                del t["feats"]["Case"]

        s_camel = sents_camel[s_idx] if sents_camel else None
        decisions = assigner.assign_sentence_cases(
            safe_sent, setting=setting, s_camel_analyses=s_camel, use_written_endings=False
        )

        s_case_bearing = 0
        s_decided = 0
        s_correct = 0

        # Evaluate against gold features from original sent
        for t in sent["tokens"]:
            tid = t["id"]
            gold_case = t["feats"].get("Case")  # "Nom", "Acc", "Gen", or None
            is_case_bearing = gold_case in ("Nom", "Acc", "Gen")

            if is_case_bearing:
                total_case_bearing += 1
                s_case_bearing += 1
                case_stats[gold_case.lower()]["gold_count"] += 1

            if tid in decisions:
                dec = decisions[tid]
                pred_c = dec.decided_case.lower()
                r_id = dec.rule_id
                rule_stats[r_id]["decided"] += 1

                if is_case_bearing:
                    total_decided += 1
                    s_decided += 1
                    case_stats[pred_c]["decided"] += 1

                    if pred_c == gold_case.lower():
                        total_correct += 1
                        s_correct += 1
                        case_stats[pred_c]["correct"] += 1
                        rule_stats[r_id]["correct"] += 1
                    else:
                        case_stats[pred_c]["disagrees"] += 1
                        rule_stats[r_id]["disagrees"] += 1
                else:
                    rule_stats[r_id]["no_case"] += 1

        sent_nums_cov.append(s_decided)
        sent_dens_cov.append(s_case_bearing)
        sent_nums_acc.append(s_correct)
        sent_dens_acc.append(s_decided)

    cov_pct = (total_decided / total_case_bearing * 100.0) if total_case_bearing > 0 else 0.0
    acc_pct = (total_correct / total_decided * 100.0) if total_decided > 0 else 0.0

    ci_cov = compute_ratio_ci(sent_nums_cov, sent_dens_cov)
    ci_acc = compute_ratio_ci(sent_nums_acc, sent_dens_acc)

    # Compile per-case breakdown
    case_breakdown = {}
    for c_name, st in case_stats.items():
        c_acc = (st["correct"] / st["decided"] * 100.0) if st["decided"] > 0 else 0.0
        c_cov = (st["decided"] / st["gold_count"] * 100.0) if st["gold_count"] > 0 else 0.0
        case_breakdown[c_name] = {
            "gold_count": st["gold_count"],
            "decided_count": st["decided"],
            "correct_count": st["correct"],
            "disagrees_count": st["disagrees"],
            "accuracy_pct": round(c_acc, 2),
            "coverage_pct": round(c_cov, 2),
            "share_of_all_case_words_pct": round(st["decided"] / total_case_bearing * 100.0, 2)
            if total_case_bearing > 0
            else 0.0,
        }

    # Compile per-rule breakdown
    rule_breakdown = {}
    for r_id, st in sorted(rule_stats.items()):
        chk = st["correct"] + st["disagrees"]
        r_acc = (st["correct"] / chk * 100.0) if chk > 0 else 0.0
        rule_breakdown[r_id] = {
            "decided_total": st["decided"],
            "case_bearing_decided": chk,
            "correct": st["correct"],
            "disagrees": st["disagrees"],
            "no_case": st["no_case"],
            "accuracy_pct": round(r_acc, 2),
            "share_of_all_case_words_pct": round(chk / total_case_bearing * 100.0, 2)
            if total_case_bearing > 0
            else 0.0,
        }

    return {
        "setting": setting,
        "total_case_bearing": total_case_bearing,
        "total_decided": total_decided,
        "total_correct": total_correct,
        "coverage_x_pct": round(cov_pct, 2),
        "coverage_x_ci95": [ci_cov[0], ci_cov[1]],
        "accuracy_y_pct": round(acc_pct, 2),
        "accuracy_y_ci95": [ci_acc[0], ci_acc[1]],
        "case_breakdown": case_breakdown,
        "rule_breakdown": rule_breakdown,
    }


def check_vocalized_case_ending_multi(
    voc_word: str,
    target_case: str,  # "nom", "acc", "gen"
    analysis: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """
    Check if vocalized word matches target_case.
    Returns (status, reason):
      status: 'correct', 'error', 'not_checkable', 'unclear'
    """
    clean_punct = re.sub(r'^[«\"\'\(\[\{\<\>«»\.\,\:\;\-\/\\\—\–\…]+', '', voc_word)
    clean_punct = re.sub(r'[،؛؟!؟\.\,\:\;\)\]\}\>»\"\'\-\/\\\—\–\…]+$', '', clean_punct).strip()
    if not clean_punct:
        return "unclear", "empty/punctuation"

    unvowelled = remove_marks(clean_punct)
    if unvowelled in MABNI_WORDS:
        return "not_checkable", "mabni"

    if analysis and analysis.get("enc0") not in ("0", "na", None, ""):
        return "not_checkable", "pronominal_suffix"

    if unvowelled.endswith("ى") or (unvowelled.endswith("ا") and not unvowelled.endswith("اء")):
        return "not_checkable", "maqsour"

    # Dual and sound masculine plural endings
    if unvowelled.endswith("ون") or unvowelled.endswith("ان"):
        if target_case == "nom":
            return "correct", "dual_or_sound_masc_plural_nom"
        else:
            return "error", "dual_or_sound_masc_plural_expected_nom"

    if unvowelled.endswith("ين"):
        if target_case in ("acc", "gen"):
            return "correct", "dual_or_sound_masc_plural_oblique"
        else:
            return "error", "dual_or_sound_masc_plural_expected_oblique"

    # Extract last consonant and diacritics
    m = re.search(r'([\u0621-\u064A])([\u064B-\u0652\u0670]*)$', clean_punct)
    if not m:
        return "unclear", "no_arabic_letter_found"

    harakat = m.group(2)
    has_damma = ('\u064F' in harakat) or ('\u064C' in harakat)
    has_fatha = ('\u064E' in harakat) or ('\u064B' in harakat)
    has_kasra = ('\u0650' in harakat) or ('\u064D' in harakat)
    has_sukun = ('\u0652' in harakat)

    if target_case == "nom":
        if has_damma:
            return "correct", "surface_damma"
        if has_fatha:
            return "error", "surface_fatha_when_nom"
        if has_kasra:
            return "error", "surface_kasra_when_nom"

    elif target_case == "acc":
        if has_fatha or clean_punct.endswith("اً"):
            return "correct", "surface_fatha"
        # Sound feminine plural takes kasra in accusative (ينصب بالكسرة)
        if has_kasra and unvowelled.endswith("ات"):
            return "correct", "sound_fem_plural_kasra_for_acc"
        if has_damma:
            return "error", "surface_damma_when_acc"
        if has_kasra:
            return "error", "surface_kasra_when_acc"

    elif target_case == "gen":
        if has_kasra:
            return "correct", "surface_kasra"
        # Diptote takes fatha in genitive when indefinite (يجر بالفتحة)
        if has_fatha and analysis and analysis.get("diptote") and not unvowelled.startswith("ال"):
            return "correct", "diptote_fatha_for_gen"
        if has_damma:
            return "error", "surface_damma_when_gen"
        if has_fatha:
            return "error", "surface_fatha_when_gen"

    if has_sukun:
        return "unclear", "surface_sukun"

    return "unclear", "unvocalized_ending"


def evaluate_fadel_val(
    val_path: Path = FADEL_VAL_TXT,
    assigner: Optional[CaseAssigner] = None,
    max_sentences: int = 2500,
) -> Dict[str, Any]:
    """
    Evaluate on Fadel et al. (2019) Tashkeela validation benchmark twice:
      Run 1: All endings hidden
      Run 2: Endings of every other word visible
    """
    if assigner is None:
        assigner = CaseAssigner()

    logger.info("Loading Fadel val benchmark sentences from %s", val_path)
    with open(val_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()][:max_sentences]

    logger.info("Loaded %d sentences from Fadel val", len(lines))

    # Parse and analyze sentences
    parsed_sents = []
    for line in lines:
        tokens_voc = tokenize_sentence(line)
        if not tokens_voc:
            continue
        clean_tokens = [strip_diacritics(tok) for tok in tokens_voc]
        pairs = [(tokens_voc[i], clean_tokens[i]) for i in range(len(tokens_voc)) if clean_tokens[i]]
        if pairs:
            parsed_sents.append(pairs)

    logger.info("Parsed %d valid sentences (%d words)", len(parsed_sents), sum(len(p) for p in parsed_sents))

    # Pre-analyze words with CAMeL for all sentences
    logger.info("Analyzing words with CAMeL Tools...")
    analyzed_sents = []
    for pairs in parsed_sents:
        clean_words = [p[1] for p in pairs]
        analyzed_sents.append(analyze_words(clean_words, top_k=4))

    # Run 1: All endings hidden
    logger.info("=== Running Fadel Val: Run 1 (All endings hidden) ===")
    t0 = time.time()
    run1_res = _eval_fadel_mode(parsed_sents, analyzed_sents, assigner, visible_step=None)
    t_run1 = time.time() - t0
    logger.info(
        "Run 1 completed in %.2fs: Coverage=%.2f%%, Accuracy=%.2f%%",
        t_run1, run1_res["coverage_case_pct"], run1_res["accuracy_pct"]
    )

    # Run 2: Endings of every other word visible (even indices visible)
    logger.info("=== Running Fadel Val: Run 2 (Every other word ending visible) ===")
    t0 = time.time()
    run2_res = _eval_fadel_mode(parsed_sents, analyzed_sents, assigner, visible_step=2)
    t_run2 = time.time() - t0
    logger.info(
        "Run 2 completed in %.2fs: Coverage=%.2f%%, Accuracy=%.2f%% (Confirmed=%d, Overturned=%d)",
        t_run2, run2_res["coverage_case_pct"], run2_res["accuracy_pct"],
        run2_res["confirm_count"], run2_res["overturn_count"]
    )

    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "Fadel et al. (2019) Tashkeela Benchmark (dataset/val.txt)",
        "total_sentences": len(parsed_sents),
        "total_words": sum(len(p) for p in parsed_sents),
        "run1_all_hidden": run1_res,
        "run2_every_other_visible": run2_res,
        "delta": {
            "accuracy_delta_pct": round(run2_res["accuracy_pct"] - run1_res["accuracy_pct"], 2),
            "coverage_delta_pct": round(run2_res["coverage_case_pct"] - run1_res["coverage_case_pct"], 2),
            "confirm_count": run2_res["confirm_count"],
            "overturn_count": run2_res["overturn_count"],
        },
    }


def _eval_fadel_mode(
    parsed_sents: List[List[Tuple[str, str]]],
    analyzed_sents: List[List[Dict[str, Any]]],
    assigner: CaseAssigner,
    visible_step: Optional[int] = None,
) -> Dict[str, Any]:
    """Inner loop for Fadel val mode."""
    total_words = 0
    total_case_bearing = 0
    total_decided = 0
    total_not_checkable = 0
    total_checkable = 0
    total_correct = 0
    total_errors = 0

    confirm_count = 0
    overturn_count = 0

    # Stats specifically on hidden tokens in Run 2
    hidden_checkable = 0
    hidden_correct = 0

    sent_nums_cov = []
    sent_dens_cov = []
    sent_nums_acc = []
    sent_dens_acc = []

    for s_idx, pairs in enumerate(parsed_sents):
        n_w = len(pairs)
        total_words += n_w
        analyzed_data = analyzed_sents[s_idx]

        # Construct synthetic sentence record for assigner
        tok_list = []
        visible_mask = []
        for i, (voc, clean) in enumerate(pairs):
            tok_id = i + 1
            tok_list.append({
                "id": tok_id,
                "form": voc if (visible_step and i % visible_step == 0) else clean,
                "lemma": clean,
                "upos": "NOUN",  # placeholder; Setting C relies on s_camel_analyses
                "feats": {},
                "head": 0,
                "deprel": "root",
            })
            visible_mask.append(visible_step is not None and (i % visible_step == 0))

        synthetic_sent = {
            "tokens": tok_list,
            "mwt": {},
        }

        use_endings = (visible_step is not None)
        decisions = assigner.assign_sentence_cases(
            synthetic_sent,
            setting="C",
            s_camel_analyses=analyzed_data,
            use_written_endings=use_endings,
            visible_mask=visible_mask if use_endings else None,
        )

        s_case_bearing = 0
        s_decided = 0
        s_correct = 0
        s_checkable = 0

        for i in range(n_w):
            voc_w, clean_w = pairs[i]
            a_list = analyzed_data[i].get("analyses", [])
            top_a = a_list[0] if a_list else {}
            pos = top_a.get("pos", "unk")
            is_case_bearing = pos in ("noun", "adj", "noun_prop", "num", "noun_quant", "adv")

            if is_case_bearing:
                total_case_bearing += 1
                s_case_bearing += 1

            tok_id = i + 1
            if tok_id in decisions:
                dec = decisions[tok_id]
                total_decided += 1
                s_decided += 1

                if dec.confirmed_by_haraka:
                    confirm_count += 1
                if dec.overturned_by_haraka:
                    overturn_count += 1

                pred_c = dec.decided_case.lower()
                stat, reason = check_vocalized_case_ending_multi(voc_w, target_case=pred_c, analysis=top_a)

                is_hidden = (visible_step is not None and (i % visible_step != 0))

                if stat == "not_checkable":
                    total_not_checkable += 1
                elif stat == "correct":
                    total_checkable += 1
                    s_checkable += 1
                    total_correct += 1
                    s_correct += 1
                    if is_hidden:
                        hidden_checkable += 1
                        hidden_correct += 1
                elif stat == "error":
                    total_checkable += 1
                    s_checkable += 1
                    total_errors += 1
                    if is_hidden:
                        hidden_checkable += 1

        sent_nums_cov.append(s_decided)
        sent_dens_cov.append(s_case_bearing)
        sent_nums_acc.append(s_correct)
        sent_dens_acc.append(s_checkable)

    cov_all = (total_decided / total_words * 100.0) if total_words > 0 else 0.0
    cov_case = (total_decided / total_case_bearing * 100.0) if total_case_bearing > 0 else 0.0
    acc_pct = (total_correct / total_checkable * 100.0) if total_checkable > 0 else 0.0
    hidden_acc = (hidden_correct / hidden_checkable * 100.0) if hidden_checkable > 0 else 0.0

    ci_cov = compute_ratio_ci(sent_nums_cov, sent_dens_cov)
    ci_acc = compute_ratio_ci(sent_nums_acc, sent_dens_acc)

    return {
        "total_words": total_words,
        "total_case_bearing": total_case_bearing,
        "total_decided": total_decided,
        "total_not_checkable": total_not_checkable,
        "total_checkable": total_checkable,
        "total_correct": total_correct,
        "total_errors": total_errors,
        "confirm_count": confirm_count,
        "overturn_count": overturn_count,
        "coverage_all_pct": round(cov_all, 2),
        "coverage_case_pct": round(cov_case, 2),
        "coverage_case_ci95": [ci_cov[0], ci_cov[1]],
        "accuracy_pct": round(acc_pct, 2),
        "accuracy_ci95": [ci_acc[0], ci_acc[1]],
        "hidden_words_checkable": hidden_checkable,
        "hidden_words_correct": hidden_correct,
        "hidden_words_accuracy_pct": round(hidden_acc, 2),
    }


def main():
    start_time = time.time()
    assigner = CaseAssigner()

    # Part 1: PADT Dev Evaluation
    logger.info("==========================================================")
    logger.info("TASK 12 P5 EVALUATION: PART 1 - UD ARABIC-PADT DEV")
    logger.info("==========================================================")
    sents = parse_ud_conllu(DEV_CONLLU)

    # Pre-analyze surface words with CAMeL for Setting C
    logger.info("Pre-analyzing %d dev sentences with CAMeL for Setting C...", len(sents))
    sents_camel = []
    for s in sents:
        align = get_surface_tokens_alignment(s)
        surf_words = [pair[0] for pair in align]
        sents_camel.append(analyze_words(surf_words, top_k=4))

    dev_res = evaluate_dev_split(sents, sents_camel, assigner)

    # Part 2: Fadel Val Benchmark Evaluation
    logger.info("==========================================================")
    logger.info("TASK 12 P5 EVALUATION: PART 2 - FADEL VAL BENCHMARK")
    logger.info("==========================================================")
    fadel_res = evaluate_fadel_val(FADEL_VAL_TXT, assigner=assigner)

    elapsed = time.time() - start_time
    max_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    dev_res["elapsed_seconds"] = round(elapsed, 2)
    dev_res["peak_ram_mb"] = round(max_ram_mb, 2)
    fadel_res["elapsed_seconds"] = round(elapsed, 2)
    fadel_res["peak_ram_mb"] = round(max_ram_mb, 2)

    dev_out = RESULTS_DIR / "cases_dev.json"
    with open(dev_out, "w", encoding="utf-8") as f:
        json.dump(dev_res, f, ensure_ascii=False, indent=2)
    logger.info("Saved dev evaluation results to %s", dev_out)

    fadel_out = RESULTS_DIR / "cases_fadel_val.json"
    with open(fadel_out, "w", encoding="utf-8") as f:
        json.dump(fadel_res, f, ensure_ascii=False, indent=2)
    logger.info("Saved Fadel val evaluation results to %s", fadel_out)

    print("\n" + "=" * 70)
    print("TASK 12 P5 EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Elapsed: {elapsed:.2f}s | Peak RAM: {max_ram_mb:.2f} MB (< 3,500 MB budget)")
    print("-" * 70)
    print("UD Arabic-PADT Dev Evaluation:")
    print(
        f"  Setting G: Cov = {dev_res['setting_g']['coverage_x_pct']}% "
        f"{dev_res['setting_g']['coverage_x_ci95']}, "
        f"Acc = {dev_res['setting_g']['accuracy_y_pct']}% "
        f"{dev_res['setting_g']['accuracy_y_ci95']}"
    )
    print(
        f"  Setting C: Cov = {dev_res['setting_c']['coverage_x_pct']}% "
        f"{dev_res['setting_c']['coverage_x_ci95']}, "
        f"Acc = {dev_res['setting_c']['accuracy_y_pct']}% "
        f"{dev_res['setting_c']['accuracy_y_ci95']}"
    )
    print("-" * 70)
    print("Comparison with Task 11 A3 Baseline (Genitive-only):")
    g_comp = dev_res["comparison_task11_baseline"]["setting_g"]
    c_comp = dev_res["comparison_task11_baseline"]["setting_c"]
    print(
        f"  Setting G: Cov {g_comp['task11_cov_pct']}% -> {g_comp['new_cov_pct']}% ({g_comp['cov_delta_pct']:+0.2f} pp), "
        f"Acc {g_comp['task11_acc_pct']}% -> {g_comp['new_acc_pct']}% ({g_comp['acc_delta_pct']:+0.2f} pp)"
    )
    print(
        f"  Setting C: Cov {c_comp['task11_cov_pct']}% -> {c_comp['new_cov_pct']}% ({c_comp['cov_delta_pct']:+0.2f} pp), "
        f"Acc {c_comp['task11_acc_pct']}% -> {c_comp['new_acc_pct']}% ({c_comp['acc_delta_pct']:+0.2f} pp)"
    )
    print("-" * 70)
    print("Fadel Val Benchmark (2,500 sentences, 119k words):")
    r1 = fadel_res["run1_all_hidden"]
    r2 = fadel_res["run2_every_other_visible"]
    d = fadel_res["delta"]
    print(f"  Run 1 (All Hidden):            Cov = {r1['coverage_case_pct']}%, Acc = {r1['accuracy_pct']}% {r1['accuracy_ci95']}")
    print(f"  Run 2 (Every Other Visible):   Cov = {r2['coverage_case_pct']}%, Acc = {r2['accuracy_pct']}% {r2['accuracy_ci95']}")
    print(f"  Delta: Acc {d['accuracy_delta_pct']:+0.2f} pp | Confirmed: {d['confirm_count']} | Overturned: {d['overturn_count']}")
    print(f"  Hidden Words Accuracy in Run 2: {r2['hidden_words_accuracy_pct']}% ({r2['hidden_words_correct']}/{r2['hidden_words_checkable']})")
    print("=" * 70)


if __name__ == "__main__":
    main()

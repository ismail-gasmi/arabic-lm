"""
Task 10 Step E3: Tashkīl ↔ Role Information Analysis.

Computes:
  1. Information theory in bits on PADT gold (train + dev: 254,120 words):
     - H(role), H(role | case), H(case), H(case | role)
     - I(role; case) and % uncertainty removed in both directions
     - P(role | case) table for nom, acc, gen
  2. Upper-bound classifiers on dev (Setting G):
     - Role prediction with gold case added to best feature set (W5)
     - Case prediction with gold role added to best feature set (W5)
     - 95% bootstrap confidence intervals over sentences (1,000 resamples, seed 7)
  3. Consistency table on Fadel val text (2,500 real vocalized sentences):
     - Breakdown of words ending in damma, fatha, kasra family marks
       against Task 09 + E4 rule assignments

Output:
  - projects/arabic-lm/results/structure_search/e3_tashkeel_role.json
"""

import json
import logging
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.analyze import analyze_words
from structure.clauses import ClauseSplitter
from structure.eval_e2_decision_layers import (
    compute_sentence_bootstrap_accuracy_ci,
    evaluate_feature_set,
    prepare_setting_g_dataset,
)
from structure.eval_s3_ud import parse_ud_conllu
from structure.segmenter import StructureSegmenter, strip_diacritics
from structure.ud_roles import ROLE_LABELS, extract_token_roles

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_e3_tashkeel_role")

RESULTS_DIR = PROJECT_DIR / "results" / "structure_search"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Arabic diacritics
DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670\u0640]")

DAMMA_MARKS = {"ُ", "ٌ"}  # u064F, u064C
FATHA_MARKS = {"َ", "ً"}  # u064E, u064B
KASRA_MARKS = {"ِ", "ٍ"}  # u0650, u064D


def compute_entropy_stats(
    sentences: List[Dict[str, Any]],
    case_bearing_only: bool = False,
) -> Dict[str, Any]:
    """Compute empirical entropy in bits and conditional probabilities."""
    role_counts: Dict[str, int] = {}
    case_counts: Dict[str, int] = {}
    joint_counts: Dict[Tuple[str, str], int] = {}
    total = 0

    for s in sentences:
        roles_dict = extract_token_roles(s)
        for t in s["tokens"]:
            c = t["feats"].get("Case", "none").lower()
            if case_bearing_only and c not in ("nom", "acc", "gen"):
                continue

            r = roles_dict[t["id"]]["role"]
            role_counts[r] = role_counts.get(r, 0) + 1
            case_counts[c] = case_counts.get(c, 0) + 1
            joint_counts[(r, c)] = joint_counts.get((r, c), 0) + 1
            total += 1

    # Marginals
    h_role = -sum((cnt / total) * math.log2(cnt / total) for cnt in role_counts.values())
    h_case = -sum((cnt / total) * math.log2(cnt / total) for cnt in case_counts.values())

    # Conditionals
    h_role_given_case = 0.0
    for c, c_cnt in case_counts.items():
        p_c = c_cnt / total
        for r in role_counts:
            j_cnt = joint_counts.get((r, c), 0)
            if j_cnt > 0:
                p_r_given_c = j_cnt / c_cnt
                h_role_given_case -= p_c * p_r_given_c * math.log2(p_r_given_c)

    h_case_given_role = 0.0
    for r, r_cnt in role_counts.items():
        p_r = r_cnt / total
        for c in case_counts:
            j_cnt = joint_counts.get((r, c), 0)
            if j_cnt > 0:
                p_c_given_r = j_cnt / r_cnt
                h_case_given_role -= p_r * p_c_given_r * math.log2(p_c_given_r)

    mi = h_role - h_role_given_case
    pct_role_removed = (mi / h_role * 100.0) if h_role > 0 else 0.0
    pct_case_removed = (mi / h_case * 100.0) if h_case > 0 else 0.0

    # Conditional probability table: P(role | case) for nom, acc, gen
    p_role_given_case_table: Dict[str, Dict[str, float]] = {}
    for r in ROLE_LABELS:
        p_role_given_case_table[r] = {}
        for c in ["nom", "acc", "gen"]:
            c_cnt = case_counts.get(c, 0)
            j_cnt = joint_counts.get((r, c), 0)
            p_val = (j_cnt / c_cnt) if c_cnt > 0 else 0.0
            p_role_given_case_table[r][c] = round(p_val * 100.0, 2)

    return {
        "total_tokens": total,
        "H_role_bits": round(h_role, 4),
        "H_role_given_case_bits": round(h_role_given_case, 4),
        "H_case_bits": round(h_case, 4),
        "H_case_given_role_bits": round(h_case_given_role, 4),
        "mutual_information_bits": round(mi, 4),
        "uncertainty_role_removed_by_case_pct": round(pct_role_removed, 2),
        "uncertainty_case_removed_by_role_pct": round(pct_case_removed, 2),
        "P_role_given_case_table": p_role_given_case_table,
    }


def evaluate_upper_bounds(
    train_sents: List[Dict[str, Any]],
    dev_sents: List[Dict[str, Any]],
    segmenter: StructureSegmenter,
    splitter: ClauseSplitter,
) -> Dict[str, Any]:
    """
    Rerun E2's best feature set (W5 in Setting G) with upper bound features:
      - Role target with gold Case added as feature
      - Case target with gold Role added as feature
    """
    logger.info("Preparing Setting G for upper-bound classifiers...")
    train_X, train_y_c, train_y_r, _, _ = prepare_setting_g_dataset(train_sents, segmenter, splitter)
    dev_X, dev_y_c, dev_y_r, dev_sent_idx, _ = prepare_setting_g_dataset(dev_sents, segmenter, splitter)

    n_dev_sents = len(dev_sents)

    # 1. Baseline W5 (without upper bound feature)
    logger.info("Fitting baseline W5 models...")
    train_f_w5 = [row["W5"] for row in train_X]
    dev_f_w5 = [row["W5"] for row in dev_X]

    base_case_res = evaluate_feature_set(train_f_w5, train_y_c, dev_f_w5, dev_y_c, dev_sent_idx, n_dev_sents)
    base_role_res = evaluate_feature_set(train_f_w5, train_y_r, dev_f_w5, dev_y_r, dev_sent_idx, n_dev_sents)

    # 2. Role Target with Gold Case added
    logger.info("Fitting Role Upper-Bound model (W5 + gold Case)...")
    t0 = time.time()
    train_f_role_ub = [dict(row["W5"], gold_case=train_y_c[i]) for i, row in enumerate(train_X)]
    dev_f_role_ub = [dict(row["W5"], gold_case=dev_y_c[i]) for i, row in enumerate(dev_X)]

    role_ub_res = evaluate_feature_set(train_f_role_ub, train_y_r, dev_f_role_ub, dev_y_r, dev_sent_idx, n_dev_sents)
    logger.info(f"Role Upper-Bound: {role_ub_res['accuracy']}% (took {time.time() - t0:.2f}s)")

    # 3. Case Target with Gold Role added
    logger.info("Fitting Case Upper-Bound model (W5 + gold Role)...")
    t0 = time.time()
    train_f_case_ub = [dict(row["W5"], gold_role=train_y_r[i]) for i, row in enumerate(train_X)]
    dev_f_case_ub = [dict(row["W5"], gold_role=dev_y_r[i]) for i, row in enumerate(dev_X)]

    case_ub_res = evaluate_feature_set(train_f_case_ub, train_y_c, dev_f_case_ub, dev_y_c, dev_sent_idx, n_dev_sents)
    logger.info(f"Case Upper-Bound: {case_ub_res['accuracy']}% (took {time.time() - t0:.2f}s)")

    # Per-role breakdown for Role Upper-Bound model
    preds_arr = np.array(role_ub_res["preds"])
    gold_arr = np.array(dev_y_r)
    per_role_ub = {}
    for r in ROLE_LABELS:
        mask = (gold_arr == r)
        cnt = int(np.sum(mask))
        acc = round(float(np.sum(preds_arr[mask] == r) / cnt * 100.0), 2) if cnt > 0 else 0.0
        per_role_ub[r] = {"count": cnt, "accuracy": acc}

    return {
        "role_baseline_w5": {
            "accuracy": base_role_res["accuracy"],
            "ci95": base_role_res["ci95"],
        },
        "role_upper_bound_w5_plus_gold_case": {
            "accuracy": role_ub_res["accuracy"],
            "ci95": role_ub_res["ci95"],
            "gain_over_baseline_pp": round(role_ub_res["accuracy"] - base_role_res["accuracy"], 2),
            "per_role_accuracy": per_role_ub,
        },
        "case_baseline_w5": {
            "accuracy": base_case_res["accuracy"],
            "ci95": base_case_res["ci95"],
        },
        "case_upper_bound_w5_plus_gold_role": {
            "accuracy": case_ub_res["accuracy"],
            "ci95": case_ub_res["ci95"],
            "gain_over_baseline_pp": round(case_ub_res["accuracy"] - base_case_res["accuracy"], 2),
        },
    }


def evaluate_fadel_val_consistency(
    val_path: Path,
    segmenter: StructureSegmenter,
    splitter: ClauseSplitter,
    max_sentences: int = 2500,
) -> Dict[str, Any]:
    """
    On Fadel validation sentences (real vocalized text):
    Extract words ending in damma/fatha/kasra mark family,
    and cross-tabulate against Task 09 + E4 rule assignments.
    """
    logger.info(f"Evaluating Fadel validation consistency on {val_path}...")
    t0 = time.time()

    with open(val_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()][:max_sentences]

    # Matrix: Mark Family -> Rule Category -> count
    categories = [
        "jar_genitive",      # jar segment member
        "idafa_genitive",    # idafa segment member
        "naat_genitive",     # naat segment member
        "zarf_idafa",        # zarf annexation
        "clausal_predicate", # main verb of clause
        "clausal_connector", # connector opening a clause
        "undecided_by_rules",# outside rule coverage
    ]

    mark_families = ["damma_family", "fatha_family", "kasra_family", "other_or_none"]
    matrix: Dict[str, Dict[str, int]] = {
        m: {cat: 0 for cat in categories} for m in mark_families
    }

    total_words = 0

    for sent_idx, line in enumerate(lines):
        voc_words = line.split()
        clean_words = [DIACRITICS_RE.sub("", w) for w in voc_words]
        valid_pairs = [(v, c) for v, c in zip(voc_words, clean_words) if c]
        if not valid_pairs:
            continue

        sent_voc = [p[0] for p in valid_pairs]
        sent_clean = [p[1] for p in valid_pairs]

        # Analyze clean text
        analyzed_data = analyze_words(sent_clean, top_k=1)
        seg_res = segmenter.segment_sentence(analyzed_data)
        word_records = seg_res["words"]

        cl_res = splitter.split_sentences_into_clauses(analyzed_data)
        cl_boundaries = set(cl_res["boundaries"])

        for i, (v_word, c_word) in enumerate(valid_pairs):
            total_words += 1

            # Identify ending mark by scanning backwards
            last_mark = None
            clean_p = v_word.rstrip(".,;:!?،()\"'[]-—/")
            for ch in reversed(clean_p):
                if ch in (DAMMA_MARKS | FATHA_MARKS | KASRA_MARKS | {"\u0652"}):
                    last_mark = ch
                    break
                elif ch not in ("\u0651", "\u0640"):
                    break

            if last_mark in DAMMA_MARKS:
                m_fam = "damma_family"
            elif last_mark in FATHA_MARKS:
                m_fam = "fatha_family"
            elif last_mark in KASRA_MARKS:
                m_fam = "kasra_family"
            else:
                m_fam = "other_or_none"

            # Determine rule assignment
            w_rec = word_records[i]
            r_ids = w_rec.get("rule_ids", [])
            r_cat = "undecided_by_rules"

            if r_ids:
                rid = r_ids[0]
                if rid.startswith("jar_"):
                    r_cat = "jar_genitive"
                elif rid.startswith("zarf_"):
                    r_cat = "zarf_idafa"
                elif "idafa" in rid:
                    r_cat = "idafa_genitive"
                elif "naat" in rid:
                    r_cat = "naat_genitive"
            elif i in cl_boundaries and i > 0:
                top_a = analyzed_data[i]["analyses"][0] if analyzed_data[i].get("analyses") else {}
                pos = top_a.get("pos", "")
                if pos in ("conj", "sconj") or top_a.get("prc1") in ("wa_conj", "fa_conj"):
                    r_cat = "clausal_connector"
                elif pos == "verb":
                    r_cat = "clausal_predicate"
            elif analyzed_data[i]["analyses"] and analyzed_data[i]["analyses"][0].get("pos") == "verb":
                r_cat = "clausal_predicate"

            matrix[m_fam][r_cat] += 1

    elapsed = time.time() - t0
    logger.info(f"Fadel consistency evaluated in {elapsed:.2f}s ({total_words} words).")

    # Compute percentages per mark family
    matrix_pct: Dict[str, Dict[str, float]] = {}
    family_totals: Dict[str, int] = {}

    for m_fam, row in matrix.items():
        row_tot = sum(row.values())
        family_totals[m_fam] = row_tot
        matrix_pct[m_fam] = {
            cat: round((cnt / row_tot * 100.0), 2) if row_tot > 0 else 0.0
            for cat, cnt in row.items()
        }

    return {
        "n_sentences": len(lines),
        "total_words_evaluated": total_words,
        "mark_family_totals": family_totals,
        "consistency_matrix_counts": matrix,
        "consistency_matrix_percentages": matrix_pct,
    }


def run_e3_evaluation():
    logger.info("=== Task 10 Step E3: Tashkīl ↔ Role Information Analysis ===")

    train_path = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-train.conllu"
    dev_path = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
    fadel_val_path = PROJECT_DIR / "data" / "external" / "fadel" / "dataset" / "val.txt"

    assert train_path.exists(), f"Train file not found: {train_path}"
    assert dev_path.exists(), f"Dev file not found: {dev_path}"
    assert fadel_val_path.exists(), f"Fadel val file not found: {fadel_val_path}"

    train_sents = parse_ud_conllu(train_path)
    dev_sents = parse_ud_conllu(dev_path)
    all_sents = train_sents + dev_sents

    segmenter = StructureSegmenter()
    splitter = ClauseSplitter()

    # 1. Information-Theoretic Entropy
    logger.info("Computing empirical entropy on PADT gold (train+dev)...")
    entropy_all = compute_entropy_stats(all_sents, case_bearing_only=False)
    entropy_case_bearing = compute_entropy_stats(all_sents, case_bearing_only=True)

    # 2. Upper-Bound Classifiers
    logger.info("Evaluating upper-bound classifiers on dev...")
    upper_bounds = evaluate_upper_bounds(train_sents, dev_sents, segmenter, splitter)

    # 3. Fadel Validation Consistency Table
    logger.info("Evaluating Fadel validation consistency matrix...")
    fadel_consistency = evaluate_fadel_val_consistency(fadel_val_path, segmenter, splitter)

    # Plain summary line
    # "knowing the case ending removes X% of the uncertainty about the role, and the reverse Y%."
    pct_x = entropy_all["uncertainty_role_removed_by_case_pct"]
    pct_y = entropy_all["uncertainty_case_removed_by_role_pct"]
    summary_line = f"Knowing the case ending removes {pct_x:.2f}% of the uncertainty about the role, and the reverse removes {pct_y:.2f}%."

    payload = {
        "metadata": {
            "task": "10-E3",
            "title": "Tashkīl ↔ Role Information Analysis",
            "date": "2026-11-13",
            "ud_padt_tokens_evaluated": entropy_all["total_tokens"],
            "fadel_val_words_evaluated": fadel_consistency["total_words_evaluated"],
            "test_split_touched": False,
            "bootstrap_resamples": 1000,
            "bootstrap_seed": 7,
        },
        "summary_verdict": summary_line,
        "entropy_all_tokens": entropy_all,
        "entropy_case_bearing_tokens": entropy_case_bearing,
        "upper_bound_classifiers": upper_bounds,
        "fadel_val_consistency": fadel_consistency,
    }

    out_json = RESULTS_DIR / "e3_tashkeel_role.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logger.info(f"Results saved to {out_json} ({out_json.stat().st_size} bytes).")

    # Print summary tables
    print("\n" + "=" * 85)
    print("E3 TASHKĪL ↔ ROLE ENTROPY TABLE (UD Arabic-PADT Gold: 254,120 words)")
    print("=" * 85)
    print(f"H(role)         = {entropy_all['H_role_bits']:.4f} bits")
    print(f"H(role | case)  = {entropy_all['H_role_given_case_bits']:.4f} bits")
    print(f"H(case)         = {entropy_all['H_case_bits']:.4f} bits")
    print(f"H(case | role)  = {entropy_all['H_case_given_role_bits']:.4f} bits")
    print(f"Mutual Info I   = {entropy_all['mutual_information_bits']:.4f} bits")
    print("-" * 85)
    print(f"Plain Line: {summary_line}")
    print("=" * 85)

    print("\nConditional Probability Table P(role | case):")
    print(f"{'Role':<15} | {'P(role | nom)':>15} | {'P(role | acc)':>15} | {'P(role | gen)':>15}")
    print("-" * 65)
    t_prob = entropy_all["P_role_given_case_table"]
    for r in ROLE_LABELS:
        print(f"{r:<15} | {t_prob[r]['nom']:14.2f}% | {t_prob[r]['acc']:14.2f}% | {t_prob[r]['gen']:14.2f}%")

    print("\n" + "=" * 85)
    print("UPPER-BOUND ACCURACIES (Setting G on Dev: 30,239 words)")
    print("=" * 85)
    r_base = upper_bounds["role_baseline_w5"]
    r_ub = upper_bounds["role_upper_bound_w5_plus_gold_case"]
    c_base = upper_bounds["case_baseline_w5"]
    c_ub = upper_bounds["case_upper_bound_w5_plus_gold_role"]

    print(f"Role Baseline (W5 alone)            : {r_base['accuracy']:.2f}% [{r_base['ci95'][0]:.1f}, {r_base['ci95'][1]:.1f}]")
    print(f"Role Upper Bound (W5 + Gold Case)   : {r_ub['accuracy']:.2f}% [{r_ub['ci95'][0]:.1f}, {r_ub['ci95'][1]:.1f}]  (+{r_ub['gain_over_baseline_pp']:.2f} pp)")
    print("-" * 85)
    print(f"Case Baseline (W5 alone)            : {c_base['accuracy']:.2f}% [{c_base['ci95'][0]:.1f}, {c_base['ci95'][1]:.1f}]")
    print(f"Case Upper Bound (W5 + Gold Role)   : {c_ub['accuracy']:.2f}% [{c_ub['ci95'][0]:.1f}, {c_ub['ci95'][1]:.1f}]  (+{c_ub['gain_over_baseline_pp']:.2f} pp)")
    print("=" * 85)

    print("\nFadel Validation Consistency Table (Mark Family vs Task 09 + E4 Rules):")
    pct_mat = fadel_consistency["consistency_matrix_percentages"]
    tot_mat = fadel_consistency["mark_family_totals"]
    print(f"{'Mark Family':<18} | {'Total Words':>11} | {'Jar Gen':>9} | {'Idafa Gen':>9} | {'Naat Gen':>9} | {'Predicate':>9} | {'Undecided':>9}")
    print("-" * 85)
    for m in ["kasra_family", "damma_family", "fatha_family"]:
        row = pct_mat[m]
        tot = tot_mat[m]
        print(f"{m:<18} | {tot:>11} | {row['jar_genitive']:8.1f}% | {row['idafa_genitive']:8.1f}% | {row['naat_genitive']:8.1f}% | {row['clausal_predicate']:8.1f}% | {row['undecided_by_rules']:8.1f}%")


if __name__ == "__main__":
    run_e3_evaluation()

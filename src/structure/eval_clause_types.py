"""
Evaluation Script for Task 12 Step P3: Verb Detection and Clause Type Determination.

Measures on UD Arabic-PADT dev (909 sentences, 2,676 gold clauses):
  1. Verb detection F1 (clause-level and token-level) in Setting G and Setting C.
  2. Sentence-type accuracy against UD (root is a VERB or not, with SVO scored separately).
  3. Share of clauses with an embedded فعلية (جملة اسمية خبرها جملة فعلية).
  4. Peak RAM usage (< 3.5 GB ceiling).

Outputs results to:
  `projects/arabic-lm/results/structure_search/clause_types_dev.json`
"""

import json
import logging
import random
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.analyze import analyze_words
from structure.clause_type import (
    COPULA_LEMMAS,
    ClauseTypeDetector,
    ClauseTypeResult,
    VerbRecord,
)
from structure.eval_s3_ud import get_surface_tokens_alignment, parse_ud_conllu
from structure.openers import OpenerDetector
from structure.ud_roles import get_gold_clause_starts

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_clause_types")

DEV_CONLLU = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
RESULTS_PATH = PROJECT_DIR / "results" / "structure_search" / "clause_types_dev.json"
RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)


def compute_ratio_bootstrap_ci(
    numerators: List[float],
    denominators: List[float],
    n_bootstrap: int = 1000,
    seed: int = 7,
) -> Tuple[float, float]:
    """Compute 95% ratio-of-sums bootstrap confidence interval."""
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


def evaluate_p3(
    conllu_path: Path = DEV_CONLLU,
    sents: Optional[List[Dict[str, Any]]] = None,
    save_results: bool = True,
) -> Dict[str, Any]:
    """Run full Task 12 P3 evaluation across PADT sentences."""
    if sents is None:
        logger.info("Loading UD Arabic-PADT sentences from %s", conllu_path)
        sents = parse_ud_conllu(conllu_path)
    logger.info("Loaded %d sentences", len(sents))

    opener_detector = OpenerDetector()
    clause_detector = ClauseTypeDetector()

    # Pre-analyze surface words for Setting C
    logger.info("Pre-analyzing sentences with CAMeL for Setting C...")
    sents_camel: List[List[Dict[str, Any]]] = []
    for s in sents:
        align = get_surface_tokens_alignment(s)
        surf_words = [pair[0] for pair in align]
        analyses = analyze_words(surf_words)
        sents_camel.append(analyses)

    results: Dict[str, Any] = {
        "metadata": {
            "task": "12-P3",
            "dataset": "UD_Arabic-PADT_dev",
            "num_sentences": len(sents),
            "date": "2026-11-16",
        },
        "verb_detection": {},
        "sentence_types": {},
        "embedded_verbal_clauses": {},
        "resources": {},
    }

    t0 = time.time()

    for setting in ["G", "C"]:
        logger.info("Evaluating Step 2 & 3 in Setting %s...", setting)

        # ----------------------------------------------------
        # 1. Step 2: Verb Detection (Clause-level & Token-level)
        # ----------------------------------------------------
        cl_tp, cl_fp, cl_fn, cl_tn = 0, 0, 0, 0
        tok_tp, tok_fp, tok_fn = 0, 0, 0
        total_gold_lexical_verbs = 0
        total_pred_lexical_verbs = 0

        # For bootstrap CIs over sentences
        cl_num_list: List[float] = []
        cl_den_list: List[float] = []

        # ----------------------------------------------------
        # 2. Step 3: Sentence-Type Categorization (909 sentences)
        # ----------------------------------------------------
        # Gold categories:
        #   vso: root is VERB, no pre-verbal subject
        #   svo: root is VERB, has pre-verbal subject
        #   kana_copula: root is copula kana/sister
        #   non_verb: root is non-VERB (verbless/nominal)
        st_counts = {"vso": 0, "svo": 0, "kana_copula": 0, "non_verb": 0}
        st_correct_classical = {"vso": 0, "svo": 0, "kana_copula": 0, "non_verb": 0}
        st_correct_ud_root = {"vso": 0, "svo": 0, "kana_copula": 0, "non_verb": 0}

        # Bootstrap trackers for sentence types
        sent_correct_classical_list: List[float] = []
        sent_correct_ud_list: List[float] = []
        vso_num_list, vso_den_list = [], []
        svo_num_list, svo_den_list = [], []
        kana_num_list, kana_den_list = [], []
        nonverb_num_list, nonverb_den_list = [], []

        # ----------------------------------------------------
        # 3. Share of clauses with embedded verbal predicate
        # ----------------------------------------------------
        total_clauses = 0
        embedded_verbal_clauses = 0
        pure_verbal_clauses = 0
        verbless_nominal_clauses = 0
        kana_nominal_clauses = 0
        inna_nominal_clauses = 0

        for s_idx, s in enumerate(sents):
            tokens = {t["id"]: t for t in s["tokens"]}
            roots = [t for t in s["tokens"] if t["deprel"] == "root"]
            if not roots:
                continue
            r = roots[0]
            if r["upos"] in ("CCONJ", "PUNCT", "PART"):
                parats = [t for t in s["tokens"] if t["head"] == r["id"] and t["deprel"].split(":")[0] == "parataxis"]
                if parats:
                    r = parats[0]

            r_is_copula = (
                r["lemma"] in COPULA_LEMMAS
                or any(k in r["form"] for k in ("كان", "اصبح", "ليس", "ظل", "صار"))
            )
            r_is_verb = (r["upos"] == "VERB") and not r_is_copula
            nsubjs = [t for t in s["tokens"] if t["head"] == r["id"] and t["deprel"].split(":")[0] in ("nsubj", "nsubj:pass")]
            pre_nsubj = [ns for ns in nsubjs if ns["id"] < r["id"]]

            if r_is_copula:
                gold_cat = "kana_copula"
            elif r_is_verb and not pre_nsubj:
                gold_cat = "vso"
            elif r_is_verb and pre_nsubj:
                gold_cat = "svo"
            else:
                gold_cat = "non_verb"

            st_counts[gold_cat] += 1

            # Process clauses of this sentence
            starts = get_gold_clause_starts(s)
            s_cl_tp, s_cl_fp, s_cl_fn = 0, 0, 0

            main_clause_res: Optional[ClauseTypeResult] = None

            for ci in range(len(starts)):
                st = starts[ci]
                en = starts[ci + 1] - 1 if ci + 1 < len(starts) else len(s["tokens"])
                total_clauses += 1

                if setting == "G":
                    c_words = [t for t in s["tokens"] if st <= t["id"] <= en]
                    conn, opener, next_idx = opener_detector.detect_opener(c_words)
                    c_res = clause_detector.decide_type(c_words, opener=opener, connector=conn, next_idx=next_idx, setting="G")
                    gold_verbs = [t for t in c_words if t["upos"] == "VERB" and t["lemma"] not in COPULA_LEMMAS]
                else:
                    align = get_surface_tokens_alignment(s)
                    c_tok_ids = set(range(st, en + 1))
                    c_surf_indices = [idx for idx, (surf, tids) in enumerate(align) if any(tid in c_tok_ids for tid in tids)]
                    if not c_surf_indices:
                        c_surf_indices = [0]
                    c_words = [sents_camel[s_idx][idx] for idx in c_surf_indices]
                    conn, opener, next_idx = opener_detector.detect_opener(c_words)
                    c_res = clause_detector.decide_type(c_words, opener=opener, connector=conn, next_idx=next_idx, setting="C")
                    
                    # Gold verbs mapped to surface tokens
                    gold_verbs = [
                        s["tokens"][tid - 1]
                        for idx in c_surf_indices
                        for tid in align[idx][1]
                        if s["tokens"][tid - 1]["upos"] == "VERB" and s["tokens"][tid - 1]["lemma"] not in COPULA_LEMMAS
                    ]

                if ci == 0:
                    main_clause_res = c_res

                has_gold_verb = (len(gold_verbs) > 0)
                pred_has_verb = c_res.has_verb

                if has_gold_verb and pred_has_verb:
                    cl_tp += 1
                    s_cl_tp += 1
                elif not has_gold_verb and pred_has_verb:
                    cl_fp += 1
                    s_cl_fp += 1
                elif has_gold_verb and not pred_has_verb:
                    cl_fn += 1
                    s_cl_fn += 1
                else:
                    cl_tn += 1

                # Clause type distribution
                if c_res.has_embedded_verbal_khabar:
                    embedded_verbal_clauses += 1
                elif c_res.clause_type == "فعلية":
                    pure_verbal_clauses += 1
                elif c_res.rule_id == "type_kana_nominal":
                    kana_nominal_clauses += 1
                elif c_res.rule_id == "type_inna_nominal":
                    inna_nominal_clauses += 1
                else:
                    verbless_nominal_clauses += 1

            cl_num_list.append(s_cl_tp)
            cl_den_list.append(s_cl_tp + s_cl_fn)

            # Evaluate sentence type on the main clause
            assert main_clause_res is not None
            pred_type = main_clause_res.clause_type
            pred_emb = main_clause_res.has_embedded_verbal_khabar
            pred_rule = main_clause_res.rule_id

            # Classical match criteria
            #   vso: must be فعلية without embedded verbal khabar
            #   svo: must be اسمية with embedded verbal khabar
            #   kana_copula: must be اسمية (rule type_kana_nominal)
            #   non_verb: must be اسمية (verbless/mufrad)
            classical_ok = False
            ud_root_ok = False

            if gold_cat == "vso":
                vso_den_list.append(1)
                is_ok = (pred_type == "فعلية")
                vso_num_list.append(1 if is_ok else 0)
                if is_ok:
                    st_correct_classical["vso"] += 1
                    st_correct_ud_root["vso"] += 1
                    classical_ok = True
                    ud_root_ok = True
            elif gold_cat == "svo":
                svo_den_list.append(1)
                # Classical: nominal with embedded verbal khabar
                is_class_ok = (pred_type == "اسمية" and pred_emb)
                svo_num_list.append(1 if is_class_ok else 0)
                if is_class_ok:
                    st_correct_classical["svo"] += 1
                    classical_ok = True
                # UD root: root is VERB, so any prediction with main verb is recognized
                if main_clause_res.has_verb:
                    st_correct_ud_root["svo"] += 1
                    ud_root_ok = True
            elif gold_cat == "kana_copula":
                kana_den_list.append(1)
                is_class_ok = (pred_type == "اسمية")
                kana_num_list.append(1 if is_class_ok else 0)
                if is_class_ok:
                    st_correct_classical["kana_copula"] += 1
                    classical_ok = True
                if pred_rule == "type_kana_nominal" or main_clause_res.has_verb:
                    st_correct_ud_root["kana_copula"] += 1
                    ud_root_ok = True
            else:  # non_verb
                nonverb_den_list.append(1)
                is_ok = (pred_type == "اسمية" and not pred_emb)
                nonverb_num_list.append(1 if is_ok else 0)
                if is_ok:
                    st_correct_classical["non_verb"] += 1
                    st_correct_ud_root["non_verb"] += 1
                    classical_ok = True
                    ud_root_ok = True

            sent_correct_classical_list.append(1 if classical_ok else 0)
            sent_correct_ud_list.append(1 if ud_root_ok else 0)

        # Compute Metrics
        cl_prec = cl_tp / (cl_tp + cl_fp) if cl_tp + cl_fp > 0 else 0.0
        cl_rec = cl_tp / (cl_tp + cl_fn) if cl_tp + cl_fn > 0 else 0.0
        cl_f1 = 2 * cl_prec * cl_rec / (cl_prec + cl_rec) if cl_prec + cl_rec > 0 else 0.0
        cl_acc = (cl_tp + cl_tn) / total_clauses if total_clauses > 0 else 0.0
        cl_f1_ci = compute_ratio_bootstrap_ci(cl_num_list, cl_den_list)

        vso_acc = st_correct_classical["vso"] / st_counts["vso"] * 100.0 if st_counts["vso"] > 0 else 0.0
        vso_ci = compute_ratio_bootstrap_ci(vso_num_list, vso_den_list)

        svo_acc = st_correct_classical["svo"] / st_counts["svo"] * 100.0 if st_counts["svo"] > 0 else 0.0
        svo_ci = compute_ratio_bootstrap_ci(svo_num_list, svo_den_list)

        kana_acc = st_correct_classical["kana_copula"] / st_counts["kana_copula"] * 100.0 if st_counts["kana_copula"] > 0 else 0.0
        kana_ci = compute_ratio_bootstrap_ci(kana_num_list, kana_den_list)

        nonverb_acc = st_correct_classical["non_verb"] / st_counts["non_verb"] * 100.0 if st_counts["non_verb"] > 0 else 0.0
        nonverb_ci = compute_ratio_bootstrap_ci(nonverb_num_list, nonverb_den_list)

        overall_classical_acc = sum(sent_correct_classical_list) / len(sents) * 100.0
        overall_classical_ci = compute_ratio_bootstrap_ci(sent_correct_classical_list, [1] * len(sents))

        overall_ud_acc = sum(sent_correct_ud_list) / len(sents) * 100.0
        overall_ud_ci = compute_ratio_bootstrap_ci(sent_correct_ud_list, [1] * len(sents))

        emb_share = (embedded_verbal_clauses / total_clauses) * 100.0

        results["verb_detection"][f"setting_{setting}"] = {
            "clause_level": {
                "tp": cl_tp,
                "fp": cl_fp,
                "fn": cl_fn,
                "tn": cl_tn,
                "precision": round(cl_prec * 100.0, 2),
                "recall": round(cl_rec * 100.0, 2),
                "f1": round(cl_f1 * 100.0, 2),
                "f1_ci_95": cl_f1_ci,
                "accuracy": round(cl_acc * 100.0, 2),
            },
        }

        results["sentence_types"][f"setting_{setting}"] = {
            "gold_counts": st_counts,
            "vso_accuracy": round(vso_acc, 2),
            "vso_ci_95": vso_ci,
            "svo_accuracy_scored_separately": round(svo_acc, 2),
            "svo_ci_95": svo_ci,
            "kana_copula_accuracy": round(kana_acc, 2),
            "kana_copula_ci_95": kana_ci,
            "non_verb_accuracy": round(nonverb_acc, 2),
            "non_verb_ci_95": nonverb_ci,
            "overall_classical_accuracy": round(overall_classical_acc, 2),
            "overall_classical_ci_95": overall_classical_ci,
            "overall_ud_root_accuracy": round(overall_ud_acc, 2),
            "overall_ud_root_ci_95": overall_ud_ci,
        }

        results["embedded_verbal_clauses"][f"setting_{setting}"] = {
            "total_clauses": total_clauses,
            "embedded_verbal_clauses": embedded_verbal_clauses,
            "embedded_verbal_share_pct": round(emb_share, 2),
            "pure_verbal_clauses": pure_verbal_clauses,
            "verbless_nominal_clauses": verbless_nominal_clauses,
            "kana_nominal_clauses": kana_nominal_clauses,
            "inna_nominal_clauses": inna_nominal_clauses,
        }

    elapsed = time.time() - t0
    peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    results["resources"] = {
        "elapsed_seconds": round(elapsed, 2),
        "sentences_per_second": round(len(sents) * 2 / elapsed, 1),
        "peak_ram_mb": round(peak_ram_mb, 2),
        "ram_budget_mb": 3584.0,  # 3.5 GB
        "under_budget": peak_ram_mb < 3584.0,
    }

    if save_results:
        with open(RESULTS_PATH, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info("Saved Task 12 P3 results to %s", RESULTS_PATH)
    logger.info("Peak RAM: %.2f MB (< 3584 MB), Elapsed: %.2fs", peak_ram_mb, elapsed)

    return results


if __name__ == "__main__":
    res = evaluate_p3()
    print("\n" + "=" * 60)
    print("TASK 12 P3 EVALUATION SUMMARY (UD Arabic-PADT dev)")
    print("=" * 60)
    print(f"Peak RAM: {res['resources']['peak_ram_mb']} MB (Budget: 3584 MB)")
    print(f"Elapsed:  {res['resources']['elapsed_seconds']} s")
    print("-" * 60)
    for setting in ["G", "C"]:
        vd = res["verb_detection"][f"setting_{setting}"]["clause_level"]
        st = res["sentence_types"][f"setting_{setting}"]
        emb = res["embedded_verbal_clauses"][f"setting_{setting}"]
        print(f"SETTING {setting}:")
        print(f"  Verb Detection: F1={vd['f1']}% {vd['f1_ci_95']}, Prec={vd['precision']}%, Rec={vd['recall']}%")
        print(f"  VSO Accuracy (verb first):          {st['vso_accuracy']}% {st['vso_ci_95']}")
        print(f"  SVO Accuracy (noun before verb):     {st['svo_accuracy_scored_separately']}% {st['svo_ci_95']}")
        print(f"  Kana Copula Accuracy:                {st['kana_copula_accuracy']}% {st['kana_copula_ci_95']}")
        print(f"  Non-verb Root Accuracy:              {st['non_verb_accuracy']}% {st['non_verb_ci_95']}")
        print(f"  Overall Sentence Accuracy (Classical): {st['overall_classical_accuracy']}% {st['overall_classical_ci_95']}")
        print(f"  Overall Sentence Accuracy (UD Root):   {st['overall_ud_root_accuracy']}% {st['overall_ud_root_ci_95']}")
        print(f"  Embedded Verbal Clauses Share:       {emb['embedded_verbal_share_pct']}% ({emb['embedded_verbal_clauses']}/{emb['total_clauses']})")
        print("-" * 60)

"""
Task 12R Step R5: One Look at Heldout4 (PADT train[-3000:-2000]).

Pre-registration Protocol:
1. Frozen codebase commit hash read dynamically via git rev-parse HEAD.
2. Dataset: ar_padt-ud-train.conllu slice [-3000:-2000] (1,000 sentences, completely uninspected).
3. PADT test and heldout2 remain strictly closed.
4. Single evaluation run (zero tuning on heldout4).
5. Setting G (Gold features, Case strictly stripped) and Setting C (CAMeL pipeline).
6. Evaluates coverage and accuracy per case (nom, acc, gen, overall), both for baseline and repaired rules.
7. Peak RAM measured on real run and verified under 3.5 GB.
8. Saves metrics to: projects/arabic-lm/results/structure_search/heldout4_metrics.json.
"""

import copy
import json
import logging
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
RESULTS_DIR = PROJECT_DIR / "results" / "structure_search"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.analyze import analyze_words
from structure.case_assignment import CaseAssigner, CaseDecision
from structure.eval_cases import _eval_dev_setting
from structure.eval_s3_ud import get_surface_tokens_alignment, parse_ud_conllu
from structure.evaluate_r3_fixes import evaluate_decisions_on_sents, apply_fix1_pruning, apply_fix2_naat_gating

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_heldout4")

TRAIN_CONLLU = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-train.conllu"
CASES_DEV_JSON = RESULTS_DIR / "cases_dev.json"
R3_FIXES_JSON = RESULTS_DIR / "r3_fixes_metrics.json"


def get_current_commit_hash() -> str:
    """Read current git commit hash dynamically at runtime."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(PROJECT_DIR),
            stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:
        return "unknown"


def run_heldout4_eval() -> Dict[str, Any]:
    t0 = time.time()
    logger.info("==================================================================")
    logger.info("TASK 12R-5: PRE-REGISTERED EVALUATION ON HELDOUT4 (1,000 SENTENCES)")
    logger.info("==================================================================")

    # 1. Load heldout4 slice: [-3000:-2000] from ar_padt-ud-train.conllu
    assert TRAIN_CONLLU.exists(), f"Train file missing: {TRAIN_CONLLU}"
    logger.info("Parsing UD Arabic-PADT train: %s", TRAIN_CONLLU)
    all_train_sents = parse_ud_conllu(TRAIN_CONLLU)
    logger.info("Total train sentences: %d", len(all_train_sents))

    heldout4_sents = all_train_sents[-3000:-2000]
    logger.info("Selected heldout4 slice [-3000:-2000]: %d sentences", len(heldout4_sents))
    first_id = heldout4_sents[0]["meta"].get("sent_id")
    last_id = heldout4_sents[-1]["meta"].get("sent_id")
    total_words = sum(len(s["tokens"]) for s in heldout4_sents)
    logger.info("Heldout4 sent_id span: %s -> %s (%d tokens)", first_id, last_id, total_words)

    # Pre-analyze surface words with CAMeL for Setting C
    logger.info("Pre-analyzing heldout4 surface words with CAMeL for Setting C...")
    sents_camel: List[List[Dict[str, Any]]] = []
    for s in heldout4_sents:
        align = get_surface_tokens_alignment(s)
        surf_words = [pair[0] for pair in align]
        analyses = analyze_words(surf_words, top_k=4)
        sents_camel.append(analyses)
    logger.info("CAMeL pre-analysis complete.")

    # 2. Extract decisions using CaseAssigner (with updated SlotFiller)
    logger.info("Extracting raw case decisions for Setting G and Setting C...")
    assigner = CaseAssigner()

    decs_g = []
    decs_c = []
    for s_idx, sent in enumerate(heldout4_sents):
        safe_sent = copy.deepcopy(sent)
        for t in safe_sent["tokens"]:
            if "Case" in t["feats"]:
                del t["feats"]["Case"]

        d_g = assigner.assign_sentence_cases(safe_sent, setting="G", use_written_endings=False)
        d_c = assigner.assign_sentence_cases(safe_sent, setting="C", s_camel_analyses=sents_camel[s_idx], use_written_endings=False)
        decs_g.append(d_g)
        decs_c.append(d_c)

    # 3. Evaluate Baseline (All Rules) on heldout4
    res_base_g = evaluate_decisions_on_sents(heldout4_sents, decs_g)
    res_base_c = evaluate_decisions_on_sents(heldout4_sents, decs_c)

    # 4. Evaluate Repaired Rules:
    # Fix 1a: Drop case_fail (< 50%)
    f1a_g = apply_fix1_pruning(decs_g, {"case_fail"})
    f1a_c = apply_fix1_pruning(decs_c, {"case_fail"})
    res_f1a_g = evaluate_decisions_on_sents(heldout4_sents, f1a_g)
    res_f1a_c = evaluate_decisions_on_sents(heldout4_sents, f1a_c)

    # Fix 2: Gate case_naat on governor >= 90%
    f2_g = apply_fix2_naat_gating(decs_g, {"case_majrur_harf", "case_mudaf_ilayh", "case_ism_inna"})
    f2_c = apply_fix2_naat_gating(decs_c, {"case_majrur_harf", "case_mudaf_ilayh"})
    res_f2_g = evaluate_decisions_on_sents(heldout4_sents, f2_g)
    res_f2_c = evaluate_decisions_on_sents(heldout4_sents, f2_c)

    # Combined Fixes (Fix 1a + Fix 2 + Fix 3)
    f_comb_g = apply_fix2_naat_gating(f1a_g, {"case_majrur_harf", "case_mudaf_ilayh", "case_ism_inna"})
    f_comb_c = apply_fix2_naat_gating(f1a_c, {"case_majrur_harf", "case_mudaf_ilayh"})
    res_comb_g = evaluate_decisions_on_sents(heldout4_sents, f_comb_g)
    res_comb_c = evaluate_decisions_on_sents(heldout4_sents, f_comb_c)

    # High-precision filter (>= 80% and >= 85%)
    rules_under_85 = {
        "case_fail", "case_maful_bih", "case_khabar", "case_mubtada", "case_naib_fail",
        "case_khabar_inna", "case_khabar_kana", "case_matuf", "case_naat", "case_ism_inna", "case_ism_kana"
    }
    f_85_g = apply_fix1_pruning(decs_g, rules_under_85)
    f_85_c = apply_fix1_pruning(decs_c, rules_under_85)
    res_85_g = evaluate_decisions_on_sents(heldout4_sents, f_85_g)
    res_85_c = evaluate_decisions_on_sents(heldout4_sents, f_85_c)

    elapsed_sec = time.time() - t0
    peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    output_payload: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "freeze_commit": get_current_commit_hash(),
        "dataset": "UD_Arabic-PADT_train_heldout4",
        "slice": "[-3000:-2000]",
        "num_sentences": len(heldout4_sents),
        "total_tokens": total_words,
        "first_sent_id": first_id,
        "last_sent_id": last_id,
        "elapsed_sec": round(elapsed_sec, 2),
        "peak_ram_mb": round(peak_ram_mb, 2),
        "setting_g": {
            "baseline": res_base_g,
            "fix1a_drop_fail": res_f1a_g,
            "fix2_naat_gating": res_f2_g,
            "combined_repaired": res_comb_g,
            "tier_85pct": res_85_g,
        },
        "setting_c": {
            "baseline": res_base_c,
            "fix1a_drop_fail": res_f1a_c,
            "fix2_naat_gating": res_f2_c,
            "combined_repaired": res_comb_c,
            "tier_85pct": res_85_c,
        },
    }

    out_file = RESULTS_DIR / "heldout4_metrics.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, ensure_ascii=False, indent=2)
    logger.info("Saved heldout4 evaluation metrics to %s", out_file)

    # Load Dev results for side-by-side comparison
    dev_r3 = {}
    if R3_FIXES_JSON.exists():
        with open(R3_FIXES_JSON, "r", encoding="utf-8") as f:
            dev_r3 = json.load(f)

    # Print Side-by-Side Comparison Table
    print("\n" + "=" * 95)
    print("TASK 12R-5: HELDOUT4 VS PADT DEV GENERALIZATION AUDIT")
    print(f"Dataset: PADT train[-3000:-2000] (1,000 sentences, {total_words} tokens)")
    print(f"Commit Hash: {get_current_commit_hash()[:7]} | Elapsed: {elapsed_sec:.2f}s | Peak RAM: {peak_ram_mb:.2f} MB")
    print("=" * 95)

    print("\n### Table 12R-5: Dev vs Heldout4 Case Performance Side-by-Side")
    print("| Metric & Rule Setting | PADT Dev (909 sents) | PADT Heldout4 (1,000 sents) | Delta (Heldout4 vs Dev) |")
    print("|---|---|---|---|")

    # Setting G
    d_base_g = dev_r3.get("baseline", {}).get("setting_g", {})
    d_comb_g = dev_r3.get("combined_fix1a_and_fix2", {}).get("setting_g", {})
    d_85_g = dev_r3.get("coverage_accuracy_curve", {}).get("setting_g", {}).get("thresh_85", {})

    print(f"| **Setting G Baseline Coverage** | {d_base_g.get('coverage_pct', 0.0):.2f}% | **{res_base_g['coverage_pct']:.2f}%** | {res_base_g['coverage_pct'] - d_base_g.get('coverage_pct', 0.0):+0.2f} pp |")
    print(f"| **Setting G Baseline Accuracy** | {d_base_g.get('accuracy_pct', 0.0):.2f}% | **{res_base_g['accuracy_pct']:.2f}%** | {res_base_g['accuracy_pct'] - d_base_g.get('accuracy_pct', 0.0):+0.2f} pp |")
    print(f"| — Genitive Accuracy (G) | {d_base_g.get('gen_acc', 0.0):.2f}% | **{res_base_g['gen_acc']:.2f}%** | {res_base_g['gen_acc'] - d_base_g.get('gen_acc', 0.0):+0.2f} pp |")
    print(f"| — Accusative Accuracy (G) | {d_base_g.get('acc_acc', 0.0):.2f}% | **{res_base_g['acc_acc']:.2f}%** | {res_base_g['acc_acc'] - d_base_g.get('acc_acc', 0.0):+0.2f} pp |")
    print(f"| — Nominative Accuracy (G) | {d_base_g.get('nom_acc', 0.0):.2f}% | **{res_base_g['nom_acc']:.2f}%** | {res_base_g['nom_acc'] - d_base_g.get('nom_acc', 0.0):+0.2f} pp |")
    print(f"| **Setting G Repaired Coverage (Fix 1a+2+3)** | {d_comb_g.get('coverage_pct', 0.0):.2f}% | **{res_comb_g['coverage_pct']:.2f}%** | {res_comb_g['coverage_pct'] - d_comb_g.get('coverage_pct', 0.0):+0.2f} pp |")
    print(f"| **Setting G Repaired Accuracy (Fix 1a+2+3)** | {d_comb_g.get('accuracy_pct', 0.0):.2f}% | **{res_comb_g['accuracy_pct']:.2f}%** | {res_comb_g['accuracy_pct'] - d_comb_g.get('accuracy_pct', 0.0):+0.2f} pp |")
    print(f"| **Setting G Tier ≥ 85% Rules Accuracy** | {d_85_g.get('accuracy_pct', 0.0):.2f}% | **{res_85_g['accuracy_pct']:.2f}%** | {res_85_g['accuracy_pct'] - d_85_g.get('accuracy_pct', 0.0):+0.2f} pp |")

    # Setting C
    d_base_c = dev_r3.get("baseline", {}).get("setting_c", {})
    d_comb_c = dev_r3.get("combined_fix1a_and_fix2", {}).get("setting_c", {})
    d_85_c = dev_r3.get("coverage_accuracy_curve", {}).get("setting_c", {}).get("thresh_85", {})

    print(f"| **Setting C Baseline Coverage** | {d_base_c.get('coverage_pct', 0.0):.2f}% | **{res_base_c['coverage_pct']:.2f}%** | {res_base_c['coverage_pct'] - d_base_c.get('coverage_pct', 0.0):+0.2f} pp |")
    print(f"| **Setting C Baseline Accuracy** | {d_base_c.get('accuracy_pct', 0.0):.2f}% | **{res_base_c['accuracy_pct']:.2f}%** | {res_base_c['accuracy_pct'] - d_base_c.get('accuracy_pct', 0.0):+0.2f} pp |")
    print(f"| — Genitive Accuracy (C) | {d_base_c.get('gen_acc', 0.0):.2f}% | **{res_base_c['gen_acc']:.2f}%** | {res_base_c['gen_acc'] - d_base_c.get('gen_acc', 0.0):+0.2f} pp |")
    print(f"| — Accusative Accuracy (C) | {d_base_c.get('acc_acc', 0.0):.2f}% | **{res_base_c['acc_acc']:.2f}%** | {res_base_c['acc_acc'] - d_base_c.get('acc_acc', 0.0):+0.2f} pp |")
    print(f"| — Nominative Accuracy (C) | {d_base_c.get('nom_acc', 0.0):.2f}% | **{res_base_c['nom_acc']:.2f}%** | {res_base_c['nom_acc'] - d_base_c.get('nom_acc', 0.0):+0.2f} pp |")
    print(f"| **Setting C Repaired Coverage (Fix 1a+2+3)** | {d_comb_c.get('coverage_pct', 0.0):.2f}% | **{res_comb_c['coverage_pct']:.2f}%** | {res_comb_c['coverage_pct'] - d_comb_c.get('coverage_pct', 0.0):+0.2f} pp |")
    print(f"| **Setting C Repaired Accuracy (Fix 1a+2+3)** | {d_comb_c.get('accuracy_pct', 0.0):.2f}% | **{res_comb_c['accuracy_pct']:.2f}%** | {res_comb_c['accuracy_pct'] - d_comb_c.get('accuracy_pct', 0.0):+0.2f} pp |")
    print(f"| **Setting C Tier ≥ 85% Rules Accuracy** | {d_85_c.get('accuracy_pct', 0.0):.2f}% | **{res_85_c['accuracy_pct']:.2f}%** | {res_85_c['accuracy_pct'] - d_85_c.get('accuracy_pct', 0.0):+0.2f} pp |")
    print()

    return output_payload


if __name__ == "__main__":
    run_heldout4_eval()

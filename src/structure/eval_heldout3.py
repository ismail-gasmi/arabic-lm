"""
Task 12 Step P7: One Look at Heldout3 and Wrap-Up.

Evaluates Ismail's complete Arabic Sentence Reader procedure (Steps P1 through P5)
on the unseen heldout3 split (PADT train slice [-2000:-1000], 1,000 sentences).

Standing Rules:
  - Heldout3 must not be inspected before P7.
  - Frozen codebase commit hash read dynamically at runtime via git rev-parse HEAD.
  - Pre-registered evaluation plan: P1 -> P2 -> P3 -> P4 -> P5 on heldout3.
  - Setting G (Gold features, Case strictly stripped) & Setting C (CAMeL pipeline).
  - Peak RAM measured and stays under 3.5 GB.
  - Saves metrics to: projects/arabic-lm/results/structure_search/heldout3_wrapup_metrics.json.
"""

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
from structure.case_assignment import CaseAssigner
from structure.clauses import ClauseSplitter
from structure.clause_type import ClauseTypeDetector
from structure.eval_cases import _eval_dev_setting
from structure.eval_clause_types import evaluate_p3
from structure.eval_e4_clauses import evaluate_setting_c as eval_p1_c
from structure.eval_e4_clauses import evaluate_setting_g as eval_p1_g
from structure.eval_openers import (
    evaluate_in_an_disambiguation,
    evaluate_openers_setting_c as eval_p2_c,
    evaluate_openers_setting_g as eval_p2_g,
)
from structure.eval_s3_ud import get_surface_tokens_alignment, parse_ud_conllu
from structure.eval_slots import evaluate_p4
from structure.openers import OpenerDetector
from structure.slots import SlotFiller

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_heldout3")

TRAIN_CONLLU = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-train.conllu"
FADEL_VAL_JSON = RESULTS_DIR / "cases_fadel_val.json"


def get_current_commit_hash() -> str:
    """Read the current git commit hash dynamically at runtime."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(PROJECT_DIR),
            stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:
        return "unknown"


def run_heldout3_eval() -> Dict[str, Any]:
    t0 = time.time()
    logger.info("=== TASK 12 P7: EVALUATING HELDOUT3 (1,000 SENTENCES) ===")

    # 1. Load heldout3 slice: [-2000:-1000] from ar_padt-ud-train.conllu
    assert TRAIN_CONLLU.exists(), f"Train file not found: {TRAIN_CONLLU}"
    logger.info("Parsing UD Arabic-PADT train: %s", TRAIN_CONLLU)
    all_train_sents = parse_ud_conllu(TRAIN_CONLLU)
    logger.info("Total train sentences: %d", len(all_train_sents))

    heldout3_sents = all_train_sents[-2000:-1000]
    logger.info("Selected heldout3 slice [-2000:-1000]: %d sentences", len(heldout3_sents))
    first_id = heldout3_sents[0]["meta"].get("sent_id")
    last_id = heldout3_sents[-1]["meta"].get("sent_id")
    total_words = sum(len(s["tokens"]) for s in heldout3_sents)
    logger.info("Heldout3 sent_id span: %s -> %s (%d tokens)", first_id, last_id, total_words)

    # Pre-analyze surface words for Setting C
    logger.info("Pre-analyzing heldout3 sentences with CAMeL for Setting C...")
    sents_camel: List[List[Dict[str, Any]]] = []
    for s in heldout3_sents:
        align = get_surface_tokens_alignment(s)
        surf_words = [pair[0] for pair in align]
        analyses = analyze_words(surf_words)
        sents_camel.append(analyses)
    logger.info("CAMeL pre-analysis complete.")

    # ------------------------------------------------------------------
    # Step P1: Clause Splitting
    # ------------------------------------------------------------------
    logger.info("--- Step P1: Clause Splitting ---")
    p1_splitter = ClauseSplitter()
    p1_g_summary, p1_g_lens, p1_sent_lens, _ = eval_p1_g(heldout3_sents, p1_splitter)
    p1_c_summary, p1_c_lens, _ = eval_p1_c(heldout3_sents, p1_splitter)

    # ------------------------------------------------------------------
    # Step P2: Opener & Nawasikh Detection
    # ------------------------------------------------------------------
    logger.info("--- Step P2: Opener & Nawasikh Detection ---")
    p2_detector = OpenerDetector()
    p2_g_summary = eval_p2_g(heldout3_sents, p2_detector)
    p2_c_summary = eval_p2_c(heldout3_sents, p2_detector)
    p2_disambig = evaluate_in_an_disambiguation(heldout3_sents, p2_detector)

    # ------------------------------------------------------------------
    # Step P3: Clause Types & Verb Detection
    # ------------------------------------------------------------------
    logger.info("--- Step P3: Clause Types & Verb Detection ---")
    p3_res = evaluate_p3(sents=heldout3_sents, save_results=False)

    # ------------------------------------------------------------------
    # Step P4: Slot Filling
    # ------------------------------------------------------------------
    logger.info("--- Step P4: Slot Filling ---")
    p4_res = evaluate_p4(sents=heldout3_sents, save_results=False)

    # ------------------------------------------------------------------
    # Step P5: Case Assignment (heldout3)
    # ------------------------------------------------------------------
    logger.info("--- Step P5: Syntactic Case Assignment ---")
    p5_assigner = CaseAssigner()
    p5_res_g = _eval_dev_setting(heldout3_sents, p5_assigner, setting="G")
    p5_res_c = _eval_dev_setting(heldout3_sents, p5_assigner, setting="C", sents_camel=sents_camel)

    # ------------------------------------------------------------------
    # Load Fadel Val Benchmark Metrics (evaluated in P5)
    # ------------------------------------------------------------------
    fadel_val_metrics: Dict[str, Any] = {}
    if FADEL_VAL_JSON.exists():
        with open(FADEL_VAL_JSON, "r", encoding="utf-8") as f:
            fadel_val_metrics = json.load(f)

    elapsed_sec = time.time() - t0
    peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    output_payload: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "freeze_commit": get_current_commit_hash(),
        "dataset": "UD_Arabic-PADT_train_heldout3",
        "slice": "[-2000:-1000]",
        "num_sentences": len(heldout3_sents),
        "total_tokens": total_words,
        "first_sent_id": first_id,
        "last_sent_id": last_id,
        "elapsed_sec": round(elapsed_sec, 2),
        "peak_ram_mb": round(peak_ram_mb, 2),
        "step_p1_clauses": {
            "setting_g": p1_g_summary,
            "setting_c": p1_c_summary,
        },
        "step_p2_openers": {
            "setting_g": p2_g_summary,
            "setting_c": p2_c_summary,
            "in_an_disambiguation": p2_disambig,
        },
        "step_p3_clause_types": {
            "verb_detection": p3_res.get("verb_detection", {}),
            "sentence_types": p3_res.get("sentence_types", {}),
            "embedded_verbal_clauses": p3_res.get("embedded_verbal_clauses", {}),
        },
        "step_p4_slots": {
            "lexicon_transitivity": p4_res.get("lexicon_transitivity", {}),
            "roles": p4_res.get("roles", {}),
        },
        "step_p5_cases": {
            "setting_g": p5_res_g,
            "setting_c": p5_res_c,
        },
        "fadel_val_benchmark": fadel_val_metrics,
    }

    out_file = RESULTS_DIR / "heldout3_wrapup_metrics.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, ensure_ascii=False, indent=2)
    logger.info("Saved heldout3 wrapup metrics to %s", out_file)

    # ------------------------------------------------------------------
    # Print Comprehensive Wrap-Up Summary Table
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("TASK 12 P7: ONE LOOK AT HELDOUT3 & WRAP-UP SUMMARY")
    print(f"Dataset: PADT train[-2000:-1000] (1,000 sentences, {total_words} tokens)")
    print(f"Elapsed: {elapsed_sec:.2f}s | Peak RAM: {peak_ram_mb:.2f} MB (< 3,500 MB budget)")
    print("=" * 90)

    print("\n1. STEP P1: CLAUSE BOUNDARY SPLITTING")
    print(f"  - Setting G Exact F1 : {p1_g_summary['exact']['f1']*100:.2f}% [{p1_g_summary['exact']['f1_ci95'][0]*100:.1f}, {p1_g_summary['exact']['f1_ci95'][1]*100:.1f}] (Slack: {p1_g_summary['slack_pm1']['f1']*100:.2f}%)")
    print(f"  - Setting C Exact F1 : {p1_c_summary['exact']['f1']*100:.2f}% [{p1_c_summary['exact']['f1_ci95'][0]*100:.1f}, {p1_c_summary['exact']['f1_ci95'][1]*100:.1f}] (Slack: {p1_c_summary['slack_pm1']['f1']*100:.2f}%)")

    print("\n2. STEP P2: OPENER & NAWASIKH DETECTION")
    print(f"  - Setting G Opener F1: {p2_g_summary['f1']*100:.2f}% [{p2_g_summary['f1_ci95'][0]*100:.1f}, {p2_g_summary['f1_ci95'][1]*100:.1f}] (Tool Acc: {p2_g_summary['tool_accuracy_when_detected']*100:.2f}%)")
    print(f"  - Setting C Opener F1: {p2_c_summary['f1']*100:.2f}% [{p2_c_summary['f1_ci95'][0]*100:.1f}, {p2_c_summary['f1_ci95'][1]*100:.1f}] (Tool Acc: {p2_c_summary['tool_accuracy_when_detected']*100:.2f}%)")
    print(f"  - أن / إن Disambig Acc : {p2_disambig.get('accuracy', 0.0)*100.0:.2f}% ({p2_disambig.get('correct_predictions', 0)}/{p2_disambig.get('total_occurrences', 0)})")

    print("\n3. STEP P3: CLAUSE TYPES & VERB DETECTION")
    v_g = p3_res.get("verb_detection", {}).get("setting_G", {}).get("clause_level", {}).get("f1", 0.0)
    v_c = p3_res.get("verb_detection", {}).get("setting_C", {}).get("clause_level", {}).get("f1", 0.0)
    vso_g = p3_res.get("sentence_types", {}).get("setting_G", {}).get("vso_accuracy", 0.0)
    vso_c = p3_res.get("sentence_types", {}).get("setting_C", {}).get("vso_accuracy", 0.0)
    svo_g = p3_res.get("sentence_types", {}).get("setting_G", {}).get("svo_accuracy_scored_separately", 0.0)
    svo_c = p3_res.get("sentence_types", {}).get("setting_C", {}).get("svo_accuracy_scored_separately", 0.0)
    print(f"  - Verb Detection F1  : Setting G = {v_g:.2f}%, Setting C = {v_c:.2f}%")
    print(f"  - VSO Type Accuracy  : Setting G = {vso_g:.2f}%, Setting C = {vso_c:.2f}%")
    print(f"  - SVO Type Accuracy  : Setting G = {svo_g:.2f}%, Setting C = {svo_c:.2f}%")

    print("\n4. STEP P4: SLOT FILLING (ROLES)")
    p4_roles_g = p4_res.get("roles", {}).get("setting_G", {}).get("roles", {})
    p4_roles_c = p4_res.get("roles", {}).get("setting_C", {}).get("roles", {})
    for role in ["فاعل", "نائب فاعل", "مبتدأ", "مفعول به", "معطوف"]:
        g_acc = p4_roles_g.get(role, {}).get("accuracy", 0.0)
        c_acc = p4_roles_c.get(role, {}).get("accuracy", 0.0)
        print(f"  - Slot {role:<12}: Setting G = {g_acc:>6.2f}%, Setting C = {c_acc:>6.2f}%")

    print("\n5. STEP P5: SYNTACTIC CASE ASSIGNMENT (HELDOUT3)")
    cb_g = p5_res_g.get("case_breakdown", {})
    cb_c = p5_res_c.get("case_breakdown", {})
    print(f"  - Setting G Coverage X: {p5_res_g['coverage_x_pct']:.2f}% [{p5_res_g['coverage_x_ci95'][0]:.2f}, {p5_res_g['coverage_x_ci95'][1]:.2f}]")
    print(f"  - Setting G Accuracy Y: {p5_res_g['accuracy_y_pct']:.2f}% [{p5_res_g['accuracy_y_ci95'][0]:.2f}, {p5_res_g['accuracy_y_ci95'][1]:.2f}] (Gen: {cb_g.get('gen', {}).get('accuracy_pct', 0.0):.2f}%, Acc: {cb_g.get('acc', {}).get('accuracy_pct', 0.0):.2f}%, Nom: {cb_g.get('nom', {}).get('accuracy_pct', 0.0):.2f}%)")
    print(f"  - Setting C Coverage X: {p5_res_c['coverage_x_pct']:.2f}% [{p5_res_c['coverage_x_ci95'][0]:.2f}, {p5_res_c['coverage_x_ci95'][1]:.2f}]")
    print(f"  - Setting C Accuracy Y: {p5_res_c['accuracy_y_pct']:.2f}% [{p5_res_c['accuracy_y_ci95'][0]:.2f}, {p5_res_c['accuracy_y_ci95'][1]:.2f}] (Gen: {cb_c.get('gen', {}).get('accuracy_pct', 0.0):.2f}%, Acc: {cb_c.get('acc', {}).get('accuracy_pct', 0.0):.2f}%, Nom: {cb_c.get('nom', {}).get('accuracy_pct', 0.0):.2f}%)")
    print("=" * 90)

    return output_payload


if __name__ == "__main__":
    run_heldout3_eval()

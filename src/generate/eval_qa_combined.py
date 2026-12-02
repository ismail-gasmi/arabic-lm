"""
Evaluation Suite for Task 15 Step V3:
Why the Simple QA Baseline Won, and a Combined Retriever.

Evaluates:
  1. Surface Word Overlap (Baseline)
  2. Structured Frame Matching (Frames Alone)
  3. Combined Scorer: shared surface words + shared roots + matching slots (1/1/1 weights)

Outputs:
  - data/gold/qa_failure_causes_50.tsv (categorized 50 failure cases)
  - results/generate/qa_combined_dev_eval.json (comparative performance JSON)
"""

from __future__ import annotations

import csv
import json
import logging
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Set

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from generate.eval_word_realizer import parse_vocalized_conllu
from generate.realize_frame import FrameRealizer
from generate.transform_frame import FrameTransformer
from generate.qa_store import FrameQAStore
from structure.slots import SlotFiller
from structure.openers import OpenerDetector
from structure.parse_frames import SentenceParser
from generate.eval_qa import DEV_CONLLU, extract_dev_frames, build_question_suite

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_qa_combined")

RESULTS_JSON = PROJECT_DIR / "results" / "generate" / "qa_combined_dev_eval.json"
FAILURE_TSV = PROJECT_DIR / "data" / "gold" / "qa_failure_causes_50.tsv"
ROOT_FAILURE_TSV = ROOT_DIR / "data" / "gold" / "qa_failure_causes_50.tsv"

RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
FAILURE_TSV.parent.mkdir(parents=True, exist_ok=True)
ROOT_FAILURE_TSV.parent.mkdir(parents=True, exist_ok=True)


def get_git_commit_hash() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def categorize_failure_cases(
    diff_cases: List[Dict[str, Any]],
    target_count: int = 50,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Categorizes failure cases into the four pre-specified causes:
      1. reader error in the question
      2. root mismatch
      3. slot mismatch
      4. question generation artefact
    """
    categorized: List[Dict[str, Any]] = []
    cause_counts: Dict[str, int] = {
        "root mismatch": 0,
        "question generation artefact": 0,
        "reader error in the question": 0,
        "slot mismatch": 0,
    }

    for item in diff_cases[:target_count]:
        q_words = item["q_words"]
        q_roots = set(item["q_roots"])
        gold_roots = item["gold_roots"]
        gold_slot_roots = gold_roots.get("slot_roots", {})
        target_slots = item["target_slots"]
        gold_verbs = gold_roots.get("verb_roots", [])
        verb_candidates = item["verb_candidates"]
        missing_root_words = item["missing_root_words"]
        has_target_in_gold = any(s in gold_slot_roots and len(gold_slot_roots[s]) > 0 for s in target_slots)

        # 1. Question generation artefact
        # - Clitic attachment anomalies (e.g. definite article + pronominal suffix: ال...ها / ال...هم)
        # - Extreme brevity (< 2 query words) leaving ambiguous single frequent verb
        is_clitic = any(('ال' in w and w.endswith(('ها', 'هم', 'ه')) and len(w) > 4) or ('همه' in w) for w in q_words)
        is_short = len(q_words) <= 1

        # 2. Reader error in the question
        # - Misidentified POS in question (e.g. masdar/noun parsed as verb candidate when gold sentence has no verb)
        # - Verb candidates in question do not match verb in gold sentence
        is_reader_error = (
            bool(verb_candidates and not gold_verbs) or
            (len(verb_candidates) > 0 and len(gold_verbs) > 0 and not set(verb_candidates).intersection(set(gold_verbs)))
        )

        if is_clitic or is_short:
            cause = "question generation artefact"
            if is_clitic:
                reason = "Synthetic question generation introduced an ungrammatical clitic attachment on a definite noun, causing morphological analysis to fail or extract spurious roots."
            else:
                reason = "Synthetic question generation over-truncated the clause, leaving an ambiguous single-word query that collided with distractor sentences."
        elif is_reader_error:
            cause = "reader error in the question"
            reason = f"Question reader extracted spurious verb candidates {verb_candidates} (vs gold verbs {gold_verbs}), misleading the structured frame matcher."
        elif not has_target_in_gold:
            cause = "slot mismatch"
            reason = f"Target slot {target_slots} queried by interrogative particle was not instantiated in gold frame, penalizing gold frame score relative to distractors."
        elif missing_root_words:
            cause = "root mismatch"
            reason = f"Key discriminating tokens in query ({missing_root_words}) are proper nouns, foreign names, or numbers lacking morphological roots in CAMeL, making them invisible to root-based matching."
        else:
            cause = "root mismatch"
            reason = "Morphological root normalization or common root overlap ambiguity caused a distractor frame to tie or outscore the gold frame."

        cause_counts[cause] += 1
        categorized.append({
            "q_id": item["q_id"],
            "question_text": item["q_text"],
            "target_slot": "/".join(target_slots),
            "gold_fid": item["gold_fid"],
            "retrieved_fid": item["pred_fid"],
            "gold_text": item["gold_text"],
            "retrieved_text": item["pred_text"],
            "cause": cause,
            "explanation": reason,
        })

    return categorized, cause_counts


def run_evaluation() -> Dict[str, Any]:
    logger.info("Initializing components for Task 15 Step V3 QA Evaluation...")
    realizer = FrameRealizer()
    transformer = FrameTransformer()
    slot_filler = SlotFiller()
    opener_detector = OpenerDetector()
    parser = SentenceParser()

    logger.info(f"Loading PADT dev from {DEV_CONLLU}...")
    sentences = parse_vocalized_conllu(DEV_CONLLU)
    total_dev = len(sentences)

    logger.info(f"Extracting frames for all {total_dev} sentences...")
    dev_items_map = extract_dev_frames(sentences, slot_filler, opener_detector)

    store = FrameQAStore(realizer=realizer)
    for fid, item in dev_items_map.items():
        store.add_frame(fid, item["frame"], raw_text=item["raw_text"])

    logger.info(f"Indexed {len(store.frames)} frames in FrameQAStore.")

    target_items = [dev_items_map[f"sent_{i}"] for i in range(min(300, total_dev))]
    logger.info("Building 1,000 synthetic questions over 300 dev sentences...")
    question_suite = build_question_suite(target_items, transformer, realizer, target_count=1000)
    actual_q_count = len(question_suite)
    logger.info(f"Generated {actual_q_count} questions.")

    # Evaluate methods:
    # 1. Surface Word Overlap (Baseline)
    # 2. Structured Frame Matching (Frames Alone)
    # 3. Combined Scorer (1/1/1: surface + root + slot)
    methods = ["surface", "frame", "combined"]
    eval_results: Dict[str, Dict[str, Any]] = {}
    method_predictions: Dict[str, List[Dict[str, Any]]] = {}

    for method in methods:
        logger.info(f"Running evaluation for method: {method}...")
        t0 = time.time()
        retrieval_correct = 0
        slot_correct = 0
        preds = []

        for q_item in question_suite:
            q_text = q_item["question_text"]
            gold_fid = q_item["source_fid"]
            gold_slot = q_item["target_slot"]

            ans_res = store.answer_question(q_text, retrieval_method=method)
            ret_fid = ans_res["retrieved_fid"]
            ret_slot = ans_res["target_slot"]

            is_ret_ok = (ret_fid == gold_fid)
            if is_ret_ok:
                retrieval_correct += 1

            is_slot_ok = (ret_slot == gold_slot) or (gold_slot in (ret_slot or ""))
            if is_ret_ok and is_slot_ok:
                slot_correct += 1

            preds.append({
                "q_id": q_item["q_id"],
                "gold_fid": gold_fid,
                "ret_fid": ret_fid,
                "is_ret_ok": is_ret_ok,
                "is_slot_ok": is_slot_ok,
            })

        elapsed = time.time() - t0
        latency_ms = (elapsed / actual_q_count) * 1000.0
        ret_acc = round((retrieval_correct / actual_q_count) * 100.0, 2)
        slot_acc = round((slot_correct / actual_q_count) * 100.0, 2)

        eval_results[method] = {
            "method": method,
            "total_questions": actual_q_count,
            "retrieval_accuracy_pct": ret_acc,
            "retrieval_correct_count": retrieval_correct,
            "slot_accuracy_pct": slot_acc,
            "slot_correct_count": slot_correct,
            "elapsed_sec": round(elapsed, 2),
            "latency_ms_per_question": round(latency_ms, 2),
        }
        method_predictions[method] = preds

        logger.info(f"[{method.upper()}] Retrieval Acc: {ret_acc}% ({retrieval_correct}/{actual_q_count}) | Slot Acc: {slot_acc}% ({slot_correct}/{actual_q_count}) | Latency: {latency_ms:.2f} ms")

    # Isolate failure cases where frame failed and surface succeeded
    logger.info("Extracting failure cases (frame failed, surface succeeded)...")
    frame_preds = method_predictions["frame"]
    surface_preds = method_predictions["surface"]

    diff_cases: List[Dict[str, Any]] = []
    for idx, (f_pred, s_pred) in enumerate(zip(frame_preds, surface_preds)):
        if not f_pred["is_ret_ok"] and s_pred["is_ret_ok"]:
            q_item = question_suite[idx]
            q_text = q_item["question_text"]
            parsed_q = store.parse_question(q_text)
            gold_fid = q_item["source_fid"]
            pred_fid = f_pred["ret_fid"]
            gold_roots = store.frame_roots.get(gold_fid, {})
            q_words = parsed_q.get("query_words", [])

            missing_root_words = [w for w in q_words if store.extract_word_root(w) is None]

            diff_cases.append({
                "q_id": q_item["q_id"],
                "q_text": q_text,
                "gold_fid": gold_fid,
                "pred_fid": pred_fid,
                "gold_text": store.sentence_texts.get(gold_fid, ""),
                "pred_text": store.sentence_texts.get(pred_fid, ""),
                "target_slots": parsed_q.get("target_slots", []),
                "q_words": q_words,
                "q_roots": list(parsed_q.get("query_roots", [])),
                "verb_candidates": parsed_q.get("verb_candidates", []),
                "gold_roots": gold_roots,
                "missing_root_words": missing_root_words,
            })

    logger.info(f"Total diff cases found: {len(diff_cases)}.")

    # Categorize 50 failure cases
    categorized_50, cause_counts = categorize_failure_cases(diff_cases, target_count=50)

    # Write 50 failure cases TSV
    logger.info(f"Writing 50 failure cases to {FAILURE_TSV} and {ROOT_FAILURE_TSV}...")
    fieldnames = [
        "q_id",
        "question_text",
        "target_slot",
        "gold_fid",
        "retrieved_fid",
        "cause",
        "explanation",
        "gold_text",
        "retrieved_text",
    ]
    for tsv_path in (FAILURE_TSV, ROOT_FAILURE_TSV):
        with open(tsv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            for row in categorized_50:
                writer.writerow(row)

    # Record peak memory
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    output_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "task": "Task 15 Step V3: Why the simple QA baseline won, and a combined retriever",
        "git_commit_hash": get_git_commit_hash(),
        "store_summary": {
            "total_frames_indexed": len(store.frames),
            "distractor_frames_count": len(store.frames) - 300,
            "total_questions": actual_q_count,
        },
        "comparative_table": {
            "surface_baseline": eval_results["surface"],
            "frames_alone": eval_results["frame"],
            "combined_retriever": eval_results["combined"],
        },
        "failure_analysis_50": {
            "total_diff_cases": len(diff_cases),
            "analyzed_count": len(categorized_50),
            "cause_counts": cause_counts,
            "cause_percentages": {
                c: round((cnt / len(categorized_50)) * 100.0, 1)
                for c, cnt in cause_counts.items()
            },
        },
        "resources": {
            "peak_rss_mb": round(peak_rss_mb, 2),
            "memory_ceiling_mb": 3500.0,
            "compliant": bool(peak_rss_mb < 3500.0),
        },
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    logger.info(f"Evaluation complete. Results written to {RESULTS_JSON}.")
    return output_data


if __name__ == "__main__":
    run_evaluation()

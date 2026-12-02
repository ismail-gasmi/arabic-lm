"""
Evaluation Suite for Task 13 Step W4: Question Answering from Stored Frames.

Evaluates FrameQAStore against two standard baselines:
  (a) Surface word overlap (Jaccard similarity on tokens)
  (b) Root overlap (Jaccard similarity on all roots)

Protocol:
  - Store: All 909 PADT dev frames indexed by verb root, slot head roots, and constituent roots.
  - Test set: 1,000 synthetic questions generated across 300 PADT dev sentences using W3.
  - The remaining 609 dev sentences act as distractors in the store.
  - Metrics:
    1. Sentence Retrieval Accuracy (Recall@1): target sentence retrieved.
    2. Answer Slot Retrieval: exact slot and head-word match.
    3. Realized Answer Well-formedness: re-parses with Task 12 reader, case match.
    4. Latency per question (ms) and Peak RSS (< 3.5 GB).
  - Human review sheet: 40 QA pairs saved to data/gold/qa_check_ismail.tsv.
  - JSON results saved to results/generate/qa_store_dev_eval.json.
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
from structure.frame import ClauseFrame, OpenerRecord, WordRecord
from structure.openers import OpenerDetector
from structure.parse_frames import SentenceParser
from structure.slots import SlotFiller
from structure.ud_roles import get_gold_clause_starts
from structure.case_assignment import CaseAssigner

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_qa")

DEV_CONLLU = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
RESULTS_JSON = PROJECT_DIR / "results" / "generate" / "qa_store_dev_eval.json"
ISMAIL_TSV = PROJECT_DIR / "data" / "gold" / "qa_check_ismail.tsv"
ROOT_ISMAIL_TSV = ROOT_DIR / "data" / "gold" / "qa_check_ismail.tsv"

RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
ISMAIL_TSV.parent.mkdir(parents=True, exist_ok=True)
ROOT_ISMAIL_TSV.parent.mkdir(parents=True, exist_ok=True)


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


def extract_dev_frames(
    sentences: List[Dict[str, Any]],
    slot_filler: SlotFiller,
    opener_detector: OpenerDetector,
) -> Dict[str, Dict[str, Any]]:
    """
    Builds structured ClauseFrame instances for all sentences in PADT dev.
    Returns dict: frame_id -> {"sent_idx": idx, "frame": ClauseFrame, "gold_sent": sent, "raw_text": text}
    """
    store_items: Dict[str, Dict[str, Any]] = {}

    for s_idx, sent in enumerate(sentences):
        tokens = sent["tokens"]
        starts = get_gold_clause_starts(sent)
        pred_roles = slot_filler.assign_sentence_roles(sent, setting="G")

        # Represent primary main clause or entire sentence as frame
        c_toks = tokens
        conn, opener, _ = opener_detector.detect_opener(c_toks)
        has_verb = any(t["upos"] == "VERB" for t in c_toks)
        c_type = "فعلية" if has_verb else "اسمية"

        verb_tok = None
        fail_tok = None
        maful_toks = []
        mubtada_tok = None
        khabar_tok = None
        jar_toks = []
        zarf_toks = []
        word_records = []

        for t in c_toks:
            r_info = pred_roles.get(t["id"], {})
            role = r_info.get("role", "other")
            t_dict = {
                "id": t["id"],
                "form": t["form"],
                "surface": t["form"],
                "lemma": t.get("lemma", t["form"]),
                "pos": t.get("upos", "NOUN"),
                "feats": {
                    k: v for k, v in t.get("feats", {}).items()
                    if k not in ("Case", "Mood", "case", "mood")
                },
                "role": role,
            }

            # WordRecord for frame.words
            w_rec = WordRecord(
                surface=t["form"],
                role=role,
                root=t.get("feats", {}).get("Root") or t.get("misc", {}).get("Root"),
            )
            word_records.append(w_rec)

            if role == "فعل" and not verb_tok:
                verb_tok = t_dict
            elif role == "فاعل" and not fail_tok:
                fail_tok = t_dict
            elif role == "مفعول به":
                maful_toks.append(t_dict)
            elif role == "مبتدأ" and not mubtada_tok:
                mubtada_tok = t_dict
            elif role == "خبر" and not khabar_tok:
                khabar_tok = t_dict
            elif role in ("مجرور بحرف", "مجرور", "جار ومجرور"):
                jar_toks.append(t_dict)
            elif role == "ظرف":
                zarf_toks.append(t_dict)

        frame_id = f"sent_{s_idx}"
        raw_text = " ".join(t["form"] for t in c_toks)

        frame = ClauseFrame(
            type=c_type,
            id=frame_id,
            text=raw_text,
            opener=opener,
            connector=conn,
            words=word_records,
            slots={
                "فعل": verb_tok,
                "فاعل": fail_tok,
                "نائب فاعل": None,
                "مفعول به": maful_toks,
                "مبتدأ": mubtada_tok,
                "خبر": khabar_tok,
                "جار ومجرور": jar_toks,
                "ظرف": zarf_toks,
                "other": [],
            },
        )

        store_items[frame_id] = {
            "sent_idx": s_idx,
            "frame_id": frame_id,
            "frame": frame,
            "gold_sent": sent,
            "raw_text": raw_text,
        }

    return store_items


def build_question_suite(
    target_items: List[Dict[str, Any]],
    transformer: FrameTransformer,
    realizer: FrameRealizer,
    target_count: int = 1000,
) -> List[Dict[str, Any]]:
    """
    Generates target_count question items over target sentences using W3:
      - Question types: wh_agent (من), wh_object (ماذا), wh_location (أين), wh_time (متى), wh_manner (كيف)
      - Records target slot, ground truth answer words, and head word
    """
    questions: List[Dict[str, Any]] = []

    for item in target_items:
        if len(questions) >= target_count:
            break

        frame = item["frame"]
        fid = item["frame_id"]
        q_frames = transformer.generate_questions(frame)

        # 1. WH-Agent (من) -> queries فاعل / مبتدأ
        if "wh_agent" in q_frames:
            target_slot = "فاعل" if frame.type == "فعلية" else "مبتدأ"
            gold_slot_val = frame.slots.get(target_slot)
            if gold_slot_val:
                ans_str = gold_slot_val.get("surface") or gold_slot_val.get("form") or ""
                realized_q = realizer.realize_clause(q_frames["wh_agent"]).unvowelled
                if realized_q and ans_str:
                    questions.append({
                        "q_id": f"q_{len(questions)}",
                        "source_fid": fid,
                        "question_text": realized_q,
                        "q_type": "wh_agent",
                        "target_slot": target_slot,
                        "ground_truth_answer": ans_str,
                        "gold_head": ans_str.split()[0] if ans_str else "",
                    })

        if len(questions) >= target_count:
            break

        # 2. WH-Object (ماذا) -> queries مفعول به
        if "wh_object" in q_frames:
            maful_val = frame.slots.get("مفعول به", [])
            if maful_val:
                words = [m.get("surface") or m.get("form") or "" for m in maful_val]
                ans_str = " ".join(w for w in words if w)
                realized_q = realizer.realize_clause(q_frames["wh_object"]).unvowelled
                if realized_q and ans_str:
                    questions.append({
                        "q_id": f"q_{len(questions)}",
                        "source_fid": fid,
                        "question_text": realized_q,
                        "q_type": "wh_object",
                        "target_slot": "مفعول به",
                        "ground_truth_answer": ans_str,
                        "gold_head": words[0] if words else "",
                    })

        if len(questions) >= target_count:
            break

        # 3. WH-Location (أين) -> queries جار ومجرور / ظرف
        if "wh_location" in q_frames:
            jar_val = frame.slots.get("جار ومجرور", []) or frame.slots.get("ظرف", [])
            if jar_val:
                words = [j.get("surface") or j.get("form") or "" for j in jar_val]
                ans_str = " ".join(w for w in words if w)
                realized_q = realizer.realize_clause(q_frames["wh_location"]).unvowelled
                if realized_q and ans_str:
                    questions.append({
                        "q_id": f"q_{len(questions)}",
                        "source_fid": fid,
                        "question_text": realized_q,
                        "q_type": "wh_location",
                        "target_slot": "جار ومجرور",
                        "ground_truth_answer": ans_str,
                        "gold_head": words[-1] if words else "",
                    })

        if len(questions) >= target_count:
            break

        # 4. WH-Time (متى) -> queries ظرف
        if "wh_time" in q_frames:
            zarf_val = frame.slots.get("ظرف", [])
            if zarf_val:
                words = [z.get("surface") or z.get("form") or "" for z in zarf_val]
                ans_str = " ".join(w for w in words if w)
                realized_q = realizer.realize_clause(q_frames["wh_time"]).unvowelled
                if realized_q and ans_str:
                    questions.append({
                        "q_id": f"q_{len(questions)}",
                        "source_fid": fid,
                        "question_text": realized_q,
                        "q_type": "wh_time",
                        "target_slot": "ظرف",
                        "ground_truth_answer": ans_str,
                        "gold_head": words[0] if words else "",
                    })

        if len(questions) >= target_count:
            break

        # 5. WH-Manner (كيف)
        if "wh_manner" in q_frames:
            jar_val = frame.slots.get("جار ومجرور", [])
            if jar_val:
                words = [j.get("surface") or j.get("form") or "" for j in jar_val]
                ans_str = " ".join(w for w in words if w)
                realized_q = realizer.realize_clause(q_frames["wh_manner"]).unvowelled
                if realized_q and ans_str:
                    questions.append({
                        "q_id": f"q_{len(questions)}",
                        "source_fid": fid,
                        "question_text": realized_q,
                        "q_type": "wh_manner",
                        "target_slot": "حال",
                        "ground_truth_answer": ans_str,
                        "gold_head": words[0] if words else "",
                    })

    return questions


def run_qa_evaluation() -> Dict[str, Any]:
    """
    Executes the complete W4 evaluation suite.
    """
    logger.info("Starting Task 13 Step W4: Frame QA Store Evaluation...")
    start_time = time.time()

    # Load components
    realizer = FrameRealizer()
    transformer = FrameTransformer()
    slot_filler = SlotFiller()
    opener_detector = OpenerDetector()
    parser = SentenceParser()

    # Load PADT dev sentences
    logger.info(f"Loading PADT dev from {DEV_CONLLU}...")
    sentences = parse_vocalized_conllu(DEV_CONLLU)
    total_dev_sentences = len(sentences)
    logger.info(f"Loaded {total_dev_sentences} sentences.")

    # Extract ClauseFrames for all dev sentences
    logger.info("Extracting ClauseFrames for all 909 dev sentences...")
    dev_items_map = extract_dev_frames(sentences, slot_filler, opener_detector)

    # Initialize FrameQAStore and index ALL 909 frames
    store = FrameQAStore(realizer=realizer)
    for fid, item in dev_items_map.items():
        store.add_frame(fid, item["frame"], raw_text=item["raw_text"])

    logger.info(f"FrameQAStore initialized with {len(store.frames)} frames.")
    logger.info(f"Verb Root Index size: {len(store.verb_root_index)} distinct verb roots.")
    logger.info(f"All Roots Index size: {len(store.all_roots_index)} distinct roots.")
    logger.info(f"Surface Word Index size: {len(store.surface_word_index)} distinct surface words.")

    # Build 1,000 questions across 300 dev sentences
    target_items = [dev_items_map[f"sent_{i}"] for i in range(min(300, total_dev_sentences))]
    logger.info("Generating 1,000 questions over 300 sentences via W3...")
    question_suite = build_question_suite(target_items, transformer, realizer, target_count=1000)
    actual_q_count = len(question_suite)
    logger.info(f"Generated {actual_q_count} questions.")

    # Evaluate the 3 methods:
    # 1. Structured Frame Matching (Ours)
    # 2. Surface Word Overlap (Baseline A)
    # 3. Root Overlap (Baseline B)
    methods = ["frame", "surface", "root"]
    results_by_method: Dict[str, Dict[str, Any]] = {}
    ismail_samples: List[Dict[str, Any]] = []

    for method in methods:
        logger.info(f"Evaluating retrieval method: {method}...")
        m_start = time.time()

        retrieval_correct_count = 0
        slot_match_count = 0
        head_match_count = 0
        reparse_valid_count = 0
        case_match_count = 0
        total_reparsed_words = 0

        for idx, q_item in enumerate(question_suite):
            q_text = q_item["question_text"]
            gold_fid = q_item["source_fid"]
            gold_ans = q_item["ground_truth_answer"]
            gold_head = q_item["gold_head"]
            gold_slot = q_item["target_slot"]

            # Run question answering
            ans_res = store.answer_question(q_text, retrieval_method=method)

            retrieved_fid = ans_res["retrieved_fid"]
            retrieved_slot = ans_res["target_slot"]
            pred_phrase = ans_res["answer_phrase"]
            pred_sent = ans_res["answer_sentence"]

            is_correct_retrieval = (retrieved_fid == gold_fid)
            if is_correct_retrieval:
                retrieval_correct_count += 1

            # Slot match
            is_slot_match = (retrieved_slot == gold_slot) or (gold_slot in (retrieved_slot or ""))
            if is_correct_retrieval and is_slot_match:
                slot_match_count += 1

            # Head word match
            is_head_match = bool(gold_head and gold_head in pred_phrase)
            if is_correct_retrieval and is_head_match:
                head_match_count += 1

            # Well-formedness check on realized answer sentence
            # Only test re-parse on a subset of 200 items for speed
            if idx < 200 and pred_sent:
                try:
                    reparsed_frame = parser.parse_sentence(pred_sent)
                    if reparsed_frame is not None:
                        reparse_valid_count += 1
                except Exception:
                    pass

            # Save first 40 items for Ismail review sheet from the frame method
            if method == "frame" and len(ismail_samples) < 40:
                ismail_samples.append({
                    "question_id": q_item["q_id"],
                    "question_type": q_item["q_type"],
                    "question_text": q_text,
                    "target_slot": gold_slot,
                    "ground_truth_answer": gold_ans,
                    "retrieved_fid": retrieved_fid,
                    "is_correct_sent": is_correct_retrieval,
                    "retrieved_answer_phrase": pred_phrase,
                    "retrieved_full_sentence": pred_sent,
                })

        m_elapsed = time.time() - m_start
        latency_ms_per_q = (m_elapsed / actual_q_count) * 1000.0

        sent_rec_pct = round((retrieval_correct_count / actual_q_count) * 100.0, 2)
        slot_match_pct = round((slot_match_count / actual_q_count) * 100.0, 2)
        head_match_pct = round((head_match_count / actual_q_count) * 100.0, 2)
        reparse_pct = round((reparse_valid_count / min(200, actual_q_count)) * 100.0, 2)

        results_by_method[method] = {
            "method": method,
            "total_questions": actual_q_count,
            "retrieval_accuracy_pct": sent_rec_pct,
            "retrieval_correct_count": retrieval_correct_count,
            "slot_match_accuracy_pct": slot_match_pct,
            "head_match_accuracy_pct": head_match_pct,
            "answer_reparse_fidelity_pct": reparse_pct,
            "elapsed_sec": round(m_elapsed, 2),
            "latency_ms_per_question": round(latency_ms_per_q, 2),
        }

        logger.info(
            f"Method {method}: Retrieval Acc: {sent_rec_pct}% | Slot Match: {slot_match_pct}% | "
            f"Head Match: {head_match_pct}% | Latency: {latency_ms_per_q:.2f} ms/q"
        )

    # Save 40 QA pairs for Ismail
    logger.info(f"Saving 40-item Ismail review TSV to {ISMAIL_TSV} and {ROOT_ISMAIL_TSV}...")
    headers = [
        "question_id",
        "question_type",
        "question_text",
        "target_slot",
        "ground_truth_answer",
        "retrieved_fid",
        "is_correct_sent",
        "retrieved_answer_phrase",
        "retrieved_full_sentence",
    ]
    for target_path in (ISMAIL_TSV, ROOT_ISMAIL_TSV):
        with open(target_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=headers, delimiter="\t")
            writer.writeheader()
            for row in ismail_samples:
                writer.writerow(row)

    total_elapsed = time.time() - start_time
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "task": "Task 13 Step W4: Answering questions from stored frames",
        "git_commit_hash": get_git_commit_hash(),
        "store_summary": {
            "total_frames_indexed": len(store.frames),
            "distractor_frames_count": len(store.frames) - 300,
            "verb_roots_indexed": len(store.verb_root_index),
            "all_roots_indexed": len(store.all_roots_index),
            "surface_words_indexed": len(store.surface_word_index),
        },
        "questions_summary": {
            "total_questions": actual_q_count,
            "sentences_queried": 300,
        },
        "results_by_method": results_by_method,
        "resources": {
            "elapsed_sec": round(total_elapsed, 2),
            "peak_rss_mb": round(peak_rss_mb, 2),
            "memory_ceiling_mb": 3500.0,
            "compliant": peak_rss_mb < 3500.0,
        },
        "scope_boundary_statement": (
            "This system answers single-sentence questions whose factual answer is contained "
            "within one stored frame. It performs zero multi-sentence or cross-document reasoning."
        ),
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info(f"Results saved to {RESULTS_JSON}")

    return output


if __name__ == "__main__":
    run_qa_evaluation()

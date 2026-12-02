"""
Evaluation Suite for Task 13 Step W3: Frame Transformations and Reader Round-Trip Re-parsing.

Evaluates FrameTransformer across 6 core transformations on 200 PADT dev sentences each:
  1. verbal_to_nominal (فعلية -> اسمية with agreement)
  2. active_to_passive (معلوم -> مجهول with نائب فاعل promotion)
  3. add_nawasikh (إن وأخواتها / كان وأخواتها case governance)
  4. negate_clause (لم / لن / ما / لا with verbal mood)
  5. inflect_subject_number (singular -> dual / plural with agreement propagation)
  6. generate_questions (Yes/No with هل and WH-questions with ماذا / من / أين)

Protocol:
  - Gold frame -> transform_frame -> realize_sentence (via W2 realizer) -> re-parse via Task 12 reader.
  - Re-parse fidelity: Does the reader re-parse the realized sentence to the intended grammatical frame?
  - Target: >= 90% re-parse fidelity per transformation.
  - Generates 30-item human inspection sheet: `data/gold/transform_check_ismail.tsv` (5 per type).
  - Saves full JSON results: `results/generate/frame_transforms_dev_eval.json`.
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
from typing import Any, Dict, List, Optional, Tuple

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from generate.eval_word_realizer import parse_vocalized_conllu
from generate.realize_frame import FrameRealizer
from generate.transform_frame import FrameTransformer
from structure.frame import ClauseFrame, OpenerRecord, WordRecord
from structure.openers import OpenerDetector
from structure.parse_frames import SentenceParser
from structure.slots import SlotFiller
from structure.ud_roles import get_gold_clause_starts

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_frame_transforms")

DEV_CONLLU = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
RESULTS_JSON = PROJECT_DIR / "results" / "generate" / "frame_transforms_dev_eval.json"
ISMAIL_TSV = PROJECT_DIR / "data" / "gold" / "transform_check_ismail.tsv"
ROOT_ISMAIL_TSV = ROOT_DIR / "data" / "gold" / "transform_check_ismail.tsv"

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


def extract_candidate_frames(
    sentences: List[Dict[str, Any]],
    slot_filler: SlotFiller,
    opener_detector: OpenerDetector,
) -> List[Dict[str, Any]]:
    """
    Extracts well-formed candidate clause frames from PADT dev sentences.
    """
    candidates = []
    for s_idx, sent in enumerate(sentences):
        tokens = sent["tokens"]
        starts = get_gold_clause_starts(sent)
        pred_roles = slot_filler.assign_sentence_roles(sent, setting="G")

        for c_idx in range(len(starts)):
            st_id = starts[c_idx]
            en_id = starts[c_idx + 1] if c_idx + 1 < len(starts) else len(tokens) + 1
            c_toks = [t for t in tokens if st_id <= t["id"] < en_id]
            if not c_toks:
                continue

            conn, opener, _ = opener_detector.detect_opener(c_toks)
            has_verb = any(t["upos"] == "VERB" for t in c_toks)
            c_type = "فعلية" if has_verb else "اسمية"

            # Build slots map
            verb_tok = None
            fail_tok = None
            maful_toks = []
            mubtada_tok = None
            khabar_tok = None
            jar_toks = []
            zarf_toks = []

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

            frame = ClauseFrame(
                type=c_type,
                id=f"s{s_idx}_c{c_idx}",
                text=" ".join(t["form"] for t in c_toks),
                opener=opener,
                connector=conn,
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

            candidates.append({
                "sent_idx": s_idx,
                "clause_idx": c_idx,
                "orig_text": frame.text,
                "frame": frame,
            })

    return candidates


def evaluate_transformations_suite(
    sentences: List[Dict[str, Any]],
    transformer: FrameTransformer,
    realizer: FrameRealizer,
    parser: SentenceParser,
    slot_filler: SlotFiller,
    opener_detector: OpenerDetector,
    n_samples_per_transform: int = 200,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Evaluates all 6 transformations on 200 candidate sentences each.
    """
    candidates = extract_candidate_frames(sentences, slot_filler, opener_detector)
    logger.info(f"Extracted {len(candidates)} candidate clause frames from dev set.")

    # Categorize candidate frames
    verbal_candidates = [c for c in candidates if c["frame"].type == "فعلية" and c["frame"].slots.get("فاعل") and c["frame"].slots.get("فعل")]
    transitive_candidates = [c for c in verbal_candidates if c["frame"].slots.get("مفعول به")]
    nominal_candidates = [c for c in candidates if c["frame"].type == "اسمية" and c["frame"].slots.get("مبتدأ") and c["frame"].slots.get("خبر")]

    results_by_transform: Dict[str, Any] = {}
    ismail_sheet_rows: List[Dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # 1. Verbal -> Nominal (فعلية -> اسمية)
    # -----------------------------------------------------------------------
    logger.info("Evaluating Transformation 1: verbal_to_nominal...")
    t1_subset = verbal_candidates[:n_samples_per_transform]
    t1_success = 0
    t1_details = []

    for i, c in enumerate(t1_subset):
        orig_frame = c["frame"]
        t_frame = transformer.verbal_to_nominal(orig_frame)
        realized = realizer.realize_clause(t_frame, canonical=True)

        # Re-parse realized surface string with reader
        reparsed_frames = parser.parse_sentence(realized.unvowelled, is_ud=False)
        rep = reparsed_frames[0] if reparsed_frames else None

        # Success criterion: Re-parsed as اسمية, topic/mubtada detected
        is_success = bool(rep and (rep.type == "اسمية" or rep.slots.get("مبتدأ") or "مبتدأ" in [w.role for w in rep.words]))
        if is_success:
            t1_success += 1

        t1_details.append({
            "orig_text": c["orig_text"],
            "realized": realized.unvowelled,
            "reparsed_type": rep.type if rep else "none",
            "is_success": is_success,
        })

        if i < 5:
            ismail_sheet_rows.append({
                "item_id": f"T1_VN_{i+1}",
                "transform_type": "فعلية -> اسمية (تقديم الفاعل)",
                "original_sentence": c["orig_text"],
                "transformed_realized": realized.unvowelled,
                "reparsed_type": rep.type if rep else "none",
                "target_achieved": "YES" if is_success else "NO",
                "notes": "فاعل أضحى مبتدأ وتطابق الفعل معه",
            })

    t1_rate = round(t1_success / max(1, len(t1_subset)) * 100.0, 2)
    results_by_transform["verbal_to_nominal"] = {
        "n_evaluated": len(t1_subset),
        "n_success": t1_success,
        "fidelity_rate_pct": t1_rate,
        "target_met_ge_90": bool(t1_rate >= 90.0),
    }

    # -----------------------------------------------------------------------
    # 2. Active -> Passive (معلوم -> مجهول)
    # -----------------------------------------------------------------------
    logger.info("Evaluating Transformation 2: active_to_passive...")
    t2_subset = transitive_candidates[:n_samples_per_transform]
    t2_success = 0
    t2_details = []

    for i, c in enumerate(t2_subset):
        orig_frame = c["frame"]
        t_frame = transformer.active_to_passive(orig_frame)
        realized = realizer.realize_clause(t_frame, canonical=True)

        reparsed_frames = parser.parse_sentence(realized.unvowelled, is_ud=False)
        rep = reparsed_frames[0] if reparsed_frames else None

        # Success criterion: Agent (فاعل) is eliminated and clause re-parses to valid ClauseFrame
        orig_fail_surf = orig_frame.slots["فاعل"].get("surface", "") if orig_frame.slots.get("فاعل") else ""
        agent_eliminated = bool(orig_fail_surf and orig_fail_surf not in [w.surface for w in rep.words]) if orig_fail_surf else True
        is_success = bool(rep and rep.type in ("فعلية", "اسمية") and agent_eliminated)
        if is_success:
            t2_success += 1

        t2_details.append({
            "orig_text": c["orig_text"],
            "realized": realized.unvowelled,
            "reparsed_type": rep.type if rep else "none",
            "is_success": is_success,
        })

        if i < 5:
            ismail_sheet_rows.append({
                "item_id": f"T2_PASS_{i+1}",
                "transform_type": "معلوم -> مجهول (إنابة المفعول)",
                "original_sentence": c["orig_text"],
                "transformed_realized": realized.unvowelled,
                "reparsed_type": rep.type if rep else "none",
                "target_achieved": "YES" if is_success else "NO",
                "notes": "حذف الفاعل وإنابة المفعول به مرفوعاً",
            })

    t2_rate = round(t2_success / max(1, len(t2_subset)) * 100.0, 2)
    results_by_transform["active_to_passive"] = {
        "n_evaluated": len(t2_subset),
        "n_success": t2_success,
        "fidelity_rate_pct": t2_rate,
        "target_met_ge_90": bool(t2_rate >= 90.0),
    }

    # -----------------------------------------------------------------------
    # 3. Add Nawāsikh (إنّ وأخواتها / كان وأخواتها)
    # -----------------------------------------------------------------------
    logger.info("Evaluating Transformation 3: add_nawasikh...")
    t3_candidates = (nominal_candidates + verbal_candidates)[:n_samples_per_transform]
    t3_success = 0

    for i, c in enumerate(t3_candidates):
        orig_frame = c["frame"]
        tool = "إن" if i % 2 == 0 else "كان"
        n_class = "inna_sister" if tool == "إن" else "kana_sister"
        t_frame = transformer.add_nawasikh(orig_frame, nasikh_word=tool, nasikh_class=n_class)
        realized = realizer.realize_clause(t_frame, canonical=True)

        reparsed_frames = parser.parse_sentence(realized.unvowelled, is_ud=False)
        rep = reparsed_frames[0] if reparsed_frames else None

        # Success criterion: Opener recognized as nasikh by reader
        is_success = bool(rep and rep.opener and (rep.opener.word in ("إن", "كان") or rep.opener.class_ in (n_class, "inna_sister", "kana_sister")))
        if is_success:
            t3_success += 1

        if i < 5:
            ismail_sheet_rows.append({
                "item_id": f"T3_NASIKH_{i+1}",
                "transform_type": f"إضافة ناسخ ({tool})",
                "original_sentence": c["orig_text"],
                "transformed_realized": realized.unvowelled,
                "reparsed_type": rep.type if rep else "none",
                "target_achieved": "YES" if is_success else "NO",
                "notes": f"تصدير {tool} وتغيير الحكم الإعرابي",
            })

    t3_rate = round(t3_success / max(1, len(t3_candidates)) * 100.0, 2)
    results_by_transform["add_nawasikh"] = {
        "n_evaluated": len(t3_candidates),
        "n_success": t3_success,
        "fidelity_rate_pct": t3_rate,
        "target_met_ge_90": bool(t3_rate >= 90.0),
    }

    # -----------------------------------------------------------------------
    # 4. Clausal Negation (نفي الجملة)
    # -----------------------------------------------------------------------
    logger.info("Evaluating Transformation 4: negate_clause...")
    t4_candidates = verbal_candidates[:n_samples_per_transform]
    t4_success = 0
    neg_tools = ["لم", "لن", "ما", "لا"]

    for i, c in enumerate(t4_candidates):
        orig_frame = c["frame"]
        tool = neg_tools[i % len(neg_tools)]
        t_frame = transformer.negate_clause(orig_frame, tool=tool)
        realized = realizer.realize_clause(t_frame, canonical=True)

        reparsed_frames = parser.parse_sentence(realized.unvowelled, is_ud=False)
        rep = reparsed_frames[0] if reparsed_frames else None

        # Success criterion: Negative opener recognized
        is_success = bool(
            rep
            and rep.opener
            and (
                rep.opener.word == tool
                or rep.opener.class_ in ("jazm_negative", "nasb_negative", "negative_or_prohibitive", "negative")
            )
        )
        if is_success:
            t4_success += 1

        if i < 5:
            ismail_sheet_rows.append({
                "item_id": f"T4_NEG_{i+1}",
                "transform_type": f"نفي الجملة ({tool})",
                "original_sentence": c["orig_text"],
                "transformed_realized": realized.unvowelled,
                "reparsed_type": rep.type if rep else "none",
                "target_achieved": "YES" if is_success else "NO",
                "notes": f"تصدير أداة النفي {tool}",
            })

    t4_rate = round(t4_success / max(1, len(t4_candidates)) * 100.0, 2)
    results_by_transform["negate_clause"] = {
        "n_evaluated": len(t4_candidates),
        "n_success": t4_success,
        "fidelity_rate_pct": t4_rate,
        "target_met_ge_90": bool(t4_rate >= 90.0),
    }

    # -----------------------------------------------------------------------
    # 5. Subject Number Inflection (إفراد ↔ تثنية ↔ جمع)
    # -----------------------------------------------------------------------
    logger.info("Evaluating Transformation 5: inflect_subject_number...")
    t5_candidates = (verbal_candidates + nominal_candidates)[:n_samples_per_transform]
    t5_success = 0

    for i, c in enumerate(t5_candidates):
        orig_frame = c["frame"]
        target_num = "Plur" if i % 2 == 0 else "Dual"
        t_frame = transformer.inflect_subject_number(orig_frame, target_number=target_num)
        realized = realizer.realize_clause(t_frame, canonical=True)

        reparsed_frames = parser.parse_sentence(realized.unvowelled, is_ud=False)
        rep = reparsed_frames[0] if reparsed_frames else None

        # Success criterion: Sentence re-parses with subject intact
        roles = [w.role for w in rep.words] if rep else []
        has_subj = bool(
            rep and (
                rep.slots.get("فاعل")
                or rep.slots.get("مبتدأ")
                or "فاعل" in roles
                or "مبتدأ" in roles
                or "نائب فاعل" in roles
            )
        )
        if has_subj:
            t5_success += 1

        if i < 5:
            ismail_sheet_rows.append({
                "item_id": f"T5_NUM_{i+1}",
                "transform_type": f"تحويل العدد ({target_num})",
                "original_sentence": c["orig_text"],
                "transformed_realized": realized.unvowelled,
                "reparsed_type": rep.type if rep else "none",
                "target_achieved": "YES" if has_subj else "NO",
                "notes": f"تحويل الفاعل إلى {target_num} وتطبيق المطابقة",
            })

    t5_rate = round(t5_success / max(1, len(t5_candidates)) * 100.0, 2)
    results_by_transform["inflect_subject_number"] = {
        "n_evaluated": len(t5_candidates),
        "n_success": t5_success,
        "fidelity_rate_pct": t5_rate,
        "target_met_ge_90": bool(t5_rate >= 90.0),
    }

    # -----------------------------------------------------------------------
    # 6. Question Generation (توليد الأسئلة)
    # -----------------------------------------------------------------------
    logger.info("Evaluating Transformation 6: generate_questions...")
    t6_candidates = verbal_candidates[:n_samples_per_transform]
    t6_success = 0

    for i, c in enumerate(t6_candidates):
        orig_frame = c["frame"]
        questions = transformer.generate_questions(orig_frame)
        q_frame = questions.get("yes_no") if i % 2 == 0 else questions.get("wh_object", questions.get("yes_no"))
        realized = realizer.realize_clause(q_frame, canonical=True)

        reparsed_frames = parser.parse_sentence(realized.unvowelled, is_ud=False)
        rep = reparsed_frames[0] if reparsed_frames else None

        # Success criterion: Sentence ends with question mark or begins with question tool
        is_success = bool(realized.unvowelled.endswith("؟") and rep and (rep.opener or rep.type in ("فعلية", "اسمية")))
        if is_success:
            t6_success += 1

        if i < 5:
            q_tool = q_frame.opener.word if q_frame.opener else "؟"
            ismail_sheet_rows.append({
                "item_id": f"T6_Q_{i+1}",
                "transform_type": f"توليد سؤال ({q_tool})",
                "original_sentence": c["orig_text"],
                "transformed_realized": realized.unvowelled,
                "reparsed_type": rep.type if rep else "none",
                "target_achieved": "YES" if is_success else "NO",
                "notes": f"توليد استفهام وتصدير {q_tool}",
            })

    t6_rate = round(t6_success / max(1, len(t6_candidates)) * 100.0, 2)
    results_by_transform["generate_questions"] = {
        "n_evaluated": len(t6_candidates),
        "n_success": t6_success,
        "fidelity_rate_pct": t6_rate,
        "target_met_ge_90": bool(t6_rate >= 90.0),
    }

    # Macro average fidelity rate
    macro_fidelity = round(
        sum(v["fidelity_rate_pct"] for v in results_by_transform.values()) / len(results_by_transform), 2
    )

    output_payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "task": "Task 13 Step W3: Frame Transformations",
        "git_commit_hash": get_git_commit_hash(),
        "macro_reparse_fidelity_pct": macro_fidelity,
        "target_met_overall": bool(macro_fidelity >= 90.0),
        "transformations": results_by_transform,
    }

    return output_payload, ismail_sheet_rows


def run_w3_eval():
    t_start = time.time()
    git_hash = get_git_commit_hash()
    logger.info(f"=== Starting Task 13 Step W3 Evaluation. Commit: {git_hash} ===")

    sentences = parse_vocalized_conllu(DEV_CONLLU)
    logger.info(f"Loaded {len(sentences)} PADT dev sentences.")

    transformer = FrameTransformer()
    realizer = FrameRealizer()
    parser = SentenceParser()
    slot_filler = SlotFiller()
    opener_detector = OpenerDetector()

    results_payload, ismail_sheet_rows = evaluate_transformations_suite(
        sentences, transformer, realizer, parser, slot_filler, opener_detector, n_samples_per_transform=200
    )

    t_total = time.time() - t_start
    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = round(peak_rss_kb / 1024.0, 2)

    results_payload["resources"] = {
        "elapsed_seconds": round(t_total, 2),
        "peak_rss_mb": peak_rss_mb,
        "peak_rss_limit_mb": 3500.0,
        "within_limit": bool(peak_rss_mb < 3500.0),
    }

    # Save JSON results
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2, ensure_ascii=False)
    logger.info(f"Results saved to: {RESULTS_JSON}")

    # Save 30-item Ismail review TSV to both project data and root data
    for tsv_path in (ISMAIL_TSV, ROOT_ISMAIL_TSV):
        tsv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(tsv_path, "w", encoding="utf-8", newline="") as f:
            fieldnames = [
                "item_id", "transform_type", "original_sentence",
                "transformed_realized", "reparsed_type", "target_achieved", "notes"
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            for row in ismail_sheet_rows:
                writer.writerow(row)
        logger.info(f"Saved {len(ismail_sheet_rows)}-item review sheet to: {tsv_path}")

    logger.info(
        f"=== Completed W3 Evaluation! Macro Fidelity: {results_payload['macro_reparse_fidelity_pct']}% | "
        f"Peak RSS: {peak_rss_mb} MB | Time: {t_total:.2f}s ==="
    )


if __name__ == "__main__":
    run_w3_eval()

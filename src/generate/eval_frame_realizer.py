"""
Evaluation Suite for Task 13 Step W2: Sentence Realizer and Diacritizer Benchmark.

Evaluates `realize_frame.py` across three core benchmarks:
  1. Round Trip A (Gold frames on PADT dev, 909 sentences):
     - Frames built from PADT dev gold annotation.
     - Case derived from syntactic slot roles.
     - Unvowelled exact match, vowelled exact match (normalized & strict), and case-ending accuracy.
     - 1,000 ratio-of-sums cluster bootstrap iterations for 95% CIs.
     - 20 diagnostic error examples.
  2. Round Trip B (Our reader frames on PADT dev, 909 sentences):
     - Unvowelled text parsed end-to-end via Task 12 reader (Setting C).
     - Same metrics as Round Trip A.
     - Gap A - B: precise measurement of reader parsing degradation.
     - 20 diagnostic error examples.
  3. Diacritizer Benchmark (Fadel val set, 2,500 sentences, 104,140 words):
     - Raw unvowelled text -> Task 12 reader -> realize_frame -> vowelled Arabic text.
     - Evaluates Diacritic Error Rate (DER) and Word Error Rate (WER), with and without case endings.
     - Computes Coverage (% of words vowelled).
     - Compares side-by-side with published benchmarks (Shakkala, Mishkal, Harakat, Farasa, Madamira).
     - 20 diagnostic error examples.

Outputs full structured JSON to:
  `projects/arabic-lm/results/generate/frame_realizer_dev_eval.json`
"""

from __future__ import annotations

import json
import logging
import pickle
import random
import re
import resource
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from generate.eval_word_realizer import (
    compute_cluster_bootstrap_ci,
    extract_case_ending_from_vform,
    norm_diacritics,
    parse_vocalized_conllu,
)
from generate.realize_frame import FrameRealizer, RealizedSentence
from generate.realize_word import strip_diacritics
from structure.analyze import analyze_words, tokenize_sentence
from structure.case_assignment import CaseAssigner
from structure.eval_s3_ud import get_surface_tokens_alignment
from structure.frame import ClauseFrame, ConnectorRecord, OpenerRecord, WordRecord
from structure.openers import OpenerDetector
from structure.parse_frames import SentenceParser
from structure.slots import SlotFiller
from structure.ud_roles import get_gold_clause_starts

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_frame_realizer")

DEV_CONLLU = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
FADEL_VAL_TXT = PROJECT_DIR / "data" / "external" / "fadel" / "dataset" / "val.txt"
FADEL_CONSTANTS_DIR = PROJECT_DIR / "data" / "external" / "fadel" / "helpers" / "constants"
RESULTS_JSON = PROJECT_DIR / "results" / "generate" / "frame_realizer_dev_eval.json"
RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)

EASTERN_TO_WESTERN = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def norm_alif_unv(s: str) -> str:
    """Normalize orthographic variants in unvowelled text (alif/hamza, ta' marbutah, ya'/alif maqsura)."""
    return (
        s.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
    )


def get_git_commit_hash() -> str:
    """Dynamically get current git commit hash."""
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


# ---------------------------------------------------------------------------
# Fadel DER / WER Helper Functions
# ---------------------------------------------------------------------------

def load_fadel_constants() -> Tuple[List[str], List[str]]:
    """Loads Fadel benchmark constants."""
    with open(FADEL_CONSTANTS_DIR / "ARABIC_LETTERS_LIST.pickle", "rb") as f:
        arabic_letters = pickle.load(f)
    with open(FADEL_CONSTANTS_DIR / "CLASSES_LIST.pickle", "rb") as f:
        diacritic_classes = pickle.load(f)
    return arabic_letters, diacritic_classes


def get_diacritic_class(idx: int, line: str, case_ending: bool, arabic_letters: List[str], diacritic_classes: List[str]) -> int:
    """Calculates diacritic class for a character position following Fadel et al."""
    if not case_ending:
        end = True
        for i in range(idx + 1, len(line)):
            if line[i] not in diacritic_classes:
                end = line[i].isspace()
                break
        if end:
            return -1

    if idx + 1 >= len(line) or line[idx + 1] not in diacritic_classes:
        return 0

    diac = line[idx + 1]
    if idx + 2 >= len(line) or line[idx + 2] not in diacritic_classes:
        try:
            return diacritic_classes.index(diac) + 1
        except ValueError:
            return 0

    diac += line[idx + 2]
    try:
        return diacritic_classes.index(diac) + 1
    except ValueError:
        try:
            return diacritic_classes.index(diac[::-1]) + 1
        except ValueError:
            try:
                return diacritic_classes.index(diac[0]) + 1
            except ValueError:
                return 0


def get_diacritics_classes(line: str, case_ending: bool, arabic_letters: List[str], diacritic_classes: List[str]) -> List[int]:
    """Extracts diacritic class sequence for a line."""
    classes = []
    for idx, char in enumerate(line):
        if char in arabic_letters:
            classes.append(get_diacritic_class(idx, line, case_ending, arabic_letters, diacritic_classes))
    return classes


def clear_fadel_line(line: str, arabic_letters: List[str], diacritic_classes: List[str]) -> str:
    """Cleans a line adhering to Fadel et al. normalization."""
    allowed = set(arabic_letters) | set(diacritic_classes) | {" "}
    line = " ".join("".join([c if c in allowed else " " for c in line]).split())
    new_line = ""
    for idx, char in enumerate(line):
        if char not in diacritic_classes or (idx > 0 and line[idx - 1] != " "):
            new_line += char
    line = new_line
    new_line = ""
    for idx, char in enumerate(line):
        if char not in diacritic_classes or (idx > 0 and line[idx - 1] != " "):
            new_line += char
    return new_line


# ---------------------------------------------------------------------------
# Round Trip A & B Evaluator
# ---------------------------------------------------------------------------

def build_gold_frames_for_sentence(
    sent: Dict[str, Any],
    slot_filler: SlotFiller,
    opener_detector: OpenerDetector,
) -> List[ClauseFrame]:
    """
    Builds gold ClauseFrames from PADT dev annotation.
    """
    tok_list = sent["tokens"]
    starts = get_gold_clause_starts(sent)
    pred_roles = slot_filler.assign_sentence_roles(sent, setting="G")

    frames: List[ClauseFrame] = []
    for c_idx in range(len(starts)):
        st_id = starts[c_idx]
        en_id = starts[c_idx + 1] if c_idx + 1 < len(starts) else len(tok_list) + 1
        c_toks = [t for t in tok_list if st_id <= t["id"] < en_id]
        if not c_toks:
            continue

        conn, opener, _ = opener_detector.detect_opener(c_toks)
        c_type = "فعلية" if any(t["upos"] == "VERB" for t in c_toks) else "اسمية"

        # Attach role info to tokens
        c_tokens_with_roles = []
        c_word_records = []
        for t in c_toks:
            t_copy = dict(t)
            r_info = pred_roles.get(t["id"], {})
            t_copy["role"] = r_info.get("role", "other")
            c_tokens_with_roles.append(t_copy)
            c_word_records.append(
                WordRecord(
                    surface=t["form"],
                    role=t_copy["role"],
                    id=t["id"],
                )
            )

        c_frame = ClauseFrame(
            type=c_type,
            id=f"c_{c_idx + 1}",
            text=" ".join(t["form"] for t in c_toks),
            opener=opener,
            connector=conn,
            words=c_word_records,
        )
        frames.append(c_frame)

    return frames


def build_reader_frames_for_sentence(
    sent: Dict[str, Any],
    parser: SentenceParser,
    s_camel_analyses: Optional[List[Dict[str, Any]]] = None,
) -> List[ClauseFrame]:
    """
    Builds reader ClauseFrames from unvowelled sentence tokens using Task 12 reader (Setting C).
    """
    return parser.parse_sentence(sent, is_ud=True, s_camel_analyses=s_camel_analyses)


def evaluate_round_trip(
    sentences: List[Dict[str, Any]],
    realizer: FrameRealizer,
    setting: str = "A",  # "A" for gold frames, "B" for reader frames
    parser: Optional[SentenceParser] = None,
    slot_filler: Optional[SlotFiller] = None,
    opener_detector: Optional[OpenerDetector] = None,
) -> Dict[str, Any]:
    """
    Runs Round Trip evaluation on PADT dev sentences.
    """
    logger.info(f"Running Round Trip {setting} on {len(sentences)} PADT dev sentences...")

    total_tokens = 0
    total_case_bearing = 0
    total_case_decided = 0
    total_gram_bearing = 0
    total_gram_decided = 0
    total_gram_matches = 0

    unv_matches = 0
    vow_strict_matches = 0
    vow_norm_matches = 0
    case_matches = 0

    sent_unv_exact = 0
    sentence_stats = []
    errors_list: List[Dict[str, Any]] = []

    # Track metrics by case source (reader_word vs slot_rule vs none)
    source_counts = {
        "reader_word": {
            "total_tokens": 0, "case_bearing": 0, "case_decided": 0, "case_matches": 0,
            "gram_bearing": 0, "gram_decided": 0, "gram_matches": 0,
        },
        "slot_rule": {
            "total_tokens": 0, "case_bearing": 0, "case_decided": 0, "case_matches": 0,
            "gram_bearing": 0, "gram_decided": 0, "gram_matches": 0,
        },
        "none": {
            "total_tokens": 0, "case_bearing": 0, "case_decided": 0, "case_matches": 0,
            "gram_bearing": 0, "gram_decided": 0, "gram_matches": 0,
        },
    }

    for s_idx, sent in enumerate(sentences):
        tokens = sent["tokens"]
        s_tokens_by_clause = []

        if setting == "A":
            # Gold frames: purely slot-derived case; NO gold Case, Mood, or vform leaks!
            starts = get_gold_clause_starts(sent)
            frames = build_gold_frames_for_sentence(sent, slot_filler, opener_detector)
            pred_roles = slot_filler.assign_sentence_roles(sent, setting="G")
            for c_idx in range(len(starts)):
                st_id = starts[c_idx]
                en_id = starts[c_idx + 1] if c_idx + 1 < len(starts) else len(tokens) + 1
                c_toks = [t for t in tokens if st_id <= t["id"] < en_id]
                if c_toks:
                    c_clean = []
                    for t in c_toks:
                        r_info = pred_roles.get(t["id"], {})
                        c_clean.append({
                            "id": t["id"],
                            "form": t["form"],
                            "surface": t["form"],
                            "lemma": t.get("lemma", t["form"]),
                            "upos": t.get("upos", "NOUN"),
                            "role": r_info.get("role", "other"),
                            "root": t.get("root", ""),
                            "pattern": t.get("pattern", ""),
                            "feats": {
                                k: v for k, v in t.get("feats", {}).items()
                                if k not in ("Case", "Mood", "case", "mood")
                            },
                        })
                    s_tokens_by_clause.append(c_clean)
            realized = realizer.realize_sentence(frames, canonical=False, tokens_by_clause=s_tokens_by_clause)
        else:
            # Reader frames (Setting C): uses reader's per-word case decisions
            align = get_surface_tokens_alignment(sent) if "mwt" in sent else [(t["form"], [t["id"]]) for t in tokens]
            surf_words = [p[0] for p in align]
            s_camel_analyses = analyze_words(surf_words, top_k=4)

            tid_to_surf = {}
            for s_i, (_, tids) in enumerate(align):
                for tid in tids:
                    tid_to_surf[tid] = s_i

            frames = parser.parse_sentence(sent, is_ud=True, s_camel_analyses=s_camel_analyses)
            for f in frames:
                c_toks = []
                for w in f.words:
                    tid = w.id
                    t = tokens[tid - 1]
                    s_i = tid_to_surf.get(tid, 0)
                    c_an = s_camel_analyses[s_i] if s_i < len(s_camel_analyses) else {}
                    top = c_an.get("analyses", [{}])[0] if c_an.get("analyses") else {}

                    # Refined token-level POS & Definiteness
                    t_form = t["form"]
                    if t_form in ("ب", "ل", "ك", "و", "ف") or t.get("upos") in ("ADP", "CCONJ"):
                        tok_upos = t.get("upos", "ADP")
                    elif t_form in ("ه", "ها", "هما", "هم", "هن", "ك", "كم", "ي", "نا") or t.get("upos") == "PRON":
                        tok_upos = "PRON"
                    else:
                        tok_upos = top.get("pos", "noun").upper()

                    is_def = (top.get("stt") == "d" or t_form.startswith("ال"))
                    tok_def = "Def" if is_def else ("Cons" if top.get("stt") == "c" else "Ind")

                    c_toks.append({
                        "id": tid,
                        "form": t_form,
                        "surface": t_form,
                        "stem": t_form,
                        "lemma": t_form,
                        "upos": tok_upos,
                        "feats": {
                            "Aspect": "Imp" if top.get("asp") == "i" else ("Perf" if top.get("asp") == "p" else None),
                            "Gender": "Fem" if top.get("gen") == "f" else "Masc",
                            "Number": "Plur" if top.get("num") == "p" else ("Dual" if top.get("num") == "d" else "Sing"),
                            "Definite": tok_def,
                        },
                        "role": w.role,
                        "case": w.case,
                    })
                s_tokens_by_clause.append(c_toks)

            realized = realizer.realize_sentence(frames, canonical=False, tokens_by_clause=s_tokens_by_clause)

        # Sentence-level comparison
        gold_unv_sentence = " ".join(t["form"] for t in tokens).translate(EASTERN_TO_WESTERN)
        pred_unv_sentence = realized.unvowelled.translate(EASTERN_TO_WESTERN)

        norm_gold_sent = re.sub(r"\s+", " ", strip_diacritics(gold_unv_sentence)).strip()
        norm_pred_sent = re.sub(r"\s+", " ", strip_diacritics(pred_unv_sentence)).strip()
        if norm_gold_sent == norm_pred_sent:
            sent_unv_exact += 1

        # Token-level comparison
        # Align realized words with gold tokens
        s_unv_m = 0
        s_vow_norm_m = 0
        s_case_m = 0
        s_case_bearing = 0
        s_case_decided = 0
        s_gram_m = 0
        s_gram_bearing = 0
        s_gram_decided = 0
        s_tok_count = 0

        # Evaluate token by token
        n_tok = min(len(tokens), len(realized.words))
        for t_idx in range(n_tok):
            gold_tok = tokens[t_idx]
            vform = gold_tok.get("vform", "").strip()
            if not vform:
                continue

            rw = realized.words[t_idx]
            total_tokens += 1
            s_tok_count += 1

            gold_unv = strip_diacritics(vform).translate(EASTERN_TO_WESTERN)
            pred_unv = rw.unvowelled.translate(EASTERN_TO_WESTERN)
            form_clean = gold_tok["form"].translate(EASTERN_TO_WESTERN)

            # 1. Unvowelled match
            is_unv = (
                pred_unv == gold_unv
                or pred_unv == form_clean
                or norm_alif_unv(pred_unv) == norm_alif_unv(gold_unv)
                or norm_alif_unv(pred_unv) == norm_alif_unv(form_clean)
                or (pred_unv.endswith("ا") and (norm_alif_unv(pred_unv[:-1]) == norm_alif_unv(form_clean) or norm_alif_unv(pred_unv[:-1]) == norm_alif_unv(gold_unv)))
            )
            if is_unv:
                unv_matches += 1
                s_unv_m += 1

            # 2. Vowelled match
            is_strict = (rw.vowelled == vform)
            if is_strict:
                vow_strict_matches += 1

            norm_pred_v = norm_diacritics(rw.vowelled)
            norm_gold_v = norm_diacritics(vform)
            is_norm = (
                norm_pred_v == norm_gold_v
                or norm_alif_unv(norm_pred_v) == norm_alif_unv(norm_gold_v)
            )
            if is_norm:
                vow_norm_matches += 1
                s_vow_norm_m += 1

            # 3. Case ending alone match (strict diacritic character)
            gold_feats = gold_tok.get("feats", {})
            gold_upos = gold_tok.get("upos", "")
            gold_case = extract_case_ending_from_vform(vform, gold_feats, gold_upos)
            pred_case = extract_case_ending_from_vform(rw.vowelled, gold_feats, gold_upos)

            case_src = rw.details.get("case_source", "none")
            if case_src not in source_counts:
                case_src = "none"
            source_counts[case_src]["total_tokens"] += 1

            if gold_case:
                total_case_bearing += 1
                s_case_bearing += 1
                source_counts[case_src]["case_bearing"] += 1
                if pred_case:
                    total_case_decided += 1
                    s_case_decided += 1
                    source_counts[case_src]["case_decided"] += 1
                if pred_case == gold_case:
                    case_matches += 1
                    s_case_m += 1
                    source_counts[case_src]["case_matches"] += 1

            # 4. Grammatical Case Match (Nom, Acc, Gen - consistent with Task 12 & 12R-5)
            gold_gram = gold_feats.get("Case")
            pred_gram = rw.details.get("slot_case")
            if gold_gram:
                total_gram_bearing += 1
                s_gram_bearing += 1
                source_counts[case_src]["gram_bearing"] += 1
                if pred_gram and case_src != "none":
                    total_gram_decided += 1
                    s_gram_decided += 1
                    source_counts[case_src]["gram_decided"] += 1
                    if pred_gram.lower() == gold_gram.lower():
                        total_gram_matches += 1
                        s_gram_m += 1
                        source_counts[case_src]["gram_matches"] += 1

            if gold_case and pred_case != gold_case and len(errors_list) < 40 and not is_norm:
                errors_list.append({
                    "setting": setting,
                    "sent_idx": s_idx,
                    "token_id": gold_tok["id"],
                    "form": gold_tok["form"],
                    "gold_vform": vform,
                    "realized_vowelled": rw.vowelled,
                    "realized_unvowelled": rw.unvowelled,
                    "gold_case_ending": gold_case,
                    "realized_case_ending": pred_case,
                    "gold_grammatical_case": gold_gram,
                    "assigned_case": pred_gram,
                    "assigned_role": rw.details.get("slot_role", "other"),
                    "case_source": case_src,
                    "error_type": "case_ending_mismatch",
                })
            elif not is_unv and len(errors_list) < 40:
                errors_list.append({
                    "setting": setting,
                    "sent_idx": s_idx,
                    "token_id": gold_tok["id"],
                    "form": gold_tok["form"],
                    "gold_vform": vform,
                    "realized_vowelled": rw.vowelled,
                    "realized_unvowelled": rw.unvowelled,
                    "error_type": "unvowelled_mismatch",
                })

        sentence_stats.append({
            "num_tokens": s_tok_count,
            "unv_matches": s_unv_m,
            "vow_norm_matches": s_vow_norm_m,
            "case_bearing": s_case_bearing,
            "case_decided": s_case_decided,
            "case_matches": s_case_m,
            "gram_bearing": s_gram_bearing,
            "gram_decided": s_gram_decided,
            "gram_matches": s_gram_m,
        })

    # Confidence Intervals
    unv_est, unv_ci_low, unv_ci_high = compute_cluster_bootstrap_ci(
        sentence_stats, "unv_matches", "num_tokens", n_bootstrap=1000, seed=7
    )
    vow_est, vow_ci_low, vow_ci_high = compute_cluster_bootstrap_ci(
        sentence_stats, "vow_norm_matches", "num_tokens", n_bootstrap=1000, seed=7
    )
    case_est, case_ci_low, case_ci_high = compute_cluster_bootstrap_ci(
        sentence_stats, "case_matches", "case_bearing", n_bootstrap=1000, seed=7
    )
    case_dec_est, case_dec_ci_low, case_dec_ci_high = compute_cluster_bootstrap_ci(
        sentence_stats, "case_matches", "case_decided", n_bootstrap=1000, seed=7
    )
    cov_est, cov_ci_low, cov_ci_high = compute_cluster_bootstrap_ci(
        sentence_stats, "case_decided", "case_bearing", n_bootstrap=1000, seed=7
    )
    gram_acc_est, gram_acc_ci_low, gram_acc_ci_high = compute_cluster_bootstrap_ci(
        sentence_stats, "gram_matches", "gram_decided", n_bootstrap=1000, seed=7
    )
    gram_all_est, gram_all_ci_low, gram_all_ci_high = compute_cluster_bootstrap_ci(
        sentence_stats, "gram_matches", "gram_bearing", n_bootstrap=1000, seed=7
    )
    gram_cov_est, gram_cov_ci_low, gram_cov_ci_high = compute_cluster_bootstrap_ci(
        sentence_stats, "gram_decided", "gram_bearing", n_bootstrap=1000, seed=7
    )

    strict_pct = (vow_strict_matches / total_tokens * 100.0) if total_tokens else 0.0
    sent_unv_pct = (sent_unv_exact / len(sentences) * 100.0) if sentences else 0.0

    # Summary by case source
    by_source_summary = {}
    for src, cnts in source_counts.items():
        cb = cnts["case_bearing"]
        cd = cnts["case_decided"]
        cm = cnts["case_matches"]
        gb = cnts["gram_bearing"]
        gd = cnts["gram_decided"]
        gm = cnts["gram_matches"]
        by_source_summary[src] = {
            "total_tokens": cnts["total_tokens"],
            "case_bearing_tokens": cb,
            "case_decided_tokens": cd,
            "case_matches": cm,
            "coverage_pct": round(cd / max(1, cb) * 100.0, 2) if cb else 0.0,
            "accuracy_decided_pct": round(cm / max(1, cd) * 100.0, 2) if cd else 0.0,
            "accuracy_all_pct": round(cm / max(1, cb) * 100.0, 2) if cb else 0.0,
            "share_of_decisions_pct": round(cd / max(1, total_case_decided) * 100.0, 2) if total_case_decided else 0.0,
            "gram_bearing_tokens": gb,
            "gram_decided_tokens": gd,
            "gram_matches": gm,
            "gram_coverage_pct": round(gd / max(1, gb) * 100.0, 2) if gb else 0.0,
            "gram_accuracy_decided_pct": round(gm / max(1, gd) * 100.0, 2) if gd else 0.0,
            "gram_accuracy_all_pct": round(gm / max(1, gb) * 100.0, 2) if gb else 0.0,
        }

    return {
        "num_sentences": len(sentences),
        "total_tokens": total_tokens,
        "total_case_bearing_tokens": total_case_bearing,
        "total_case_decided_tokens": total_case_decided,
        "total_gram_bearing_tokens": total_gram_bearing,
        "total_gram_decided_tokens": total_gram_decided,
        "unvowelled_exact_match_pct": round(unv_est, 2),
        "unvowelled_exact_match_ci95": [round(unv_ci_low, 2), round(unv_ci_high, 2)],
        "unvowelled_matches_count": unv_matches,
        "vowelled_exact_match_normalized_pct": round(vow_est, 2),
        "vowelled_exact_match_normalized_ci95": [round(vow_ci_low, 2), round(vow_ci_high, 2)],
        "vowelled_matches_normalized_count": vow_norm_matches,
        "vowelled_exact_match_strict_pct": round(strict_pct, 2),
        "vowelled_matches_strict_count": vow_strict_matches,
        "case_ending_coverage_pct": round(cov_est, 2),
        "case_ending_coverage_ci95": [round(cov_ci_low, 2), round(cov_ci_high, 2)],
        "case_ending_accuracy_decided_pct": round(case_dec_est, 2),
        "case_ending_accuracy_decided_ci95": [round(case_dec_ci_low, 2), round(case_dec_ci_high, 2)],
        "case_ending_accuracy_all_pct": round(case_est, 2),
        "case_ending_accuracy_all_ci95": [round(case_ci_low, 2), round(case_ci_high, 2)],
        "case_ending_matches_count": case_matches,
        "grammatical_case_coverage_pct": round(gram_cov_est, 2),
        "grammatical_case_coverage_ci95": [round(gram_cov_ci_low, 2), round(gram_cov_ci_high, 2)],
        "grammatical_case_accuracy_decided_pct": round(gram_acc_est, 2),
        "grammatical_case_accuracy_decided_ci95": [round(gram_acc_ci_low, 2), round(gram_acc_ci_high, 2)],
        "grammatical_case_accuracy_all_pct": round(gram_all_est, 2),
        "grammatical_case_accuracy_all_ci95": [round(gram_all_ci_low, 2), round(gram_all_ci_high, 2)],
        "grammatical_case_matches_count": total_gram_matches,
        "sentence_unvowelled_exact_match_pct": round(sent_unv_pct, 2),
        "sentence_unvowelled_exact_count": sent_unv_exact,
        "by_source_breakdown": by_source_summary,
        "top_20_errors": errors_list[:20],
    }


# ---------------------------------------------------------------------------
# Diacritizer Benchmark Evaluator (Fadel Val Set)
# ---------------------------------------------------------------------------

def evaluate_fadel_diacritizer_benchmark(
    val_txt_path: Path,
    realizer: FrameRealizer,
    parser: SentenceParser,
    arabic_letters: List[str],
    diacritic_classes: List[str],
    max_sentences: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Evaluates reader + realizer as an end-to-end Arabic diacritizer on Fadel val set.
    """
    logger.info(f"Loading Fadel val dataset from {val_txt_path}...")
    with open(val_txt_path, "r", encoding="utf-8") as f:
        gold_lines = [line.strip() for line in f if line.strip()]

    if max_sentences:
        gold_lines = gold_lines[:max_sentences]

    logger.info(f"Evaluating diacritization on {len(gold_lines)} Fadel validation sentences...")

    total_words = 0
    words_vowelled = 0

    # Accumulators for DER / WER calculation
    # Style: Fadel
    der_equal_case = 0
    der_not_equal_case = 0
    der_equal_nocase = 0
    der_not_equal_nocase = 0

    der_exc_equal_case = 0
    der_exc_not_equal_case = 0
    der_exc_equal_nocase = 0
    der_exc_not_equal_nocase = 0

    wer_equal_case = 0
    wer_not_equal_case = 0
    wer_equal_nocase = 0
    wer_not_equal_nocase = 0

    wer_exc_equal_case = 0
    wer_exc_not_equal_case = 0
    wer_exc_equal_nocase = 0
    wer_exc_not_equal_nocase = 0

    # Accumulators on the subset of words we vowel
    vow_words_total = 0
    vow_der_equal_case = 0
    vow_der_not_equal_case = 0
    vow_der_equal_nocase = 0
    vow_der_not_equal_nocase = 0

    vow_wer_equal_case = 0
    vow_wer_not_equal_case = 0
    vow_wer_equal_nocase = 0
    vow_wer_not_equal_nocase = 0

    errors_list: List[Dict[str, Any]] = []

    t0 = time.time()
    for l_idx, gold_line in enumerate(gold_lines):
        clean_gold = clear_fadel_line(gold_line, arabic_letters, diacritic_classes)
        raw_input = strip_diacritics(clean_gold)

        # Parse with reader into frames
        frames = parser.parse_sentence(raw_input, is_ud=False)

        # Realize vowelled text
        realized = realizer.realize_sentence(frames, canonical=False)
        pred_line = realized.vowelled
        clean_pred = clear_fadel_line(pred_line, arabic_letters, diacritic_classes)

        # Track word coverage
        pred_words = clean_pred.split()
        for w in pred_words:
            total_words += 1
            if any(c in diacritic_classes for c in w):
                words_vowelled += 1

        # Calculate character-level DER classes (with and without case ending)
        gold_classes_case = get_diacritics_classes(clean_gold, True, arabic_letters, diacritic_classes)
        pred_classes_case = get_diacritics_classes(clean_pred, True, arabic_letters, diacritic_classes)

        gold_classes_nocase = get_diacritics_classes(clean_gold, False, arabic_letters, diacritic_classes)
        pred_classes_nocase = get_diacritics_classes(clean_pred, False, arabic_letters, diacritic_classes)

        # Align length if minor tokenization disparity
        n_char = min(len(gold_classes_case), len(pred_classes_case))
        for c_i in range(n_char):
            gc = gold_classes_case[c_i]
            pc = pred_classes_case[c_i]
            gnc = gold_classes_nocase[c_i]
            pnc = pred_classes_nocase[c_i]

            # With case ending (including no diac)
            der_equal_case += (gc == pc)
            der_not_equal_case += (gc != pc)

            # Without case ending (including no diac)
            der_equal_nocase += (gnc == pnc)
            der_not_equal_nocase += (gnc != pnc)

            # Excluding no diacritic
            if gc != 0:
                der_exc_equal_case += (gc == pc)
                der_exc_not_equal_case += (gc != pc)
            if gnc != 0:
                der_exc_equal_nocase += (gnc == pnc)
                der_exc_not_equal_nocase += (gnc != pnc)

        # Word-level WER calculation
        gold_word_tokens = clean_gold.split()
        pred_word_tokens = clean_pred.split()
        n_w = min(len(gold_word_tokens), len(pred_word_tokens))

        for w_i in range(n_w):
            gw = gold_word_tokens[w_i]
            pw = pred_word_tokens[w_i]

            gw_cls_case = get_diacritics_classes(gw, True, arabic_letters, diacritic_classes)
            pw_cls_case = get_diacritics_classes(pw, True, arabic_letters, diacritic_classes)
            gw_cls_nocase = get_diacritics_classes(gw, False, arabic_letters, diacritic_classes)
            pw_cls_nocase = get_diacritics_classes(pw, False, arabic_letters, diacritic_classes)

            # Check if this word was vowelled by our realizer
            is_pw_vow = any(c in diacritic_classes for c in pw)
            if is_pw_vow:
                vow_words_total += 1
                if gw_cls_case and pw_cls_case and len(gw_cls_case) == len(pw_cls_case):
                    for gc, pc, gnc, pnc in zip(gw_cls_case, pw_cls_case, gw_cls_nocase, pw_cls_nocase):
                        vow_der_equal_case += (gc == pc)
                        vow_der_not_equal_case += (gc != pc)
                        vow_der_equal_nocase += (gnc == pnc)
                        vow_der_not_equal_nocase += (gnc != pnc)

                    vow_match_case = (gw_cls_case == pw_cls_case)
                    vow_wer_equal_case += vow_match_case
                    vow_wer_not_equal_case += not vow_match_case

                    vow_match_nocase = (gw_cls_nocase == pw_cls_nocase)
                    vow_wer_equal_nocase += vow_match_nocase
                    vow_wer_not_equal_nocase += not vow_match_nocase
                else:
                    vow_wer_not_equal_case += 1
                    vow_wer_not_equal_nocase += 1
                    vow_der_not_equal_case += max(len(gw_cls_case), len(pw_cls_case))
                    vow_der_not_equal_nocase += max(len(gw_cls_nocase), len(pw_cls_nocase))

            # Global Fadel benchmark accounting
            if gw_cls_case and pw_cls_case and len(gw_cls_case) == len(pw_cls_case):
                w_match_case = (gw_cls_case == pw_cls_case)
                wer_equal_case += w_match_case
                wer_not_equal_case += not w_match_case

                w_exc_match_case = all(
                    gc == pc for gc, pc in zip(gw_cls_case, pw_cls_case) if gc != 0
                )
                wer_exc_equal_case += w_exc_match_case
                wer_exc_not_equal_case += not w_exc_match_case

                # No-case ending WER
                w_match_nocase = (gw_cls_nocase == pw_cls_nocase)
                wer_equal_nocase += w_match_nocase
                wer_not_equal_nocase += not w_match_nocase

                w_exc_match_nocase = all(
                    gc == pc for gc, pc in zip(gw_cls_nocase, pw_cls_nocase) if gc != 0
                )
                wer_exc_equal_nocase += w_exc_match_nocase
                wer_exc_not_equal_nocase += not w_exc_match_nocase

                if not w_match_case and len(errors_list) < 30:
                    errors_list.append({
                        "line_idx": l_idx,
                        "gold_word": gw,
                        "pred_word": pw,
                        "raw_word": strip_diacritics(gw),
                    })
            else:
                wer_not_equal_case += 1
                wer_not_equal_nocase += 1

        if (l_idx + 1) % 500 == 0:
            logger.info(f"Processed {l_idx + 1} / {len(gold_lines)} Fadel validation sentences...")

    elapsed = time.time() - t0

    der_with_case = round(der_not_equal_case / max(1, der_equal_case + der_not_equal_case) * 100.0, 2)
    der_without_case = round(der_not_equal_nocase / max(1, der_equal_nocase + der_not_equal_nocase) * 100.0, 2)
    der_exc_case = round(der_exc_not_equal_case / max(1, der_exc_equal_case + der_exc_not_equal_case) * 100.0, 2)
    der_exc_nocase = round(der_exc_not_equal_nocase / max(1, der_exc_equal_nocase + der_exc_not_equal_nocase) * 100.0, 2)

    wer_with_case = round(wer_not_equal_case / max(1, wer_equal_case + wer_not_equal_case) * 100.0, 2)
    wer_without_case = round(wer_not_equal_nocase / max(1, wer_equal_nocase + wer_not_equal_nocase) * 100.0, 2)
    wer_exc_case = round(wer_exc_not_equal_case / max(1, wer_exc_equal_case + wer_exc_not_equal_case) * 100.0, 2)
    wer_exc_nocase = round(wer_exc_not_equal_nocase / max(1, wer_exc_equal_nocase + wer_exc_not_equal_nocase) * 100.0, 2)

    coverage = round(words_vowelled / max(1, total_words) * 100.0, 2)

    # Subset metrics on words we actually vowel
    vow_der_with_case = round(vow_der_not_equal_case / max(1, vow_der_equal_case + vow_der_not_equal_case) * 100.0, 2)
    vow_der_without_case = round(vow_der_not_equal_nocase / max(1, vow_der_equal_nocase + vow_der_not_equal_nocase) * 100.0, 2)
    vow_wer_with_case = round(vow_wer_not_equal_case / max(1, vow_wer_equal_case + vow_wer_not_equal_case) * 100.0, 2)
    vow_wer_without_case = round(vow_wer_not_equal_nocase / max(1, vow_wer_equal_nocase + vow_wer_not_equal_nocase) * 100.0, 2)

    # Published baselines from existing_systems/*/der_wer_statistics.txt
    published_baselines = {
        "Shakkala": {
            "coverage_pct": 100.0,
            "der_with_case_inc": 3.73,
            "der_without_case_inc": 2.88,
            "wer_with_case_inc": 11.19,
            "wer_without_case_inc": 6.53,
        },
        "Mishkal": {
            "coverage_pct": 100.0,
            "der_with_case_inc": 16.09,
            "der_without_case_inc": 13.78,
            "wer_with_case_inc": 39.78,
            "wer_without_case_inc": 26.42,
        },
        "Harakat": {
            "coverage_pct": 100.0,
            "der_with_case_inc": 18.37,
            "der_without_case_inc": 17.03,
            "wer_with_case_inc": 41.83,
            "wer_without_case_inc": 32.03,
        },
        "Farasa": {
            "coverage_pct": 100.0,
            "der_with_case_inc": 21.43,
            "der_without_case_inc": 23.93,
            "wer_with_case_inc": 58.88,
            "wer_without_case_inc": 53.13,
        },
        "Madamira": {
            "coverage_pct": 100.0,
            "der_with_case_inc": 34.38,
            "der_without_case_inc": 29.94,
            "wer_with_case_inc": 76.58,
            "wer_without_case_inc": 59.07,
        },
    }

    return {
        "dataset": "Fadel et al. (2019) Tashkeela Benchmark (dataset/val.txt)",
        "total_sentences": len(gold_lines),
        "total_words": total_words,
        "words_vowelled": words_vowelled,
        "coverage_pct": coverage,
        "on_words_we_vowel": {
            "words_evaluated": vow_words_total,
            "der_with_case_pct": vow_der_with_case,
            "der_without_case_pct": vow_der_without_case,
            "wer_with_case_pct": vow_wer_with_case,
            "wer_without_case_pct": vow_wer_without_case,
        },
        "all_words_standard_fadel": {
            "words_evaluated": total_words,
            "words_vowelled": words_vowelled,
            "coverage_pct": coverage,
            "der_with_case_inc_no_diac_pct": der_with_case,
            "der_without_case_inc_no_diac_pct": der_without_case,
            "der_with_case_exc_no_diac_pct": der_exc_case,
            "der_without_case_exc_no_diac_pct": der_exc_nocase,
            "wer_with_case_inc_no_diac_pct": wer_with_case,
            "wer_without_case_inc_no_diac_pct": wer_without_case,
            "wer_with_case_exc_no_diac_pct": wer_exc_case,
            "wer_without_case_exc_no_diac_pct": wer_exc_nocase,
        },
        "benchmark_context": (
            "Published systems vowel 100% of words using statistical/neural sequence models. "
            "EZMO vowels only words where grammatical syntax and morphology are verified by classical rules."
        ),
        "published_baselines_reference": published_baselines,
        "elapsed_sec": round(elapsed, 2),
        "words_per_sec": round(total_words / max(0.01, elapsed), 1),
        "top_20_errors": errors_list[:20],
    }


# ---------------------------------------------------------------------------
# Main Execution Suite
# ---------------------------------------------------------------------------

def run_w2_suite():
    t_start = time.time()
    git_hash = get_git_commit_hash()
    logger.info(f"=== Starting Task 13 Step W2R Evaluation. Commit: {git_hash} ===")

    # Load existing W2 results for side-by-side comparison
    old_w2_data = None
    if RESULTS_JSON.exists():
        try:
            with open(RESULTS_JSON, "r", encoding="utf-8") as f:
                old_w2_data = json.load(f)
        except Exception as e:
            logger.warning(f"Could not load previous W2 results: {e}")

    # Initialize components
    realizer = FrameRealizer()
    parser = SentenceParser()
    slot_filler = SlotFiller()
    opener_detector = OpenerDetector()

    # Load PADT dev sentences
    logger.info(f"Loading PADT dev from: {DEV_CONLLU}")
    sentences = parse_vocalized_conllu(DEV_CONLLU)
    logger.info(f"Loaded {len(sentences)} PADT dev sentences.")

    # 1. Round Trip A: Gold Frames (with gold leak removed)
    res_a = evaluate_round_trip(
        sentences, realizer, setting="A", slot_filler=slot_filler, opener_detector=opener_detector
    )

    # 2. Round Trip B: Reader Frames (with reader per-word cases utilized)
    res_b = evaluate_round_trip(
        sentences, realizer, setting="B", parser=parser
    )

    # Calculate Gap A - B
    gap_a_minus_b = {
        "unvowelled_exact_match_gap_pct": round(res_a["unvowelled_exact_match_pct"] - res_b["unvowelled_exact_match_pct"], 2),
        "vowelled_exact_match_normalized_gap_pct": round(res_a["vowelled_exact_match_normalized_pct"] - res_b["vowelled_exact_match_normalized_pct"], 2),
        "case_ending_accuracy_all_gap_pct": round(res_a["case_ending_accuracy_all_pct"] - res_b["case_ending_accuracy_all_pct"], 2),
        "case_ending_accuracy_decided_gap_pct": round(res_a["case_ending_accuracy_decided_pct"] - res_b["case_ending_accuracy_decided_pct"], 2),
        "sentence_unvowelled_exact_gap_pct": round(res_a["sentence_unvowelled_exact_match_pct"] - res_b["sentence_unvowelled_exact_match_pct"], 2),
    }

    # 3. Diacritizer Benchmark (Fadel val set)
    arabic_letters, diacritic_classes = load_fadel_constants()
    res_fadel = evaluate_fadel_diacritizer_benchmark(
        FADEL_VAL_TXT, realizer, parser, arabic_letters, diacritic_classes
    )

    # Build Side-by-Side Comparison (Old W2 vs New W2R)
    old_a = old_w2_data.get("round_trip_a_gold_frames", {}) if old_w2_data else {}
    old_b = old_w2_data.get("round_trip_b_reader_frames", {}) if old_w2_data else {}
    side_by_side = {
        "round_trip_a_gold_frames": {
            "unvowelled_exact_match_pct": {
                "old_w2": old_a.get("unvowelled_exact_match_pct", 91.53),
                "new_w2r": res_a["unvowelled_exact_match_pct"],
            },
            "vowelled_exact_match_normalized_pct": {
                "old_w2": old_a.get("vowelled_exact_match_normalized_pct", 78.75),
                "new_w2r": res_a["vowelled_exact_match_normalized_pct"],
            },
            "case_ending_accuracy_all_pct": {
                "old_w2": old_a.get("case_ending_accuracy_all_pct", 84.57),
                "new_w2r": res_a["case_ending_accuracy_all_pct"],
            },
            "case_ending_accuracy_decided_pct": {
                "old_w2": old_a.get("case_ending_accuracy_decided_pct", 90.85),
                "new_w2r": res_a["case_ending_accuracy_decided_pct"],
            },
            "case_ending_coverage_pct": {
                "old_w2": old_a.get("case_ending_coverage_pct", 93.09),
                "new_w2r": res_a["case_ending_coverage_pct"],
            },
        },
        "round_trip_b_reader_frames": {
            "unvowelled_exact_match_pct": {
                "old_w2": old_b.get("unvowelled_exact_match_pct", 86.54),
                "new_w2r": res_b["unvowelled_exact_match_pct"],
            },
            "vowelled_exact_match_normalized_pct": {
                "old_w2": old_b.get("vowelled_exact_match_normalized_pct", 16.88),
                "new_w2r": res_b["vowelled_exact_match_normalized_pct"],
            },
            "case_ending_accuracy_all_pct": {
                "old_w2": old_b.get("case_ending_accuracy_all_pct", 18.74),
                "new_w2r": res_b["case_ending_accuracy_all_pct"],
            },
            "case_ending_accuracy_decided_pct": {
                "old_w2": old_b.get("case_ending_accuracy_decided_pct", 26.90),
                "new_w2r": res_b["case_ending_accuracy_decided_pct"],
            },
            "case_ending_coverage_pct": {
                "old_w2": old_b.get("case_ending_coverage_pct", 69.67),
                "new_w2r": res_b["case_ending_coverage_pct"],
            },
        },
    }

    t_total = time.time() - t_start
    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = round(peak_rss_kb / 1024.0, 2)

    logger.info(f"=== Completed W2R Evaluation in {t_total:.2f}s! Peak RSS: {peak_rss_mb} MB ===")

    output_payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "task": "Task 13 Step W2R: Sentence Realizer and Round Trip (Leak Fixed)",
        "git_commit_hash": git_hash,
        "round_trip_a_gold_frames": res_a,
        "round_trip_b_reader_frames": res_b,
        "gap_a_minus_b": gap_a_minus_b,
        "diacritizer_benchmark_fadel_val": res_fadel,
        "side_by_side_w2_vs_w2r": side_by_side,
        "resources": {
            "elapsed_seconds": round(t_total, 2),
            "peak_rss_mb": peak_rss_mb,
            "peak_rss_limit_mb": 3500.0,
            "within_limit": bool(peak_rss_mb < 3500.0),
        },
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    logger.info(f"Results successfully saved to: {RESULTS_JSON}")


if __name__ == "__main__":
    run_w2_suite()

"""
Task 16 Step U2: Full Arabic Diacritizer Evaluation Suite (Fadel val).

Evaluates end-to-end full diacritization on the Fadel et al. (2019) Tashkeela validation set
(2,500 sentences, 102,336 words) across three experimental conditions:
  Row (a): CAMeL MLE disambiguator `diac` alone (its own guessed endings).
  Row (b): CAMeL stems + Q2 hybrid reader case endings (all words) + reader verbal mood.
  Row (c): Row (b) with endings applied only when hybrid confidence >= 0.7 (else CAMeL's).

Computes standard Tashkeela metrics:
  - DER (with case, without case; including no diacritic, excluding no diacritic)
  - WER (with case, without case; including no diacritic, excluding no diacritic)
  - Word coverage (% vowelled)
  - Unanalyzable words count
  - 20 error sentences per row with word alignments

Outputs:
  - projects/arabic-lm/results/generate/full_diacritizer_val_eval.json
  - reports/2026-11-22_16-U2.md
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import pickle
import re
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Import Fadel helpers
FADEL_HELPERS_DIR = PROJECT_DIR / "data" / "external" / "fadel" / "helpers"
if str(FADEL_HELPERS_DIR) not in sys.path:
    sys.path.insert(0, str(FADEL_HELPERS_DIR))

from diacritization_stat import clear_line, get_diacritics_classes
from generate.eval_frame_realizer import load_fadel_constants
from generate.eval_hybrid_realizer import compute_hybrid_case_decisions
from generate.eval_word_realizer import strip_diacritics
from structure.analyze import analyze_words, get_disambiguator
from structure.case_assignment import CaseAssigner
from structure.clause_type import ClauseTypeDetector
from structure.openers import OpenerDetector
from structure.segmenter import StructureSegmenter
from structure.slots import SlotFiller

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_full_diacritizer")

FADEL_VAL_TXT = PROJECT_DIR / "data" / "external" / "fadel" / "dataset" / "val.txt"
CACHE_MODEL_PKL = PROJECT_DIR / "data" / "cache" / "hybrid_case_model.pkl"
RESULTS_JSON = PROJECT_DIR / "results" / "generate" / "full_diacritizer_val_eval.json"
RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)

ENCLITIC_LEN = {
    "3ms_poss": 1, "3fs_poss": 2, "3mp_poss": 2, "3fp_poss": 2, "3d_poss": 3,
    "2ms_poss": 1, "2fs_poss": 1, "2mp_poss": 2, "2fp_poss": 2, "2d_poss": 3,
    "1p_poss": 2, "1s_poss": 1,
}

PUBLISHED_SYSTEMS_REFERENCE = {
    "shakkala": {
        "der_with_case_inc": 3.73, "der_without_case_inc": 2.88,
        "der_with_case_exc": 4.36, "der_without_case_exc": 3.33,
        "wer_with_case_inc": 11.19, "wer_without_case_inc": 6.53,
        "wer_with_case_exc": 10.89, "wer_without_case_exc": 6.37,
    },
    "mishkal": {
        "der_with_case_inc": 16.09, "der_without_case_inc": 13.78,
        "der_with_case_exc": 17.59, "der_without_case_exc": 14.22,
        "wer_with_case_inc": 39.78, "wer_without_case_inc": 26.42,
        "wer_with_case_exc": 35.63, "wer_without_case_exc": 21.92,
    },
    "harakat": {
        "der_with_case_inc": 18.37, "der_without_case_inc": 17.03,
        "der_with_case_exc": 20.64, "der_without_case_exc": 18.55,
        "wer_with_case_inc": 41.83, "wer_without_case_inc": 32.03,
        "wer_with_case_exc": 38.33, "wer_without_case_exc": 28.29,
    },
    "farasa": {
        "der_with_case_inc": 21.43, "der_without_case_inc": 23.93,
        "der_with_case_exc": 24.90, "der_without_case_exc": 27.55,
        "wer_with_case_inc": 58.88, "wer_without_case_inc": 53.13,
        "wer_with_case_exc": 57.28, "wer_without_case_exc": 51.84,
    },
    "madamira": {
        "der_with_case_inc": 34.38, "der_without_case_inc": 29.94,
        "der_with_case_exc": 40.03, "der_without_case_exc": 33.87,
        "wer_with_case_inc": 76.58, "wer_without_case_inc": 59.07,
        "wer_with_case_exc": 75.39, "wer_without_case_exc": 57.22,
    },
}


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


def transfer_diacritics_dp(raw_word: str, diac_word: str, arabic_letters: List[str], diacritic_classes: List[str]) -> str:
    """
    Transfers diacritics from diac_word onto raw_word's consonants via DP alignment.
    Guarantees exact character-by-character alignment with raw_word rasm.
    """
    diac_word = re.sub(r"[\u0670\u0671\u0640]", "", diac_word)
    diac_units = []
    i = 0
    while i < len(diac_word):
        c = diac_word[i]
        d = ""
        while i + 1 < len(diac_word) and diac_word[i + 1] in diacritic_classes:
            d += diac_word[i + 1]
            i += 1
        diac_units.append((c, d))
        i += 1

    raw_chars = [c for c in raw_word if c in arabic_letters]
    diac_chars = [c for c, _ in diac_units]

    sm = difflib.SequenceMatcher(None, raw_chars, diac_chars)
    result = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for r_c, (_, d) in zip(raw_chars[i1:i2], diac_units[j1:j2]):
                result.append(r_c + d)
        elif tag == "replace":
            for k in range(max(i2 - i1, j2 - j1)):
                r_c = raw_chars[i1 + k] if i1 + k < i2 else None
                d_c, d = diac_units[j1 + k] if j1 + k < j2 else (None, "")
                if r_c is not None:
                    result.append(r_c + d)
        elif tag == "insert":
            pass
        elif tag == "delete":
            for r_c in raw_chars[i1:i2]:
                result.append(r_c)

    return "".join(result)


def apply_case_ending(w_raw: str, w_diac: str, top: dict, target_case: str, diacritic_classes: List[str]) -> str:
    """
    Replaces the case ending on w_diac with the target grammatical case predicted by the reader.
    Handles diptotes, dual/sound plurals, maqsur/manqus, and tanwin preservation.
    """
    enc0 = top.get("enc0", "0")
    pos = top.get("pos", "unk")
    is_case_bearing = pos in ("noun", "adj", "noun_prop", "num", "noun_quant")
    if not is_case_bearing:
        return w_diac

    # 1. Dual and sound plurals (ending in ين, ون, ان) inflect via consonants, not nun short vowel
    if w_raw.endswith(("ين", "ون", "ان")):
        return w_diac

    # 2. Maqsur nouns ending in alif maqsurah (ى) take estimated (taqdiri) vowels
    if w_raw.endswith("ى"):
        return w_diac

    units = []
    i = 0
    while i < len(w_diac):
        c = w_diac[i]
        d = ""
        while i + 1 < len(w_diac) and w_diac[i + 1] in diacritic_classes:
            d += w_diac[i + 1]
            i += 1
        units.append({"c": c, "d": d})
        i += 1

    if not units:
        return w_diac

    is_def = (top.get("prc0") == "Al_det" or top.get("stt") == "d" or w_raw.startswith("ال"))
    is_cons = (top.get("stt") == "c")
    is_diptote = (top.get("diptote") in (True, "y", "1") or "diptote" in str(top.get("pattern", "")) or pos == "noun_prop")

    c_lower = target_case.lower()
    if enc0 not in ("0", "na", None, ""):
        # Enclitic noun: case sits on the letter before enclitic
        enc_len = ENCLITIC_LEN.get(enc0, 1)
        base_letter_idx = max(0, len(units) - enc_len - 1)
        vowel = "\u064F" if c_lower in ("nom", "n", "marfu") else ("\u064E" if c_lower in ("acc", "a", "mansub") else "\u0650")

        cur_d = units[base_letter_idx]["d"]
        shadda = "\u0651" if "\u0651" in cur_d else ""
        units[base_letter_idx]["d"] = shadda + vowel

        # Enclitic 3rd person pronoun vowel harmony
        if enc0.startswith("3m") or enc0.startswith("3f") or enc0.startswith("3d"):
            h_idx = len(units) - enc_len
            if units[h_idx]["c"] == "ه":
                h_vowel = "\u0650" if c_lower in ("gen", "g", "majrur") else "\u064F"
                units[h_idx]["d"] = h_vowel
    else:
        # Non-enclitic noun
        base_letter_idx = len(units) - 1
        has_acc_alif = (w_raw.endswith("ا") and len(units) > 1 and not is_def and not is_cons)
        if has_acc_alif:
            base_letter_idx = len(units) - 2

        cur_d = units[base_letter_idx]["d"]
        shadda = "\u0651" if "\u0651" in cur_d else ""
        model_had_tanwin = any(t in cur_d for t in ("\u064B", "\u064C", "\u064D"))

        use_tanwin = False
        if not is_def and not is_cons and not is_diptote:
            use_tanwin = model_had_tanwin or has_acc_alif

        if is_diptote and not is_def and not is_cons:
            vowel = "\u064F" if c_lower in ("nom", "n", "marfu") else "\u064E"
        elif use_tanwin:
            if c_lower in ("nom", "n", "marfu"):
                vowel = "\u064C"
            elif c_lower in ("acc", "a", "mansub"):
                vowel = "\u064B"
            else:
                vowel = "\u064D"
        else:
            if c_lower in ("nom", "n", "marfu"):
                vowel = "\u064F"
            elif c_lower in ("acc", "a", "mansub"):
                vowel = "\u064E"
            else:
                vowel = "\u0650"

        units[base_letter_idx]["d"] = shadda + vowel

    return "".join(u["c"] + u["d"] for u in units)

    return "".join(u["c"] + u["d"] for u in units)


def apply_mood_ending(w_raw: str, w_diac: str, top: dict, decided_mood: str, diacritic_classes: List[str]) -> str:
    """
    Applies grammatical mood ending to imperfect verbs when determined by the reader.
    """
    pos = top.get("pos", "unk")
    asp = top.get("asp", "na")
    if pos != "verb" or asp not in ("i", "imp"):
        return w_diac

    units = []
    i = 0
    while i < len(w_diac):
        c = w_diac[i]
        d = ""
        while i + 1 < len(w_diac) and w_diac[i + 1] in diacritic_classes:
            d += w_diac[i + 1]
            i += 1
        units.append({"c": c, "d": d})
        i += 1

    if not units:
        return w_diac

    vowel = "\u064E" if decided_mood == "sub" else ("\u0652" if decided_mood == "jus" else "\u064F")
    enc0 = top.get("enc0", "0")
    if enc0 not in ("0", "na", None, ""):
        enc_len = ENCLITIC_LEN.get(enc0, 1)
        base_letter_idx = max(0, len(units) - enc_len - 1)
    else:
        base_letter_idx = len(units) - 1

    cur_d = units[base_letter_idx]["d"]
    shadda = "\u0651" if "\u0651" in cur_d else ""
    units[base_letter_idx]["d"] = shadda + vowel
    return "".join(u["c"] + u["d"] for u in units)


def compute_standard_fadel_metrics(
    gold_lines: List[str],
    pred_lines: List[str],
    arabic_letters: List[str],
    diacritic_classes: List[str],
) -> Dict[str, Any]:
    """
    Computes standard Fadel et al. benchmark metrics for DER, WER, and word coverage.
    """
    total_words = 0
    vowelled_words = 0

    # Accumulators for DER
    der_counts = {
        ("with_case", "inc"): {"eq": 0, "neq": 0},
        ("without_case", "inc"): {"eq": 0, "neq": 0},
        ("with_case", "exc"): {"eq": 0, "neq": 0},
        ("without_case", "exc"): {"eq": 0, "neq": 0},
    }

    # Accumulators for WER
    wer_counts = {
        ("with_case", "inc"): {"eq": 0, "neq": 0},
        ("without_case", "inc"): {"eq": 0, "neq": 0},
        ("with_case", "exc"): {"eq": 0, "neq": 0},
        ("without_case", "exc"): {"eq": 0, "neq": 0},
    }

    error_sentences = []

    for s_idx, (lg, lp) in enumerate(zip(gold_lines, pred_lines)):
        cg = clear_line(lg, arabic_letters, diacritic_classes)
        cp = clear_line(lp, arabic_letters, diacritic_classes)

        g_words = cg.split()
        p_words = cp.split()
        assert len(g_words) == len(p_words), f"Word count mismatch at line {s_idx}: {len(g_words)} vs {len(p_words)}"

        # Coverage
        for pw in p_words:
            total_words += 1
            if any(c in diacritic_classes for c in pw):
                vowelled_words += 1

        # Calculate character-level DER classes
        gc_case = get_diacritics_classes(cg, True, arabic_letters, diacritic_classes, "Fadel")
        pc_case = get_diacritics_classes(cp, True, arabic_letters, diacritic_classes, "Fadel")
        gc_nocase = get_diacritics_classes(cg, False, arabic_letters, diacritic_classes, "Fadel")
        pc_nocase = get_diacritics_classes(cp, False, arabic_letters, diacritic_classes, "Fadel")

        assert len(gc_case) == len(pc_case), f"Char class length mismatch at line {s_idx}"

        # Update DER
        for g_c, p_c in zip(gc_case, pc_case):
            # inc
            der_counts[("with_case", "inc")]["eq"] += (g_c == p_c)
            der_counts[("with_case", "inc")]["neq"] += (g_c != p_c)
            # exc
            if g_c != 0:
                der_counts[("with_case", "exc")]["eq"] += (g_c == p_c)
                der_counts[("with_case", "exc")]["neq"] += (g_c != p_c)

        for g_c, p_c in zip(gc_nocase, pc_nocase):
            if g_c == -1 and p_c == -1:
                continue
            # inc
            der_counts[("without_case", "inc")]["eq"] += (g_c == p_c)
            der_counts[("without_case", "inc")]["neq"] += (g_c != p_c)
            # exc
            if g_c != 0:
                der_counts[("without_case", "exc")]["eq"] += (g_c == p_c)
                der_counts[("without_case", "exc")]["neq"] += (g_c != p_c)

        # Update WER
        sentence_has_error = False
        mismatched_words = []

        for w_i, (gw, pw) in enumerate(zip(g_words, p_words)):
            gw_case = get_diacritics_classes(gw, True, arabic_letters, diacritic_classes, "Fadel")
            pw_case = get_diacritics_classes(pw, True, arabic_letters, diacritic_classes, "Fadel")
            gw_nocase = get_diacritics_classes(gw, False, arabic_letters, diacritic_classes, "Fadel")
            pw_nocase = get_diacritics_classes(pw, False, arabic_letters, diacritic_classes, "Fadel")

            if not gw_case:
                continue

            # (with_case, inc)
            m_case_inc = (gw_case == pw_case)
            wer_counts[("with_case", "inc")]["eq"] += m_case_inc
            wer_counts[("with_case", "inc")]["neq"] += not m_case_inc
            if not m_case_inc:
                sentence_has_error = True
                mismatched_words.append({
                    "word_idx": w_i,
                    "raw": strip_diacritics(gw),
                    "gold": gw,
                    "pred": pw,
                })

            # (without_case, inc)
            m_nocase_inc = (gw_nocase == pw_nocase)
            wer_counts[("without_case", "inc")]["eq"] += m_nocase_inc
            wer_counts[("without_case", "inc")]["neq"] += not m_nocase_inc

            # (with_case, exc)
            gw_case_exc = [c for c in gw_case if c != 0]
            pw_case_exc = [p for g, p in zip(gw_case, pw_case) if g != 0]
            m_case_exc = (gw_case_exc == pw_case_exc)
            wer_counts[("with_case", "exc")]["eq"] += m_case_exc
            wer_counts[("with_case", "exc")]["neq"] += not m_case_exc

            # (without_case, exc)
            gw_nocase_exc = [c for c in gw_nocase if c != 0 and c != -1]
            pw_nocase_exc = [p for g, p in zip(gw_nocase, pw_nocase) if g != 0 and g != -1]
            m_nocase_exc = (gw_nocase_exc == pw_nocase_exc)
            wer_counts[("without_case", "exc")]["eq"] += m_nocase_exc
            wer_counts[("without_case", "exc")]["neq"] += not m_nocase_exc

        if sentence_has_error and len(error_sentences) < 20:
            error_sentences.append({
                "sentence_idx": s_idx,
                "raw_sentence": strip_diacritics(cg),
                "gold_sentence": cg,
                "pred_sentence": cp,
                "mismatches": mismatched_words[:5],
            })

    def calc_rate(counts: Dict[str, int]) -> float:
        eq = counts["eq"]
        neq = counts["neq"]
        return round(neq / max(1, eq + neq) * 100.0, 2)

    coverage = round(vowelled_words / max(1, total_words) * 100.0, 2)

    return {
        "total_words": total_words,
        "vowelled_words": vowelled_words,
        "word_coverage_pct": coverage,
        "der": {
            "with_case_inc_no_diac": calc_rate(der_counts[("with_case", "inc")]),
            "without_case_inc_no_diac": calc_rate(der_counts[("without_case", "inc")]),
            "with_case_exc_no_diac": calc_rate(der_counts[("with_case", "exc")]),
            "without_case_exc_no_diac": calc_rate(der_counts[("without_case", "exc")]),
        },
        "wer": {
            "with_case_inc_no_diac": calc_rate(wer_counts[("with_case", "inc")]),
            "without_case_inc_no_diac": calc_rate(wer_counts[("without_case", "inc")]),
            "with_case_exc_no_diac": calc_rate(wer_counts[("with_case", "exc")]),
            "without_case_exc_no_diac": calc_rate(wer_counts[("without_case", "exc")]),
        },
        "error_examples_20": error_sentences,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate full Arabic diacritizer on Fadel val benchmark.")
    parser.add_argument("--max-sentences", type=int, default=None, help="Maximum sentences to process (default: all 2,500)")
    args = parser.parse_args()

    t0 = time.time()
    logger.info("==================================================================")
    logger.info("TASK 16 STEP U2: FULL ARABIC DIACRITIZER ON FADEL VAL")
    logger.info("==================================================================")

    # 1. Load Constants
    arabic_letters, diacritic_classes = load_fadel_constants()
    mle = get_disambiguator()

    # 2. Load Hybrid Classifier Model
    logger.info(f"Loading hybrid case classifier model from {CACHE_MODEL_PKL}...")
    with open(CACHE_MODEL_PKL, "rb") as f:
        saved = pickle.load(f)
    clf = saved["clf"]
    vec = saved["vec"]
    classes = list(clf.classes_)

    # 3. Initialize Rule Engines
    case_assigner = CaseAssigner()
    slot_filler = SlotFiller()
    opener_detector = OpenerDetector()
    clause_detector = ClauseTypeDetector()
    segmenter = StructureSegmenter()

    # 4. Load Fadel Val Dataset
    logger.info(f"Loading Fadel val set from {FADEL_VAL_TXT}...")
    with open(FADEL_VAL_TXT, "r", encoding="utf-8") as f:
        all_lines = [line.strip() for line in f if line.strip()]

    if args.max_sentences is not None:
        all_lines = all_lines[:args.max_sentences]
    logger.info(f"Processing {len(all_lines)} validation sentences...")

    # 5. Pipeline Execution
    preds_a = []
    preds_b = []
    preds_c = []
    gold_cleaned_lines = []

    total_words_stream = 0
    unanalyzable_words_count = 0

    for l_idx, gold_line in enumerate(all_lines):
        cg = clear_line(gold_line, arabic_letters, diacritic_classes)
        raw = strip_diacritics(cg)
        words_raw = raw.split()
        if not words_raw:
            continue

        gold_cleaned_lines.append(cg)
        total_words_stream += len(words_raw)

        # Disambiguate with CAMeL MLE
        dis = mle.disambiguate(words_raw)
        analyses = analyze_words(words_raw, top_k=4)

        # Synthetic sentence for reader
        tok_list = [
            {"id": i + 1, "form": tok, "lemma": tok, "upos": "NOUN", "feats": {}, "head": 0, "deprel": "root"}
            for i, tok in enumerate(words_raw)
        ]
        synth_sent = {"tokens": tok_list, "mwt": {}}
        tok_to_surf = {i + 1: i for i in range(len(words_raw))}

        # Case decisions: hybrid_all and hybrid_conf_0.7
        decs_all = compute_hybrid_case_decisions(
            synth_sent, analyses, tok_to_surf, "hybrid_all",
            case_assigner, slot_filler, opener_detector, clause_detector, clf, vec, classes
        )
        decs_conf = compute_hybrid_case_decisions(
            synth_sent, analyses, tok_to_surf, "hybrid_conf_0.7",
            case_assigner, slot_filler, opener_detector, clause_detector, clf, vec, classes
        )

        # Verbal mood from segmenter
        seg_res = segmenter.segment_sentence(analyses)
        mood_by_idx = {
            i: rec.get("decided_mood")
            for i, rec in enumerate(seg_res["words"])
            if rec.get("decided_mood")
        }

        words_a = []
        words_b = []
        words_c = []

        for i, (w, d) in enumerate(zip(words_raw, dis)):
            if not d.analyses or d.analyses[0].analysis.get("pos") in (None, "unk"):
                unanalyzable_words_count += 1
                words_a.append(w)
                words_b.append(w)
                words_c.append(w)
                continue

            top = d.analyses[0].analysis
            diac = top.get("diac") or w
            aligned_a = transfer_diacritics_dp(w, diac, arabic_letters, diacritic_classes)
            words_a.append(aligned_a)

            # Row B: hybrid all words + reader mood
            w_b = aligned_a
            dec_b = decs_all.get(i + 1)
            if dec_b and dec_b.decided_case:
                w_b = apply_case_ending(w, w_b, top, dec_b.decided_case, diacritic_classes)
            if i in mood_by_idx:
                w_b = apply_mood_ending(w, w_b, top, mood_by_idx[i], diacritic_classes)
            words_b.append(w_b)

            # Row C: hybrid conf >= 0.7 + reader mood
            w_c = aligned_a
            dec_c = decs_conf.get(i + 1)
            if dec_c and dec_c.decided_case:
                w_c = apply_case_ending(w, w_c, top, dec_c.decided_case, diacritic_classes)
            if i in mood_by_idx:
                w_c = apply_mood_ending(w, w_c, top, mood_by_idx[i], diacritic_classes)
            words_c.append(w_c)

        preds_a.append(" ".join(words_a))
        preds_b.append(" ".join(words_b))
        preds_c.append(" ".join(words_c))

        if (l_idx + 1) % 500 == 0 or (l_idx + 1) == len(all_lines):
            logger.info(f"Processed {l_idx + 1} / {len(all_lines)} sentences...")

    # 6. Compute Benchmark Metrics
    logger.info("Computing evaluation metrics for Row (a) CAMeL diac alone...")
    metrics_a = compute_standard_fadel_metrics(gold_cleaned_lines, preds_a, arabic_letters, diacritic_classes)
    metrics_a["unanalyzable_words_count"] = unanalyzable_words_count

    logger.info("Computing evaluation metrics for Row (b) CAMeL stems + hybrid case endings...")
    metrics_b = compute_standard_fadel_metrics(gold_cleaned_lines, preds_b, arabic_letters, diacritic_classes)
    metrics_b["unanalyzable_words_count"] = unanalyzable_words_count

    logger.info("Computing evaluation metrics for Row (c) Hybrid conf >= 0.7...")
    metrics_c = compute_standard_fadel_metrics(gold_cleaned_lines, preds_c, arabic_letters, diacritic_classes)
    metrics_c["unanalyzable_words_count"] = unanalyzable_words_count

    elapsed_sec = round(time.time() - t0, 2)
    max_ram_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    max_ram_mb = round(max_ram_kb / 1024.0, 2)

    results = {
        "step": "16-U2",
        "date": "2026-11-22",
        "git_commit": get_git_commit_hash(),
        "dataset": "fadel_val",
        "dataset_path": str(FADEL_VAL_TXT),
        "num_sentences": len(gold_cleaned_lines),
        "total_words": total_words_stream,
        "unanalyzable_words_count": unanalyzable_words_count,
        "elapsed_seconds": elapsed_sec,
        "peak_ram_mb": max_ram_mb,
        "rows": {
            "row_a_camel_diac": metrics_a,
            "row_b_hybrid_all": metrics_b,
            "row_c_hybrid_conf_0.7": metrics_c,
        },
        "published_systems_reference": PUBLISHED_SYSTEMS_REFERENCE,
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved full diacritizer evaluation results to {RESULTS_JSON}")

    # Print summary tables
    print("\n" + "=" * 90)
    print("TASK 16 STEP U2: FULL ARABIC DIACRITIZER ON FADEL VAL RESULTS")
    print("=" * 90)
    print(f"Evaluated Sentences: {len(gold_cleaned_lines):,} | Total Words: {total_words_stream:,} | Unanalyzable: {unanalyzable_words_count}")
    print(f"Elapsed Time: {elapsed_sec}s | Peak RAM: {max_ram_mb} MB (Budget: < 3,500 MB)\n")

    print("| System Configuration | Word Cov | DER (w/ case, inc) | DER (w/o case, inc) | DER (w/ case, exc) | DER (w/o case, exc) | WER (w/ case, inc) | WER (w/o case, inc) | WER (w/ case, exc) | WER (w/o case, exc) |")
    print("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for row_name, row_key in [
        ("(a) CAMeL `diac` alone", "row_a_camel_diac"),
        ("(b) CAMeL stems + hybrid case endings", "row_b_hybrid_all"),
        ("(c) Hybrid (conf >= 0.7)", "row_c_hybrid_conf_0.7"),
    ]:
        m = results["rows"][row_key]
        cov = m["word_coverage_pct"]
        d = m["der"]
        w = m["wer"]
        print(f"| {row_name} | {cov:.2f}% | {d['with_case_inc_no_diac']:.2f}% | {d['without_case_inc_no_diac']:.2f}% | {d['with_case_exc_no_diac']:.2f}% | {d['without_case_exc_no_diac']:.2f}% | {w['with_case_inc_no_diac']:.2f}% | {w['without_case_inc_no_diac']:.2f}% | {w['with_case_exc_no_diac']:.2f}% | {w['without_case_exc_no_diac']:.2f}% |")

    print("\n" + "=" * 90)
    print("PUBLISHED SYSTEMS ON SAME SET (REFERENCE TABLE)")
    print("=" * 90)
    print("| Published System | DER (w/ case, inc) | DER (w/o case, inc) | DER (w/ case, exc) | DER (w/o case, exc) | WER (w/ case, inc) | WER (w/o case, inc) | WER (w/ case, exc) | WER (w/o case, exc) |")
    print("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for s_name, s_m in PUBLISHED_SYSTEMS_REFERENCE.items():
        print(f"| {s_name} | {s_m['der_with_case_inc']:.2f}% | {s_m['der_without_case_inc']:.2f}% | {s_m['der_with_case_exc']:.2f}% | {s_m['der_without_case_exc']:.2f}% | {s_m['wer_with_case_inc']:.2f}% | {s_m['wer_without_case_inc']:.2f}% | {s_m['wer_with_case_exc']:.2f}% | {s_m['wer_without_case_exc']:.2f}% |")
    print("=" * 90 + "\n")


if __name__ == "__main__":
    main()

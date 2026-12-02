"""Evaluation of CAMeL Tools root extraction accuracy against Quranic Arabic Corpus (QAC).

Evaluates 3 settings (Task 03 - T1):
1. Unvowelled + MLE Disambiguator (full QAC, 49,967 words)
2. Vowel-filtered + MLE Disambiguator (full QAC, 49,967 words)
3. Vowel-filtered + BERT Unfactored Disambiguator (5,000-word sample)

Normalizes Uthmani Quranic spelling before morphological lookup:
- Wasla (ٱ) -> Standard Bare Alif (ا)
- Dagger Alif (U+0670) -> Alif (ا) inside words (omitted in traditional defective orthography)
- Removal of Quranic recitation/pause marks (U+06D6-U+06ED) and trailing punctuation
- Isolated hamza + alif (ءَا) -> Madda (آ)
- Waw bearer of dagger alif (وٰ) -> Alif (ا)
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from camel_tools.disambig.bert import BERTUnfactoredDisambiguator
from camel_tools.disambig.mle import MLEDisambiguator
from camel_tools.morphology.analyzer import Analyzer
from camel_tools.morphology.database import MorphologyDB
from camel_tools.utils.charmap import CharMapper
from camel_tools.utils.dediac import dediac_ar

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from morph import analyses_compatible_with_diacritics

WEAK_HAMZA_RADICALS = set(["و", "ي", "ء", "أ", "ا", "ى", "ئ", "ؤ", "آ", "إ"])
CONTENT_POS_TAGS = set(["N", "V", "ADJ"])

QURANIC_METADATA_RE = re.compile(r"[@\^_\[\]:;\+!%&]")
QURANIC_MARKS_RE = re.compile(r"[\u06d6-\u06ed]")
PUNCT_RE = re.compile(r"[.,;:\+!%&_\[\]\(\)\{\}\-—/]")

DEFECTIVE_WORDS = {
    "هذا", "هذه", "هذان", "هؤلاء", "ذلك", "ذلكم", "ذلكما", "ذلكن",
    "أولئك", "لكن", "الرحمن"
}


def get_bw2ar_mapper() -> CharMapper:
    return CharMapper.builtin_mapper("bw2ar")


def normalize_uthmani_spelling(w: str) -> str:
    """Normalize Uthmani orthography to Modern Standard Arabic spelling."""
    if not w:
        return ""
    # 1. Remove Quranic recitation and pause marks (U+06D6 - U+06ED)
    s = QURANIC_MARKS_RE.sub("", w)
    # 2. Remove punctuation
    s = PUNCT_RE.sub("", s)
    # 3. Wasla (ٱ) -> Standard Alif (ا)
    s = s.replace("ٱ", "ا")
    # 4. Isolated hamza followed by alif (ءَا) -> Madda (آ)
    s = s.replace("ءَا", "آ").replace("ءا", "آ")
    # 5. Bearer letters for dagger alif: وٰ -> ا, ىٰ -> ى
    s = s.replace("و\u0670", "ا").replace("ى\u0670", "ى")
    # 6. Dagger alif inside word
    base = re.sub(r"[\u064b-\u0652\u0670]", "", s)
    if any(base.endswith(dw) or base == dw for dw in DEFECTIVE_WORDS):
        s = s.replace("\u0670", "")
    else:
        s = s.replace("\u0670", "ا")
    return s.strip()


def root_matches(pred_root: Optional[str], gold_root: Optional[str]) -> bool:
    """Check if predicted CAMeL root matches gold root, handling '#' wildcards."""
    if not pred_root or not gold_root:
        return False
    cp = pred_root.replace(".", "").strip()
    cg = gold_root.replace(".", "").strip()
    if cp == cg:
        return True
    if len(cp) != len(cg):
        return False
    for p, g in zip(cp, cg):
        if p == g:
            continue
        elif p == "#" and g in WEAK_HAMZA_RADICALS:
            continue
        elif g == "#" and p in WEAK_HAMZA_RADICALS:
            continue
        else:
            return False
    return True


def load_qac_verses(
    qac_path: Path,
) -> List[Dict[str, Any]]:
    """Parse QAC morphology file into verses with word-level annotations."""
    bw2ar = get_bw2ar_mapper()
    verses: List[Dict[str, Any]] = []

    current_verse_key = None
    current_word_key = None
    verse_words: List[Dict[str, Any]] = []
    word_forms: List[str] = []
    word_root: Optional[str] = None
    word_pos: Optional[str] = None

    def finish_word():
        nonlocal word_forms, word_root, word_pos, current_word_key
        if current_word_key and word_forms:
            raw_form = "".join(word_forms)
            clean_form = QURANIC_METADATA_RE.sub("", raw_form)
            vw = bw2ar(clean_form)
            norm_vw = normalize_uthmani_spelling(vw)
            norm_uw = dediac_ar(norm_vw)
            verse_words.append({
                "loc": current_word_key,
                "vowelled_raw": vw,
                "vowelled_norm": norm_vw,
                "unvowelled_norm": norm_uw,
                "gold_root": word_root,
                "gold_pos": word_pos,
                "is_content": word_pos in CONTENT_POS_TAGS if word_pos else False,
            })
        word_forms = []
        word_root = None
        word_pos = None

    def finish_verse():
        nonlocal verse_words, current_verse_key
        if current_verse_key and verse_words:
            verses.append({
                "surah_ayah": current_verse_key,
                "words": list(verse_words),
            })
        verse_words = []

    with open(qac_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("LOCATION"):
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            loc, form, tag, feat = parts[0], parts[1], parts[2], parts[3]
            m = loc.strip("()").split(":")
            v_key = (m[0], m[1])
            w_key = (m[0], m[1], m[2])

            if v_key != current_verse_key:
                finish_word()
                finish_verse()
                current_verse_key = v_key
                current_word_key = w_key
            elif w_key != current_word_key:
                finish_word()
                current_word_key = w_key

            word_forms.append(form)
            if "ROOT:" in feat and not word_root:
                for piece in feat.split("|"):
                    if piece.startswith("ROOT:"):
                        word_root = bw2ar(piece.split(":")[1])
            if "POS:" in feat and not word_pos:
                for piece in feat.split("|"):
                    if piece.startswith("POS:"):
                        word_pos = piece.split(":")[1]

    finish_word()
    finish_verse()
    return verses


def evaluate_setting(
    verses: List[Dict[str, Any]],
    disambiguator: Any,
    filter_vowels: bool,
    setting_name: str,
    max_words: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate disambiguation on QAC verses."""
    total_words_with_root = 0
    total_content_words_with_root = 0

    top1_correct = 0
    oracle_correct = 0
    top1_content_correct = 0
    oracle_content_correct = 0

    no_analysis_count = 0
    error_counter: Counter = Counter()

    start_time = time.time()

    for verse in verses:
        verse_words = verse["words"]
        # CAMeL disambiguators expect sentence tokens
        input_tokens = [w["unvowelled_norm"] for w in verse_words]

        if not input_tokens:
            continue

        disambig_results = disambiguator.disambiguate(input_tokens)

        for idx, w_info in enumerate(verse_words):
            gold_root = w_info["gold_root"]
            if not gold_root:
                continue

            total_words_with_root += 1
            is_content = w_info["is_content"]
            if is_content:
                total_content_words_with_root += 1

            all_analyses = [sa.analysis for sa in disambig_results[idx].analyses]

            if not all_analyses:
                no_analysis_count += 1
                error_counter[(w_info["vowelled_norm"], gold_root, "<NO_ANALYSIS>")] += 1
                continue

            if filter_vowels:
                analyses = analyses_compatible_with_diacritics(w_info["vowelled_norm"], all_analyses)
            else:
                analyses = all_analyses

            if not analyses:
                no_analysis_count += 1
                error_counter[(w_info["vowelled_norm"], gold_root, "<NO_ANALYSIS>")] += 1
                continue

            # Candidate roots
            candidate_roots = [a.get("root") for a in analyses if a.get("root")]
            top1_root = analyses[0].get("root") if analyses else None

            # Top-1 match
            is_top1_match = root_matches(top1_root, gold_root)
            if is_top1_match:
                top1_correct += 1
                if is_content:
                    top1_content_correct += 1
            else:
                pred_display = top1_root if top1_root else "<NO_ROOT>"
                error_counter[(w_info["vowelled_norm"], gold_root, pred_display)] += 1

            # Oracle match
            is_oracle_match = any(root_matches(r, gold_root) for r in candidate_roots)
            if is_oracle_match:
                oracle_correct += 1
                if is_content:
                    oracle_content_correct += 1

            if max_words and total_words_with_root >= max_words:
                break

        if max_words and total_words_with_root >= max_words:
            break

    elapsed = time.time() - start_time

    top1_acc = round(top1_correct / total_words_with_root * 100, 2)
    oracle_acc = round(oracle_correct / total_words_with_root * 100, 2)
    top1_content_acc = round(top1_content_correct / total_content_words_with_root * 100, 2)
    oracle_content_acc = round(oracle_content_correct / total_content_words_with_root * 100, 2)
    no_analysis_pct = round(no_analysis_count / total_words_with_root * 100, 2)

    top_20_errors = [
        {"word": k[0], "gold_root": k[1], "pred_root": k[2], "count": v}
        for k, v in error_counter.most_common(20)
    ]

    return {
        "setting": setting_name,
        "filter_vowels": filter_vowels,
        "total_words_with_root": total_words_with_root,
        "total_content_words": total_content_words_with_root,
        "top1_acc": top1_acc,
        "oracle_acc": oracle_acc,
        "top1_content_acc": top1_content_acc,
        "oracle_content_acc": oracle_content_acc,
        "no_analysis_pct": no_analysis_pct,
        "elapsed_seconds": round(elapsed, 2),
        "top_20_errors": top_20_errors,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate CAMeL root extraction against QAC")
    parser.add_argument(
        "--qac-path",
        type=Path,
        default=Path("projects/arabic-lm/data/raw/quranic-corpus-morphology-0.4.txt"),
        help="Path to QAC morphology file",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("projects/arabic-lm/results/eval_roots_qac.json"),
        help="Path to output evaluation JSON",
    )
    args = parser.parse_args()

    print(f"Loading QAC morphology from {args.qac_path}...")
    verses = load_qac_verses(args.qac_path)
    total_qac_words = sum(len(v["words"]) for v in verses)
    words_with_root = sum(1 for v in verses for w in v["words"] if w["gold_root"])
    content_words_with_root = sum(1 for v in verses for w in v["words"] if w["gold_root"] and w["is_content"])
    print(f"Total QAC verses: {len(verses):,}")
    print(f"Total QAC words: {total_qac_words:,}")
    print(f"Words with gold root: {words_with_root:,} (content: {content_words_with_root:,})")

    # Disambiguators
    print("\nInitializing MLEDisambiguator (calima-msa-r13, top=100)...")
    mle = MLEDisambiguator.pretrained(top=100)

    print("\nInitializing BERTUnfactoredDisambiguator (msa, top=100, use_gpu=False)...")
    bert = BERTUnfactoredDisambiguator.pretrained(model_name="msa", top=100, use_gpu=False, batch_size=64)

    all_results = []
    print("\n=== RUNNING EVALUATION ACROSS 3 SETTINGS (Task 03 - T1) ===")

    # 1. Unvowelled + MLE (full QAC)
    print("1. Running: Unvowelled + MLE (full QAC)...")
    res1 = evaluate_setting(verses, mle, filter_vowels=False, setting_name="Unvowelled + MLE")
    all_results.append(res1)
    print(f"   Top-1: {res1['top1_acc']}% (content: {res1['top1_content_acc']}%), Oracle: {res1['oracle_acc']}% (content: {res1['oracle_content_acc']}%), No Analysis: {res1['no_analysis_pct']}% [{res1['elapsed_seconds']}s]")

    # 2. Vowel-filtered + MLE (full QAC)
    print("2. Running: Vowel-filtered + MLE (full QAC)...")
    res2 = evaluate_setting(verses, mle, filter_vowels=True, setting_name="Vowel-filtered + MLE")
    all_results.append(res2)
    print(f"   Top-1: {res2['top1_acc']}% (content: {res2['top1_content_acc']}%), Oracle: {res2['oracle_acc']}% (content: {res2['oracle_content_acc']}%), No Analysis: {res2['no_analysis_pct']}% [{res2['elapsed_seconds']}s]")

    # 3. Vowel-filtered + BERT on 5,000-word sample
    print("3. Running: Vowel-filtered + BERT (5,000-word sample)...")
    res3 = evaluate_setting(verses, bert, filter_vowels=True, setting_name="Vowel-filtered + BERT (5k)", max_words=5000)
    all_results.append(res3)
    print(f"   Top-1: {res3['top1_acc']}% (content: {res3['top1_content_acc']}%), Oracle: {res3['oracle_acc']}% (content: {res3['oracle_content_acc']}%), No Analysis: {res3['no_analysis_pct']}% [{res3['elapsed_seconds']}s]")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved detailed evaluation results to {args.out_json}")

    # Summary table
    print("\n" + "=" * 125)
    print("CAMEL ROOT EXTRACTION ACCURACY ON QAC (Task 03 - T1)")
    print("=" * 125)
    print(f"{'Setting':<36} | {'Words':<8} | {'Top-1 (All)':<11} | {'Oracle (All)':<12} | {'Top-1 (Content)':<15} | {'Oracle (Content)':<16} | {'No Analysis':<11}")
    print("-" * 125)
    for r in all_results:
        print(
            f"{r['setting']:<36} | "
            f"{r['total_words_with_root']:<8} | "
            f"{r['top1_acc']:>10.2f}% | "
            f"{r['oracle_acc']:>11.2f}% | "
            f"{r['top1_content_acc']:>14.2f}% | "
            f"{r['oracle_content_acc']:>15.2f}% | "
            f"{r['no_analysis_pct']:>10.2f}%"
        )
    print("=" * 125)


if __name__ == "__main__":
    main()

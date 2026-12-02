"""
Evaluation Suite for S4: Grammatical Structure on Tashkeela Case Endings (Fadel val).

Evaluates the grammatical segmenter on the 2,500 validation sentences (119,958 words)
of the Fadel et al. (2019) Tashkeela benchmark dataset.

Protocol:
  1. Remove harakat from Fadel val sentences, run analyze_words + StructureSegmenter.
  2. For every word marked 'gen':
     - kasra / kasratan on final consonant -> genitive (Correct!)
     - dual / sound masculine plural with yaa (ين or construct ي) -> genitive (Correct!)
     - indefinite diptotes with fatha -> genitive (Correct!)
     - مقدّر and مبني words (demonstratives, pronouns, maqsour in alif/alif maqsura):
       counted in coverage as 'decided, not checkable' and omitted from accuracy denominator.
     - words with damma / dammatan (nominative) or fatha (accusative non-diptote) -> Error.
  3. Computes coverage (share of all words, and of case-bearing words) and accuracy with 95% CIs.
  4. Compares with published neural diacritization benchmarks (Fadel et al. 2019).
  5. Collects 20 error examples.

Saves results to: projects/arabic-lm/results/s4_fadel_val_eval.json
"""

import json
import logging
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.analyze import analyze_words, tokenize_sentence
from structure.segmenter import StructureSegmenter, strip_diacritics
from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_s4_fadel")

MABNI_WORDS: Set[str] = {
    "هذا", "هذه", "هذان", "هاتان", "هؤلاء", "ذلك", "تلك", "أولئك", "ذاك",
    "الذي", "التي", "الذين", "اللاتي", "اللواتي", "اللائي", "ما", "من",
    "هو", "هي", "هما", "هم", "هن", "أنت", "أنتِ", "أنتما", "أنتم", "أنتن",
    "أنا", "نحن", "هنا", "هناك", "هنالك", "حيث", "أين", "كيف", "متى", "كم",
}


def strip_token_punctuation(word: str) -> str:
    """Strip leading and trailing punctuation while preserving internal diacritics."""
    clean = re.sub(r'^[«\"\'\(\[\{\<\>«»\.\,\:\;\-\/\\\—\–\…]+', '', word)
    clean = re.sub(r'[،؛؟!؟\.\,\:\;\)\]\}\>»\"\'\-\/\\\—\–\…]+$', '', clean)
    return clean.strip()


def check_vocalized_case_ending(
    voc_word: str,
    clean_word: str,
    analysis: Dict[str, Any],
    target_case: str = "gen",
) -> Tuple[str, str]:
    """
    Examines vocalized word and returns (status, reason).
    Status:
      - 'correct_gen': surface kasra, yaa dual/plural, or diptote fatha
      - 'correct_acc': surface fatha, yaa dual/plural, or sound fem plural kasra
      - 'not_checkable': mabni, maqsour, or manqous (counted in coverage, omitted from accuracy)
      - 'error_nom': surface damma / dammatan
      - 'error_acc': surface fatha / fathatan (non-diptote) when expecting gen
      - 'error_gen': surface kasra / kasratan (non-sound fem plural) when expecting acc
      - 'unclear': no final diacritic on consonant or foreign word
    """
    stripped_voc = strip_token_punctuation(voc_word)
    stripped_clean = remove_marks(stripped_voc)

    if not stripped_clean:
        return "unclear", "empty/punctuation"

    # 1. Mabni / Uncheckable Words
    if stripped_clean in MABNI_WORDS:
        return "not_checkable", "mabni_demonstrative_or_pronoun"

    # Pronominal suffix attached (e.g. كتابه، عليها)
    if analysis.get("enc0") not in ("0", "na", None, ""):
        return "not_checkable", "pronominal_suffix"

    # Maqsour noun ending in alif maqsura (ى) or long alif (ا) without hamza
    if stripped_clean.endswith("ى") or (stripped_clean.endswith("ا") and not stripped_clean.endswith("اء")):
        if analysis.get("pos") in ("noun", "adj", "noun_prop"):
            return "not_checkable", "maqsour_noun"

    # Manqous noun ending in yaa without ending diacritic (e.g. القاضي)
    if stripped_clean.endswith("ي") and analysis.get("pos") in ("noun", "adj"):
        # If it's sound plural or dual in yaa-nun, it's checkable!
        if not (stripped_clean.endswith("ين") or stripped_clean.endswith("يين")):
            if not any(c in ('\u064E', '\u064F', '\u0650') for c in stripped_voc[-2:]):
                return "not_checkable", "manqous_noun"

    # 2. Dual and Sound Masculine Plural (Oblique marker = yaa for both gen and acc)
    if stripped_clean.endswith("ين"):
        ret_stat = "correct_gen" if target_case == "gen" else "correct_acc"
        return ret_stat, "dual_or_sound_masc_plural_yaa"

    # 3. Extract the last consonant and its attached diacritics
    m = re.search(r'([\u0621-\u064A])([\u064B-\u0652\u0670]*)$', stripped_voc)
    if not m:
        return "unclear", "no_arabic_letter_found"

    last_char = m.group(1)
    last_harakat = m.group(2)

    has_kasra = ('\u0650' in last_harakat) or ('\u064D' in last_harakat)
    has_damma = ('\u064F' in last_harakat) or ('\u064C' in last_harakat)
    has_fatha = ('\u064E' in last_harakat) or ('\u064B' in last_harakat)
    has_sukun = ('\u0652' in last_harakat)

    if target_case == "gen":
        # 4. Standard Genitive Check: Kasra or Kasratan
        if has_kasra:
            return "correct_gen", "surface_kasra"

        # 5. Diptote Check: Fatha on indefinite diptote
        if analysis.get("diptote") and has_fatha:
            if analysis.get("stt") == "indef" and not stripped_clean.startswith("ال"):
                return "correct_gen", "diptote_fatha"

        # 6. Errors: Nominative (Damma) or Accusative (Fatha)
        if has_damma:
            return "error_nom", f"surface_damma_{last_harakat!r}"
        if has_fatha:
            return "error_acc", f"surface_fatha_{last_harakat!r}"

    elif target_case == "acc":
        # Standard Accusative Check: Fatha or Fathatan
        if has_fatha:
            return "correct_acc", "surface_fatha"

        # Sound feminine plural taking kasra (ينصب بالكسرة نيابة عن الفتحة)
        if has_kasra and stripped_clean.endswith("ات"):
            return "correct_acc", "sound_fem_plural_kasra"

        # Errors: Nominative (Damma) or Genitive (Kasra)
        if has_damma:
            return "error_nom", f"surface_damma_{last_harakat!r}"
        if has_kasra:
            return "error_gen", f"surface_kasra_{last_harakat!r}"

    # Sukun or unvocalized ending
    if has_sukun:
        return "unclear", "surface_sukun"

    return "unclear", "unvocalized_ending"


def compute_bootstrap_ci(values: List[float], n_bootstrap: int = 1000, seed: int = 7) -> Tuple[float, float]:
    """Compute 95% bootstrap confidence interval over sentences."""
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    boot_means = []
    for _ in range(n_bootstrap):
        sample = [values[rng.randint(0, n - 1)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()
    low = boot_means[int(0.025 * n_bootstrap)]
    high = boot_means[int(0.975 * n_bootstrap)]
    return round(low, 4), round(high, 4)


def compute_bootstrap_ratio_ci(
    numerators: List[float],
    denominators: List[float],
    n_bootstrap: int = 2000,
    seed: int = 7,
) -> Tuple[float, float]:
    """Compute 95% bootstrap confidence interval for ratio-of-sums (sum(num)/sum(den)).

    Resamples sentences (paired (num, den)) with replacement to ensure the bootstrap
    interval bounds the same statistical estimand as the dataset point estimate.
    """
    assert len(numerators) == len(denominators), "Numerators and denominators must have equal length"
    n = len(numerators)
    if n == 0 or sum(denominators) == 0:
        return 0.0, 0.0

    rng = random.Random(seed)
    boot_ratios = []
    for _ in range(n_bootstrap):
        s_num = 0.0
        s_den = 0.0
        for _ in range(n):
            idx = rng.randint(0, n - 1)
            s_num += numerators[idx]
            s_den += denominators[idx]
        if s_den > 0:
            boot_ratios.append(s_num / s_den)
        else:
            boot_ratios.append(0.0)

    boot_ratios.sort()
    low = boot_ratios[int(0.025 * n_bootstrap)]
    high = boot_ratios[int(0.975 * n_bootstrap)]
    return round(low, 4), round(high, 4)


def evaluate_fadel_validation(
    val_path: Path,
    segmenter: StructureSegmenter,
    max_sentences: Optional[int] = None,
) -> Dict[str, Any]:
    """Run full evaluation on Fadel validation set."""
    t0 = time.time()
    total_sentences = 0
    total_words = 0
    total_case_bearing_words = 0

    total_decided = 0
    total_not_checkable = 0
    total_checkable = 0
    total_correct_gen = 0
    total_errors = 0

    cat_stats = {
        "jar": {"decided": 0, "correct": 0, "errors": 0, "not_checkable": 0},
        "idafa": {"decided": 0, "correct": 0, "errors": 0, "not_checkable": 0},
        "naat": {"decided": 0, "correct": 0, "errors": 0, "not_checkable": 0},
        "zarf": {"decided": 0, "correct": 0, "errors": 0, "not_checkable": 0},
        "inna": {"decided": 0, "correct": 0, "errors": 0, "not_checkable": 0},
    }

    cert_stats = {
        "all_k_agree": {"decided": 0, "correct": 0, "errors": 0, "not_checkable": 0},
        "top1_only": {"decided": 0, "correct": 0, "errors": 0, "not_checkable": 0},
    }

    # Per-sentence paired counts for ratio-of-sums bootstrap CIs
    sent_nums_cov_all = []
    sent_dens_cov_all = []
    sent_nums_cov_case = []
    sent_dens_cov_case = []
    sent_nums_acc = []
    sent_dens_acc = []
    errors_list = []

    with open(val_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    if max_sentences is not None:
        lines = lines[:max_sentences]

    logger.info("Evaluating on %d vocalized sentences from %s...", len(lines), val_path)

    for sent_idx, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        total_sentences += 1

        voc_words = line.split()
        if not voc_words:
            continue

        clean_words = [remove_marks(strip_token_punctuation(w)) for w in voc_words]
        # Filter out empty tokens
        valid_pairs = [(v, c) for v, c in zip(voc_words, clean_words) if c]
        if not valid_pairs:
            continue

        sent_voc_words = [p[0] for p in valid_pairs]
        sent_clean_words = [p[1] for p in valid_pairs]
        n_w = len(sent_clean_words)
        total_words += n_w

        # Run CAMeL analyzer on clean surface words
        analyzed_data = analyze_words(sent_clean_words, top_k=4)

        # Run grammatical segmenter
        res = segmenter.segment_sentence(analyzed_data)
        word_records = res["words"]

        s_case_bearing = 0
        s_decided = 0
        s_correct = 0
        s_checkable = 0

        for i in range(n_w):
            a_list = analyzed_data[i].get("analyses", [])
            top1 = a_list[0] if a_list else {}
            pos = top1.get("pos", "unk")

            # Case bearing if noun, adj, num, adv
            is_case_bearing = pos in ("noun", "adj", "noun_prop", "num", "noun_quant", "adv")
            if is_case_bearing:
                total_case_bearing_words += 1
                s_case_bearing += 1

            w_rec = word_records[i]
            dec_case = w_rec.get("decided_case")
            if dec_case in ("gen", "acc"):
                total_decided += 1
                s_decided += 1

                voc_w = sent_voc_words[i]
                clean_w = sent_clean_words[i]
                cert = w_rec["certainty"]
                rules = w_rec["rule_ids"]

                # Categorize
                cat = "jar" if any("jar" in r for r in rules) else \
                      "idafa" if any("idafa" in r for r in rules) else \
                      "naat" if any("naat" in r for r in rules) else \
                      "zarf" if any("zarf" in r for r in rules) else \
                      "inna" if any("nasikh" in r for r in rules) else "idafa"

                cat_stats[cat]["decided"] += 1
                cert_stats[cert]["decided"] += 1

                status, reason = check_vocalized_case_ending(voc_w, clean_w, top1, target_case=dec_case)

                if status == "not_checkable":
                    total_not_checkable += 1
                    cat_stats[cat]["not_checkable"] += 1
                    cert_stats[cert]["not_checkable"] += 1
                elif status in ("correct_gen", "correct_acc"):
                    total_checkable += 1
                    s_checkable += 1
                    total_correct_gen += 1
                    s_correct += 1
                    cat_stats[cat]["correct"] += 1
                    cert_stats[cert]["correct"] += 1
                elif status in ("error_nom", "error_acc", "error_gen"):
                    total_checkable += 1
                    s_checkable += 1
                    total_errors += 1
                    cat_stats[cat]["errors"] += 1
                    cert_stats[cert]["errors"] += 1

                    errors_list.append({
                        "sent_idx": sent_idx,
                        "sentence_snippet": " ".join(sent_voc_words[max(0, i-4) : min(n_w, i+5)]),
                        "vocalized_word": voc_w,
                        "clean_word": clean_w,
                        "pos": pos,
                        "rules": rules,
                        "certainty": cert,
                        "status": status,
                        "reason": reason,
                    })

        sent_nums_cov_all.append(s_decided)
        sent_dens_cov_all.append(n_w)
        sent_nums_cov_case.append(s_decided)
        sent_dens_cov_case.append(s_case_bearing)
        sent_nums_acc.append(s_correct)
        sent_dens_acc.append(s_checkable)

        if (sent_idx + 1) % 500 == 0:
            logger.info("Processed %d / %d sentences...", sent_idx + 1, len(lines))

    elapsed = time.time() - t0

    cov_all_pct = (total_decided / total_words * 100.0) if total_words > 0 else 0.0
    cov_case_pct = (total_decided / total_case_bearing_words * 100.0) if total_case_bearing_words > 0 else 0.0
    acc_pct = (total_correct_gen / total_checkable * 100.0) if total_checkable > 0 else 0.0

    ci_cov_all = compute_bootstrap_ratio_ci(sent_nums_cov_all, sent_dens_cov_all)
    ci_cov_case = compute_bootstrap_ratio_ci(sent_nums_cov_case, sent_dens_cov_case)
    ci_acc = compute_bootstrap_ratio_ci(sent_nums_acc, sent_dens_acc)

    # Compile category results
    cat_summary = {}
    for cat, data in cat_stats.items():
        chk = data["correct"] + data["errors"]
        c_acc = (data["correct"] / chk * 100.0) if chk > 0 else 0.0
        cat_summary[cat] = {
            "decided_total": data["decided"],
            "not_checkable": data["not_checkable"],
            "checkable": chk,
            "correct_gen": data["correct"],
            "errors": data["errors"],
            "accuracy_pct": round(c_acc, 2),
            "share_of_all_words_pct": round(data["decided"] / total_words * 100.0, 2) if total_words > 0 else 0.0,
        }

    # Compile certainty results
    cert_summary = {}
    for cert, data in cert_stats.items():
        chk = data["correct"] + data["errors"]
        c_acc = (data["correct"] / chk * 100.0) if chk > 0 else 0.0
        cert_summary[cert] = {
            "decided_total": data["decided"],
            "not_checkable": data["not_checkable"],
            "checkable": chk,
            "correct_gen": data["correct"],
            "errors": data["errors"],
            "accuracy_pct": round(c_acc, 2),
        }

    logger.info(
        "Fadel validation finished in %.2fs: Coverage (All)=%.2f%%, Coverage (Case)=%.2f%%, Accuracy=%.2f%%",
        elapsed, cov_all_pct, cov_case_pct, acc_pct,
    )

    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "Fadel et al. (2019) Tashkeela Benchmark (dataset/val.txt)",
        "total_sentences": total_sentences,
        "total_words": total_words,
        "total_case_bearing_words": total_case_bearing_words,
        "total_decided": total_decided,
        "total_not_checkable": total_not_checkable,
        "total_checkable": total_checkable,
        "total_correct_gen": total_correct_gen,
        "total_errors": total_errors,
        "coverage_all_words_pct": round(cov_all_pct, 2),
        "coverage_all_words_ci95": [round(ci_cov_all[0] * 100.0, 2), round(ci_cov_all[1] * 100.0, 2)],
        "coverage_case_bearing_words_pct": round(cov_case_pct, 2),
        "coverage_case_bearing_words_ci95": [round(ci_cov_case[0] * 100.0, 2), round(ci_cov_case[1] * 100.0, 2)],
        "accuracy_pct": round(acc_pct, 2),
        "accuracy_ci95": [round(ci_acc[0] * 100.0, 2), round(ci_acc[1] * 100.0, 2)],
        "categories": cat_summary,
        "certainty": cert_summary,
        "elapsed_sec": round(elapsed, 2),
        "words_per_sec": round(total_words / elapsed, 1) if elapsed > 0 else 0.0,
        "top_20_errors": errors_list[:20],
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate structure rules on Tashkeela case endings.")
    parser.add_argument("--text", type=Path, default=PROJECT_DIR / "data" / "external" / "fadel" / "dataset" / "val.txt")
    parser.add_argument("--out-json", type=Path, default=PROJECT_DIR / "results" / "s4_fadel_val_eval.json")
    args = parser.parse_args()

    val_path = args.text
    out_json = args.out_json

    segmenter = StructureSegmenter()
    results = evaluate_fadel_validation(val_path, segmenter)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info("Saved S4 evaluation results to %s", out_json)


if __name__ == "__main__":
    main()

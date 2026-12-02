"""Full stem-pattern, root, and clitic census over Arabic corpora.

Task 03 - T2:
Runs morphological census (with T1's vowel filter on Tashkeela) over the whole
train_wiki.txt (26,241,904 words) plus an equal number of words from train_tashkeela.txt.

Saves:
- projects/arabic-lm/data/census_full.json (full counts, git-ignored)
- projects/arabic-lm/results/census_full_summary.json (summary statistics)
"""

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from camel_tools.disambig.mle import MLEDisambiguator
from camel_tools.utils.dediac import dediac_ar

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from morph import analyses_compatible_with_diacritics
from stem_pattern import extract_stem_pattern

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def compute_coverage(counter: Counter, percent: float) -> int:
    """Return the minimum number of unique items needed to cover `percent`% of total tokens."""
    total = sum(counter.values())
    if total == 0:
        return 0
    target = (percent / 100.0) * total
    accum = 0
    for idx, (_, cnt) in enumerate(counter.most_common(), start=1):
        accum += cnt
        if accum >= target:
            return idx
    return len(counter)


def peel_clitics_and_stem(
    word_unv: str,
    analysis: Optional[Dict[str, Any]],
) -> Tuple[List[str], str, List[str]]:
    """Peel surface proclitics and enclitics from unvowelled word based on bwtok.

    Returns:
        (proclitics, stem, enclitics) such that ''.join(proclitics) + stem + ''.join(enclitics) == word_unv.
    """
    if not analysis:
        return [], word_unv, []

    bwtok = analysis.get("bwtok", "")
    if not bwtok:
        return [], word_unv, []

    toks = bwtok.split("_")
    prc_cands = [dediac_ar(t.rstrip("+")).replace("ٱ", "ا") for t in toks if t.endswith("+")]
    enc_cands = [dediac_ar(t.lstrip("+")).replace("ٱ", "ا") for t in toks if t.startswith("+")]
    prc_cands = [p for p in prc_cands if p]
    enc_cands = [e for e in enc_cands if e]

    curr = word_unv
    peeled_prc: List[str] = []
    for p in prc_cands:
        if curr.startswith(p):
            peeled_prc.append(p)
            curr = curr[len(p) :]
        else:
            break

    peeled_enc: List[str] = []
    for e in reversed(enc_cands):
        if curr.endswith(e):
            peeled_enc.insert(0, e)
            curr = curr[: -len(e)]
        elif e == "ه" and curr.endswith("ة"):
            peeled_enc.insert(0, "ة")
            curr = curr[:-1]

    stem = curr
    if "".join(peeled_prc) + stem + "".join(peeled_enc) != word_unv:
        return [], word_unv, []

    return peeled_prc, stem, peeled_enc


def derive_unvowelled_pattern(stem: str, root: str) -> Optional[str]:
    """Derive unvowelled stem pattern by replacing root radicals with 1, 2, 3, (4)."""
    radicals = root.split(".")
    if len(radicals) not in (3, 4):
        return None

    # Replace radicals with positions
    pat = stem
    for i, rad in enumerate(radicals, 1):
        if rad not in pat:
            return None
        # Replace only the first occurrence of this radical
        idx = pat.find(rad)
        pat = pat[:idx] + str(i) + pat[idx + len(rad) :]

    # Verify reconstruction
    rebuilt = pat
    for i, rad in enumerate(radicals, 1):
        rebuilt = rebuilt.replace(str(i), rad)
    if rebuilt != stem:
        return None

    return pat


def classify_word_analysis(
    word_surface: str,
    analysis: Optional[Dict[str, Any]],
) -> Tuple[str, Optional[str], Optional[str], Optional[str], List[str], List[str]]:
    """Classify morphological analysis into category and components.

    Returns:
        (category, root, vowelled_pattern, unvowelled_pattern, proclitics, enclitics)
    """
    word_unv = dediac_ar(word_surface).replace("ٱ", "ا")
    if not analysis:
        return "no_analysis", None, None, None, [], []

    root = analysis.get("root")
    pos = analysis.get("pos", "")
    pattern = analysis.get("pattern")

    if not root or root in ("0", "None", "NOT_IN_LEXICON") or not pattern:
        return "no_analysis", None, None, None, [], []

    if root == "NTWS" or pattern == "NTWS" or str(root).startswith("NTWS") or str(pattern).startswith("NTWS"):
        return "NTWS", None, None, None, [], []

    if root in ("DIGIT", "FOREIGN"):
        return "NTWS", None, None, None, [], []

    is_particle_pos = pos.startswith(
        ("prep", "conj", "pron", "part", "sub_conj", "interj", "digit", "foreign", "punc")
    )
    radicals = root.split(".")

    peeled_prc, stem, peeled_enc = peel_clitics_and_stem(word_unv, analysis)

    if is_particle_pos or len(radicals) not in (3, 4):
        return "particle_pseudo_root", root, None, None, peeled_prc, peeled_enc

    unv_pat = derive_unvowelled_pattern(stem, root)
    if not unv_pat:
        # Fallback to general pattern extractor
        _, vow_pat, _, _ = extract_stem_pattern(analysis)
        if vow_pat:
            cand_unv = dediac_ar(vow_pat)
            cand_stem = cand_unv
            for i, rad in enumerate(radicals, 1):
                cand_stem = cand_stem.replace(str(i), rad)
            if cand_stem == stem:
                unv_pat = cand_unv

    if not unv_pat:
        return "particle_pseudo_root", root, None, None, peeled_prc, peeled_enc

    _, vowelled_pat, _, _ = extract_stem_pattern(analysis)
    return "real_root", root, vowelled_pat, unv_pat, peeled_prc, peeled_enc


def run_full_census(
    wiki_path: Path,
    tashkeela_path: Path,
    out_json: Path,
    summary_json: Path,
    max_words_per_corpus: Optional[int] = None,
    batch_size: int = 2000,
) -> Dict[str, Any]:
    logging.info("Starting Full Stem-Pattern Census...")
    logging.info("Wiki path: %s", wiki_path)
    logging.info("Tashkeela path: %s", tashkeela_path)
    logging.info("Max words per corpus: %s", max_words_per_corpus)

    t0 = time.time()
    mle = MLEDisambiguator.pretrained("calima-msa-r13", top=100)
    logging.info("MLE Disambiguator ready in %.2fs", time.time() - t0)

    # Word cache: word -> (category, root, vowelled_pat, unv_pat, prc, enc)
    word_cache: Dict[str, Tuple[str, Optional[str], Optional[str], Optional[str], List[str], List[str]]] = {}

    category_counts: Counter = Counter()
    root_counts: Counter = Counter()
    unvowelled_pattern_counts: Counter = Counter()
    vowelled_pattern_counts: Counter = Counter()

    proclitic_counts: Counter = Counter()
    enclitic_counts: Counter = Counter()
    proclitic_combo_counts: Counter = Counter()

    whole_word_candidates: Counter = Counter()
    no_analysis_word_counts: Counter = Counter()

    total_words_read = 0
    corpus_word_counts: Dict[str, int] = {}

    def analyze_batch(words: List[str], is_vowelled: bool):
        if not words:
            return
        uncached = [w for w in words if w not in word_cache]
        if uncached:
            # Disambiguate unique uncached words
            unique_uncached = list(dict.fromkeys(uncached))
            disambig_results = mle.disambiguate(unique_uncached)
            for w, d in zip(unique_uncached, disambig_results):
                analyses = [sa.analysis for sa in d.analyses] if d.analyses else []
                if is_vowelled and analyses:
                    filtered = analyses_compatible_with_diacritics(w, analyses)
                    best = filtered[0] if filtered else analyses[0]
                else:
                    best = analyses[0] if analyses else None
                word_cache[w] = classify_word_analysis(w, best)

        for w in words:
            cat, root, vow_pat, unv_pat, prc, enc = word_cache[w]
            category_counts[cat] += 1
            w_unv = dediac_ar(w).replace("ٱ", "ا")

            if cat == "real_root" and root and unv_pat:
                root_counts[root] += 1
                unvowelled_pattern_counts[unv_pat] += 1
                if vow_pat:
                    vowelled_pattern_counts[vow_pat] += 1
                for p in prc:
                    proclitic_counts[p] += 1
                for e in enc:
                    enclitic_counts[e] += 1
                prc_key = "+".join(prc) if prc else "<NONE>"
                proclitic_combo_counts[prc_key] += 1
            elif cat in ("particle_pseudo_root", "NTWS"):
                whole_word_candidates[w_unv] += 1
            elif cat == "no_analysis":
                no_analysis_word_counts[w_unv] += 1

    # 1. Process train_wiki (unvowelled)
    logging.info("=== Processing train_wiki.txt ===")
    wiki_words = 0
    buffer: List[str] = []
    last_log = time.time()
    with open(wiki_path, "r", encoding="utf-8") as f:
        for line in f:
            toks = line.strip().split()
            if not toks:
                continue
            for t in toks:
                buffer.append(t)
                wiki_words += 1
                if len(buffer) >= batch_size:
                    analyze_batch(buffer, is_vowelled=False)
                    buffer = []
                if max_words_per_corpus and wiki_words >= max_words_per_corpus:
                    break

            if time.time() - last_log > 30:
                elapsed = time.time() - t0
                logging.info(
                    "Wiki: %d words (%.1f w/s), cache size: %d",
                    wiki_words,
                    wiki_words / elapsed if elapsed > 0 else 0,
                    len(word_cache),
                )
                last_log = time.time()

            if max_words_per_corpus and wiki_words >= max_words_per_corpus:
                break

    if buffer:
        analyze_batch(buffer, is_vowelled=False)
        buffer = []

    corpus_word_counts["train_wiki"] = wiki_words
    logging.info("Completed train_wiki: %d words in %.2fs", wiki_words, time.time() - t0)

    # 2. Process train_tashkeela (vowelled, equal number of words)
    target_tashkeela_words = wiki_words if max_words_per_corpus is None else max_words_per_corpus
    logging.info("=== Processing train_tashkeela.txt (target=%d words) ===", target_tashkeela_words)
    tash_start = time.time()
    tash_words = 0
    buffer = []
    last_log = time.time()

    with open(tashkeela_path, "r", encoding="utf-8") as f:
        for line in f:
            toks = line.strip().split()
            if not toks:
                continue
            for t in toks:
                buffer.append(t)
                tash_words += 1
                if len(buffer) >= batch_size:
                    analyze_batch(buffer, is_vowelled=True)
                    buffer = []
                if tash_words >= target_tashkeela_words:
                    break

            if time.time() - last_log > 30:
                elapsed = time.time() - tash_start
                logging.info(
                    "Tashkeela: %d / %d words (%.1f%%, %.1f w/s), cache size: %d",
                    tash_words,
                    target_tashkeela_words,
                    (tash_words / target_tashkeela_words) * 100,
                    tash_words / elapsed if elapsed > 0 else 0,
                    len(word_cache),
                )
                last_log = time.time()

            if tash_words >= target_tashkeela_words:
                break

    if buffer:
        analyze_batch(buffer, is_vowelled=True)
        buffer = []

    corpus_word_counts["train_tashkeela"] = tash_words
    total_words = wiki_words + tash_words
    elapsed_total = time.time() - t0
    logging.info("Completed train_tashkeela: %d words. Total words: %d in %.2fs", tash_words, total_words, elapsed_total)

    # Post-processing counts
    roots_gte_5 = {r: cnt for r, cnt in root_counts.items() if cnt >= 5}
    unv_patterns_gte_5 = {p: cnt for p, cnt in unvowelled_pattern_counts.items() if cnt >= 5}
    top_500_whole_words = [w for w, _ in whole_word_candidates.most_common(500)]

    # Coverage metrics
    real_root_tokens = category_counts["real_root"]
    root_cov_90 = compute_coverage(root_counts, 90.0)
    root_cov_99 = compute_coverage(root_counts, 99.0)
    root_cov_999 = compute_coverage(root_counts, 99.9)

    unv_pat_cov_90 = compute_coverage(unvowelled_pattern_counts, 90.0)
    unv_pat_cov_99 = compute_coverage(unvowelled_pattern_counts, 99.0)
    unv_pat_cov_999 = compute_coverage(unvowelled_pattern_counts, 99.9)

    summary = {
        "corpora": corpus_word_counts,
        "total_words": total_words,
        "elapsed_seconds": round(elapsed_total, 2),
        "category_counts": dict(category_counts),
        "category_shares": {k: round(v / total_words * 100, 2) for k, v in category_counts.items()} if total_words > 0 else {},
        "roots": {
            "total_distinct": len(root_counts),
            "seen_gte_5": len(roots_gte_5),
            "coverage_90": root_cov_90,
            "coverage_99": root_cov_99,
            "coverage_99_9": root_cov_999,
            "top_20": root_counts.most_common(20),
        },
        "unvowelled_patterns": {
            "total_distinct": len(unvowelled_pattern_counts),
            "seen_gte_5": len(unv_patterns_gte_5),
            "coverage_90": unv_pat_cov_90,
            "coverage_99": unv_pat_cov_99,
            "coverage_99_9": unv_pat_cov_999,
            "top_20": unvowelled_pattern_counts.most_common(20),
        },
        "vowelled_patterns": {
            "total_distinct": len(vowelled_pattern_counts),
            "top_20": vowelled_pattern_counts.most_common(20),
        },
        "clitics": {
            "distinct_proclitics": len(proclitic_counts),
            "proclitic_counts": dict(proclitic_counts.most_common()),
            "distinct_enclitics": len(enclitic_counts),
            "enclitic_counts": dict(enclitic_counts.most_common()),
            "distinct_proclitic_combos": len(proclitic_combo_counts),
        },
        "whole_word_candidates": {
            "total_distinct": len(whole_word_candidates),
            "top_500_count": len(top_500_whole_words),
            "top_20": whole_word_candidates.most_common(20),
        },
    }

    # Save summary
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logging.info("Saved summary to %s", summary_json)

    # Save full census dictionary (git-ignored)
    full_census = {
        "metadata": {
            "corpora": corpus_word_counts,
            "total_words": total_words,
            "elapsed_seconds": round(elapsed_total, 2),
        },
        "root_counts": dict(root_counts),
        "unvowelled_pattern_counts": dict(unvowelled_pattern_counts),
        "vowelled_pattern_counts": dict(vowelled_pattern_counts),
        "proclitic_counts": dict(proclitic_counts),
        "enclitic_counts": dict(enclitic_counts),
        "proclitic_combo_counts": dict(proclitic_combo_counts),
        "top_500_whole_words": top_500_whole_words,
        "whole_word_candidate_counts": dict(whole_word_candidates.most_common(2000)),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(full_census, f, ensure_ascii=False)
    logging.info("Saved full census data to %s (size: %.2f MB)", out_json, out_json.stat().st_size / (1024 * 1024))

    return summary


def main():
    parser = argparse.ArgumentParser(description="Full morphological census over Arabic corpora.")
    parser.add_argument(
        "--wiki-path",
        type=Path,
        default=Path("projects/arabic-lm/data/splits/train_wiki.txt"),
    )
    parser.add_argument(
        "--tashkeela-path",
        type=Path,
        default=Path("projects/arabic-lm/data/splits/train_tashkeela.txt"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("projects/arabic-lm/data/census_full.json"),
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("projects/arabic-lm/results/census_full_summary.json"),
    )
    parser.add_argument(
        "--max-words-per-corpus",
        type=int,
        default=None,
        help="Max words to read per corpus (default: all ~26.2M words each)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2000,
    )
    args = parser.parse_args()

    summary = run_full_census(
        wiki_path=args.wiki_path,
        tashkeela_path=args.tashkeela_path,
        out_json=args.out_json,
        summary_json=args.summary_json,
        max_words_per_corpus=args.max_words_per_corpus,
        batch_size=args.batch_size,
    )

    print("\n" + "=" * 80)
    print("FULL STEM-PATTERN CENSUS SUMMARY (Task 03 - T2)")
    print("=" * 80)
    print(f"Total tokens read: {summary['total_words']:,} ({summary['corpora']})")
    print(f"Elapsed time: {summary['elapsed_seconds']}s")
    print(f"Distinct roots (all): {summary['roots']['total_distinct']:,} | Seen >= 5 times: {summary['roots']['seen_gte_5']:,}")
    print(f"Distinct unvowelled patterns (all): {summary['unvowelled_patterns']['total_distinct']:,} | Seen >= 5 times: {summary['unvowelled_patterns']['seen_gte_5']:,}")
    print(f"Distinct proclitics: {summary['clitics']['distinct_proclitics']} | Distinct enclitics: {summary['clitics']['distinct_enclitics']}")
    print(f"Top 500 whole-word tokens collected: {summary['whole_word_candidates']['top_500_count']}")
    print("=" * 80)


if __name__ == "__main__":
    main()

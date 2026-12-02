"""Stem-pattern and root census over Arabic text using CAMeL Tools morphology.

Evaluates 1,000,000 words of Tashkeela train (vowelled input + MLE disambiguation)
and 1,000,000 words of Wikipedia train (unvowelled input + MLE disambiguation).

Measures:
1. Share of tokens with:
   - Real root (3 or 4 radicals)
   - NTWS (non-traditional word structure / borrowed / foreign)
   - Particle pseudo-root (prepositions, conjunctions, pronouns, defective roots)
   - No analysis
2. Distinct roots and stem patterns (vowelled & unvowelled) covering 90%, 99%, 99.9%
   of real-root tokens.
3. Top 50 stem patterns with counts and example words.
4. Distinct proclitic and enclitic counts and frequencies.
5. Verifies hypothesis H1 (<= 1,000 patterns and <= 4,000 roots cover 99% of tokens).
"""

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from camel_tools.disambig.mle import MLEDisambiguator
from camel_tools.utils.dediac import dediac_ar

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stem_pattern import extract_stem_pattern, extract_unvowelled_stem_pattern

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


def classify_analysis(
    analysis: Optional[Dict[str, Any]],
) -> Tuple[str, Optional[str], Optional[str], Optional[str], List[str], Optional[str]]:
    """Classify a CAMeL analysis into token category and extract components.

    Categories:
    - 'no_analysis': No valid morphological analysis found
    - 'NTWS': Non-Traditional Word Structure (foreign/borrowed words)
    - 'particle_pseudo_root': Functional particles, pronouns, defective pseudo-roots
    - 'real_root': Content words with 3 or 4 radicals

    Returns:
        (category, root, vowelled_pattern, unvowelled_pattern, proclitics, enclitic)
    """
    if not analysis:
        return "no_analysis", None, None, None, [], None

    root = analysis.get("root")
    pos = analysis.get("pos", "")
    pattern = analysis.get("pattern")

    if not root or root in ("0", "None", "NOT_IN_LEXICON") or not pattern:
        return "no_analysis", None, None, None, [], None

    if root == "NTWS" or pattern == "NTWS" or str(root).startswith("NTWS") or str(pattern).startswith("NTWS"):
        return "NTWS", None, None, None, [], None

    if root in ("DIGIT", "FOREIGN"):
        return "NTWS", None, None, None, [], None

    # Check for particle pseudo-roots
    is_particle_pos = pos.startswith(
        ("prep", "conj", "pron", "part", "sub_conj", "interj", "digit", "foreign", "punc")
    )
    radicals = root.split(".")

    if is_particle_pos or len(radicals) < 3 or len(radicals) > 4:
        return "particle_pseudo_root", root, None, None, [], None

    # Extract clean stem pattern
    r, stem_pat, prc, enc = extract_stem_pattern(analysis)
    if not stem_pat:
        return "particle_pseudo_root", root, None, None, prc, enc

    unv_pat = dediac_ar(stem_pat)
    return "real_root", r, stem_pat, unv_pat, prc, enc


def run_census_on_corpus(
    corpus_path: Path,
    mle: MLEDisambiguator,
    max_words: int = 1_000_000,
    is_vowelled: bool = True,
    batch_size: int = 200,
) -> Dict[str, Any]:
    """Run morphological census over `max_words` tokens from `corpus_path`."""
    logging.info("Starting census on %s (max_words=%d, is_vowelled=%s)", corpus_path.name, max_words, is_vowelled)
    start_time = time.time()

    total_tokens_read = 0
    category_counts: Counter = Counter()

    root_counts: Counter = Counter()
    vowelled_pattern_counts: Counter = Counter()
    unvowelled_pattern_counts: Counter = Counter()

    proclitic_combo_counts: Counter = Counter()
    enclitic_counts: Counter = Counter()

    pattern_example_words: Dict[str, str] = {}
    root_example_words: Dict[str, str] = {}

    batch_tokens: List[str] = []

    def process_batch(tokens: List[str]):
        nonlocal total_tokens_read
        if not tokens:
            return
        # Run MLE disambiguation
        disambig_res = mle.disambiguate(tokens)
        for orig_word, d in zip(tokens, disambig_res):
            total_tokens_read += 1
            best_analysis = d.analyses[0].analysis if d.analyses else None
            cat, r, stem_pat, unv_pat, prc, enc = classify_analysis(best_analysis)
            category_counts[cat] += 1

            if cat == "real_root" and r and stem_pat:
                root_counts[r] += 1
                vowelled_pattern_counts[stem_pat] += 1
                unvowelled_pattern_counts[unv_pat] += 1

                if stem_pat not in pattern_example_words:
                    pattern_example_words[stem_pat] = orig_word
                if r not in root_example_words:
                    root_example_words[r] = orig_word

                prc_key = "+".join(prc) if prc else "<NONE>"
                proclitic_combo_counts[prc_key] += 1

                enc_key = enc if enc else "<NONE>"
                enclitic_counts[enc_key] += 1

    last_log_time = time.time()
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            line_toks = line.strip().split()
            if not line_toks:
                continue

            for t in line_toks:
                batch_tokens.append(t)
                if len(batch_tokens) >= batch_size:
                    process_batch(batch_tokens)
                    batch_tokens = []

                    if total_tokens_read >= max_words:
                        break

            if time.time() - last_log_time > 30:
                elapsed = time.time() - start_time
                wps = total_tokens_read / elapsed if elapsed > 0 else 0
                logging.info(
                    "Processed %d / %d words (%.1f%%) at %.1f words/s",
                    total_tokens_read,
                    max_words,
                    (total_tokens_read / max_words) * 100,
                    wps,
                )
                last_log_time = time.time()

            if total_tokens_read >= max_words:
                break

    if batch_tokens and total_tokens_read < max_words:
        # Process remaining words up to limit
        remaining_limit = max_words - total_tokens_read
        process_batch(batch_tokens[:remaining_limit])

    elapsed_time = time.time() - start_time
    logging.info("Finished %s in %.2fs (%.1f words/s)", corpus_path.name, elapsed_time, total_tokens_read / elapsed_time)

    # Coverage calculations
    real_root_tokens = category_counts["real_root"]
    root_cov_90 = compute_coverage(root_counts, 90.0)
    root_cov_99 = compute_coverage(root_counts, 99.0)
    root_cov_999 = compute_coverage(root_counts, 99.9)

    vowelled_pat_cov_90 = compute_coverage(vowelled_pattern_counts, 90.0)
    vowelled_pat_cov_99 = compute_coverage(vowelled_pattern_counts, 99.0)
    vowelled_pat_cov_999 = compute_coverage(vowelled_pattern_counts, 99.9)

    unvowelled_pat_cov_90 = compute_coverage(unvowelled_pattern_counts, 90.0)
    unvowelled_pat_cov_99 = compute_coverage(unvowelled_pattern_counts, 99.0)
    unvowelled_pat_cov_999 = compute_coverage(unvowelled_pattern_counts, 99.9)

    # Top 50 stem patterns
    top_50_patterns = []
    for rank, (pat, count) in enumerate(vowelled_pattern_counts.most_common(50), start=1):
        unv_pat = dediac_ar(pat)
        pct = round((count / real_root_tokens) * 100, 3) if real_root_tokens > 0 else 0.0
        top_50_patterns.append({
            "rank": rank,
            "vowelled_pattern": pat,
            "unvowelled_pattern": unv_pat,
            "count": count,
            "pct_of_real_root_tokens": pct,
            "example_word": pattern_example_words.get(pat, ""),
        })

    # Top 50 roots
    top_50_roots = []
    for rank, (r, count) in enumerate(root_counts.most_common(50), start=1):
        pct = round((count / real_root_tokens) * 100, 3) if real_root_tokens > 0 else 0.0
        top_50_roots.append({
            "rank": rank,
            "root": r,
            "count": count,
            "pct_of_real_root_tokens": pct,
            "example_word": root_example_words.get(r, ""),
        })

    # Check hypothesis H1: <= 1,000 patterns and <= 4,000 roots cover 99%
    h1_holds = (root_cov_99 <= 4000) and (vowelled_pat_cov_99 <= 1000)

    category_shares = {
        cat: {
            "count": cnt,
            "pct": round((cnt / total_tokens_read) * 100, 2) if total_tokens_read > 0 else 0.0,
        }
        for cat, cnt in category_counts.items()
    }

    return {
        "corpus": corpus_path.name,
        "is_vowelled": is_vowelled,
        "total_tokens_read": total_tokens_read,
        "wall_time_seconds": round(elapsed_time, 2),
        "tokens_per_second": round(total_tokens_read / elapsed_time, 1) if elapsed_time > 0 else 0.0,
        "category_shares": category_shares,
        "real_root_tokens": real_root_tokens,
        "distinct_roots": {
            "total": len(root_counts),
            "cover_90_pct": root_cov_90,
            "cover_99_pct": root_cov_99,
            "cover_99_9_pct": root_cov_999,
        },
        "distinct_vowelled_patterns": {
            "total": len(vowelled_pattern_counts),
            "cover_90_pct": vowelled_pat_cov_90,
            "cover_99_pct": vowelled_pat_cov_99,
            "cover_99_9_pct": vowelled_pat_cov_999,
        },
        "distinct_unvowelled_patterns": {
            "total": len(unvowelled_pattern_counts),
            "cover_90_pct": unvowelled_pat_cov_90,
            "cover_99_pct": unvowelled_pat_cov_99,
            "cover_99_9_pct": unvowelled_pat_cov_999,
        },
        "clitics": {
            "distinct_proclitic_combos": len(proclitic_combo_counts),
            "distinct_enclitics": len(enclitic_counts),
            "top_proclitics": proclitic_combo_counts.most_common(15),
            "top_enclitics": enclitic_counts.most_common(15),
        },
        "h1_holds": h1_holds,
        "top_50_patterns": top_50_patterns,
        "top_50_roots": top_50_roots,
    }


def main():
    parser = argparse.ArgumentParser(description="Run stem-pattern and root census on Tashkeela and Wikipedia.")
    parser.add_argument(
        "--tashkeela-path",
        type=Path,
        default=Path("projects/arabic-lm/data/splits/train_tashkeela.txt"),
        help="Path to Tashkeela train split",
    )
    parser.add_argument(
        "--wiki-path",
        type=Path,
        default=Path("projects/arabic-lm/data/splits/train_wiki.txt"),
        help="Path to Wikipedia train split",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=1_000_000,
        help="Number of words to analyze per corpus (default: 1,000,000)",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("projects/arabic-lm/results/census_stem_patterns.json"),
        help="Output path for census results JSON",
    )
    args = parser.parse_args()

    logging.info("Loading CAMeL Tools MLE Disambiguator...")
    mle = MLEDisambiguator.pretrained("calima-msa-r13")

    results = {}

    # 1. Tashkeela (vowelled)
    logging.info("=== Running Tashkeela Census ===")
    results["tashkeela"] = run_census_on_corpus(
        corpus_path=args.tashkeela_path,
        mle=mle,
        max_words=args.max_words,
        is_vowelled=True,
    )

    # 2. Wikipedia (unvowelled)
    logging.info("=== Running Wikipedia Census ===")
    results["wikipedia"] = run_census_on_corpus(
        corpus_path=args.wiki_path,
        mle=mle,
        max_words=args.max_words,
        is_vowelled=False,
    )

    # Print summary
    print("\n" + "=" * 80)
    print("STEM PATTERN & ROOT CENSUS SUMMARY")
    print("=" * 80)
    for name, r in results.items():
        print(f"\nCorpus: {name.upper()} ({r['total_tokens_read']:,} words in {r['wall_time_seconds']}s, {r['tokens_per_second']} w/s)")
        print("Category Shares:")
        for cat, data in r["category_shares"].items():
            print(f"  {cat:22s}: {data['count']:8,d} ({data['pct']:5.2f}%)")
        print("Coverage of Real-Root Tokens:")
        print(f"  Distinct Roots       : 90% -> {r['distinct_roots']['cover_90_pct']:,} | 99% -> {r['distinct_roots']['cover_99_pct']:,} | 99.9% -> {r['distinct_roots']['cover_99_9_pct']:,} (total: {r['distinct_roots']['total']:,})")
        print(f"  Vowelled Patterns    : 90% -> {r['distinct_vowelled_patterns']['cover_90_pct']:,} | 99% -> {r['distinct_vowelled_patterns']['cover_99_pct']:,} | 99.9% -> {r['distinct_vowelled_patterns']['cover_99_9_pct']:,} (total: {r['distinct_vowelled_patterns']['total']:,})")
        print(f"  Unvowelled Patterns  : 90% -> {r['distinct_unvowelled_patterns']['cover_90_pct']:,} | 99% -> {r['distinct_unvowelled_patterns']['cover_99_pct']:,} | 99.9% -> {r['distinct_unvowelled_patterns']['cover_99_9_pct']:,} (total: {r['distinct_unvowelled_patterns']['total']:,})")
        print(f"  Clitics              : {r['clitics']['distinct_proclitic_combos']} distinct proclitic combos, {r['clitics']['distinct_enclitics']} distinct enclitics")
        print(f"  Hypothesis H1 holds? : {'YES' if r['h1_holds'] else 'NO'} (Roots 99% <= 4,000: {r['distinct_roots']['cover_99_pct'] <= 4000}; Patterns 99% <= 1,000: {r['distinct_vowelled_patterns']['cover_99_pct'] <= 1000})")

    # Save to JSON
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logging.info("Results saved to %s", args.out_json)


if __name__ == "__main__":
    main()

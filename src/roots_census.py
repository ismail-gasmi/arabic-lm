"""Roots and patterns census over Arabic text using CAMeL Tools morphology.

Evaluates 1,000,000 words of Tashkeela:
1. Counts distinct roots and patterns covering 90%, 99%, and 99.9% of tokens.
2. Identifies unanalyzable words (no analysis).
3. Produces the top 50 roots with token counts.
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from morph import get_analyzer
from transforms import remove_marks


PUNCTUATION_CHARS = ".,!?:()\"«»-،؛؟"

def run_roots_census(
    corpus_path: Path,
    out_json_path: Path,
    max_words: int = 1000000,
) -> Dict[str, any]:
    print(f"Reading corpus from {corpus_path} up to {max_words:,} words...")
    start_time = time.time()

    token_counts = Counter()
    total_tokens = 0

    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            for raw_token in line.strip().split():
                # Strip harakat and leading/trailing punctuation
                token = remove_marks(raw_token).strip().strip(PUNCTUATION_CHARS)
                if not token:
                    continue
                token_counts[token] += 1
                total_tokens += 1
                if total_tokens >= max_words:
                    break
            if total_tokens >= max_words:
                break

    print(f"Total tokens read: {total_tokens:,}")
    print(f"Unique surface words: {len(token_counts):,}")

    print("Initializing CAMeL Tools Morphology Analyzer...")
    analyzer = get_analyzer()

    root_token_counts = Counter()
    pattern_token_counts = Counter()
    unmatched_words = Counter()
    analyzed_tokens = 0
    unmatched_tokens = 0

    # Cache morphological analysis of unique words
    print("Analyzing unique vocabulary...")
    unique_words_processed = 0
    t_start_analysis = time.time()

    for word, count in token_counts.items():
        unique_words_processed += 1
        if unique_words_processed % 20000 == 0:
            print(f"  Processed {unique_words_processed:,} / {len(token_counts):,} words...")

        analyses = analyzer.analyze(word)
        if not analyses:
            unmatched_words[word] += count
            unmatched_tokens += count
            continue

        # Extract roots and patterns from analyses
        roots = set(a["root"] for a in analyses if a.get("root"))
        patterns = set(a["pattern"] for a in analyses if a.get("pattern"))

        if not roots and not patterns:
            unmatched_words[word] += count
            unmatched_tokens += count
            continue

        analyzed_tokens += count

        # If multiple possible roots/patterns exist for an ambiguous unvowelled word,
        # distribute token count evenly across possible interpretations
        if roots:
            weight = count / len(roots)
            for r in roots:
                root_token_counts[r] += weight

        if patterns:
            p_weight = count / len(patterns)
            for p in patterns:
                pattern_token_counts[p] += p_weight

    t_analysis_elapsed = time.time() - t_start_analysis
    print(f"Analysis completed in {t_analysis_elapsed:.2f}s")

    # Calculate coverage thresholds for roots and patterns
    def calculate_coverage(counter: Counter, target_total: float) -> Dict[str, int]:
        sorted_items = counter.most_common()
        cumulative = 0.0
        thresholds = [0.90, 0.99, 0.999]
        thresh_idx = 0
        coverage_counts = {}

        for rank, (item, cnt) in enumerate(sorted_items, start=1):
            cumulative += cnt
            fraction = cumulative / target_total if target_total > 0 else 0.0
            while thresh_idx < len(thresholds) and fraction >= thresholds[thresh_idx]:
                key = f"{int(thresholds[thresh_idx] * 1000) / 10}%"
                coverage_counts[key] = rank
                thresh_idx += 1

        # Fill any remaining thresholds
        while thresh_idx < len(thresholds):
            key = f"{int(thresholds[thresh_idx] * 1000) / 10}%"
            coverage_counts[key] = len(sorted_items)
            thresh_idx += 1

        return coverage_counts

    root_coverage = calculate_coverage(root_token_counts, analyzed_tokens)
    pattern_coverage = calculate_coverage(pattern_token_counts, analyzed_tokens)

    # Top 50 roots
    top_50_roots = [
        {"rank": r, "root": root, "token_count": round(cnt, 1)}
        for r, (root, cnt) in enumerate(root_token_counts.most_common(50), start=1)
    ]

    total_elapsed = time.time() - start_time

    results = {
        "corpus_path": str(corpus_path),
        "total_tokens_evaluated": total_tokens,
        "unique_words_count": len(token_counts),
        "analyzed_tokens": analyzed_tokens,
        "analyzed_pct": round(analyzed_tokens / total_tokens * 100.0, 2),
        "unmatched_tokens": unmatched_tokens,
        "unmatched_pct": round(unmatched_tokens / total_tokens * 100.0, 2),
        "distinct_roots_found": len(root_token_counts),
        "distinct_patterns_found": len(pattern_token_counts),
        "root_coverage": root_coverage,
        "pattern_coverage": pattern_coverage,
        "top_50_roots": top_50_roots,
        "top_10_unmatched_words": [
            {"word": w, "count": c} for w, c in unmatched_words.most_common(10)
        ],
        "wall_time_seconds": round(total_elapsed, 2),
    }

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n--- Roots & Patterns Census Results ---")
    print(f"Total tokens: {total_tokens:,}")
    print(f"Analyzed tokens: {analyzed_tokens:,} ({results['analyzed_pct']}%)")
    print(f"Unanalyzed tokens: {unmatched_tokens:,} ({results['unmatched_pct']}%)")
    print(f"Distinct roots found: {len(root_token_counts):,}")
    print(f"Distinct patterns found: {len(pattern_token_counts):,}")
    print("\nCoverage:")
    print(f"  Roots for 90.0%: {root_coverage.get('90.0%', 'N/A')} distinct roots")
    print(f"  Roots for 99.0%: {root_coverage.get('99.0%', 'N/A')} distinct roots")
    print(f"  Roots for 99.9%: {root_coverage.get('99.9%', 'N/A')} distinct roots")
    print(f"  Patterns for 90.0%: {pattern_coverage.get('90.0%', 'N/A')} distinct patterns")
    print(f"  Patterns for 99.0%: {pattern_coverage.get('99.0%', 'N/A')} distinct patterns")
    print(f"  Patterns for 99.9%: {pattern_coverage.get('99.9%', 'N/A')} distinct patterns")

    print("\nTop 10 Roots:")
    for item in top_50_roots[:10]:
        print(f"  #{item['rank']} {item['root']}: {item['token_count']} tokens")

    return results


def main():
    parser = argparse.ArgumentParser(description="Census of roots and patterns over Tashkeela")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("/home/smello/ezmo/projects/arabic-lm/data/clean/tashkeela_clean.txt"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("/home/smello/ezmo/projects/arabic-lm/results/roots_census_1m.json"),
    )
    parser.add_argument("--max-words", type=int, default=1000000)
    args = parser.parse_args()

    run_roots_census(args.corpus, args.out_json, max_words=args.max_words)


if __name__ == "__main__":
    main()

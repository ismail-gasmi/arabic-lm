"""Evaluation script for Hypothesis H1 (shadda round-trip).

Tests: double_to_shadda(shadda_to_double(x)) == x
Evaluates across the full Tashkeela clean corpus.
Reports:
1. All unique words round-trip %
2. Shadda-bearing words round-trip %
3. Full token stream (all running words) round-trip %
"""

import sys
import time
from collections import Counter
from pathlib import Path

from transforms import double_to_shadda, remove_vowels_keep_shadda, shadda_to_double, SHADDA


def evaluate_h1(corpus_path: Path):
    print(f"Evaluating Hypothesis H1 on {corpus_path}...")
    start_time = time.time()

    total_tokens = 0
    tokens_passed = 0

    unique_words = set()
    shadda_words = set()

    # Track failures for linguistic analysis
    shadda_failures = Counter()
    non_shadda_failures = Counter()

    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            for token in line.strip().split():
                # We strip other vowels to focus specifically on the shadda consonant structure
                # as defined in Hypothesis H1: "Writing shadda as a doubled letter loses nothing"
                w = remove_vowels_keep_shadda(token)
                if not w:
                    continue

                total_tokens += 1
                unique_words.add(w)
                has_shadda = SHADDA in w
                if has_shadda:
                    shadda_words.add(w)

                doubled = shadda_to_double(w)
                contracted = double_to_shadda(doubled)

                if contracted == w:
                    tokens_passed += 1
                else:
                    if has_shadda:
                        shadda_failures[w] += 1
                    else:
                        non_shadda_failures[w] += 1

    # Unique word stats
    unique_passed = 0
    for w in unique_words:
        if double_to_shadda(shadda_to_double(w)) == w:
            unique_passed += 1

    shadda_passed = 0
    for w in shadda_words:
        if double_to_shadda(shadda_to_double(w)) == w:
            shadda_passed += 1

    token_pct = (tokens_passed / total_tokens * 100.0) if total_tokens else 0.0
    unique_pct = (unique_passed / len(unique_words) * 100.0) if unique_words else 0.0
    shadda_pct = (shadda_passed / len(shadda_words) * 100.0) if shadda_words else 0.0

    elapsed = time.time() - start_time

    print("\n--- Hypothesis H1 Evaluation Results ---")
    print(f"Corpus file: {corpus_path}")
    print(f"Elapsed time: {elapsed:.2f}s")
    print(f"Total tokens evaluated: {total_tokens:,}")
    print(f"Tokens round-trip: {tokens_passed:,} / {total_tokens:,} ({token_pct:.2f}%)")
    print(f"Total unique words: {len(unique_words):,}")
    print(f"Unique words round-trip: {unique_passed:,} / {len(unique_words):,} ({unique_pct:.2f}%)")
    print(f"Shadda-bearing unique words: {len(shadda_words):,}")
    print(f"Shadda unique words round-trip: {shadda_passed:,} / {len(shadda_words):,} ({shadda_pct:.2f}%)")

    print("\nTop 5 non-shadda words that failed round-trip (inherent double letters):")
    for w, c in non_shadda_failures.most_common(5):
        print(f"  {w} -> doubled={shadda_to_double(w)} -> contracted={double_to_shadda(shadda_to_double(w))} (count: {c})")

    print("\nTop 5 shadda words that failed round-trip (conflict with adjacent letters):")
    for w, c in shadda_failures.most_common(5):
        print(f"  {w} -> doubled={shadda_to_double(w)} -> contracted={double_to_shadda(shadda_to_double(w))} (count: {c})")

    return {
        "total_tokens": total_tokens,
        "token_round_trip_pct": round(token_pct, 2),
        "unique_words": len(unique_words),
        "unique_round_trip_pct": round(unique_pct, 2),
        "shadda_words": len(shadda_words),
        "shadda_round_trip_pct": round(shadda_pct, 2),
    }


if __name__ == "__main__":
    path = Path("/home/smello/ezmo/projects/arabic-lm/data/clean/tashkeela_clean.txt")
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    evaluate_h1(path)

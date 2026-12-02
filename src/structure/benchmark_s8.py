"""
Compute Accounting Benchmark for Task 09 S8.

Measures:
  1. Words/sec of (analyze + segmenter) with and without word cache.
  2. Cache hit rate on dev_wiki text.
  3. Peak RAM footprint.
Outputs results to projects/arabic-lm/results/s8_benchmark_accounting.json.
"""

import json
import logging
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.analyze import (
    analyze_words,
    get_cache_stats,
    reset_cache,
    tokenize_sentence,
)
from structure.segmenter import StructureSegmenter
from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("benchmark_s8")


def get_peak_ram_mb() -> float:
    """Get peak resident memory in MB (Linux: ru_maxrss is in KB)."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_maxrss / 1024.0


def benchmark_pipeline(
    sentences: List[str],
    segmenter: StructureSegmenter,
    use_cache: bool = True,
    warm_up_cache: bool = False,
) -> Dict[str, Any]:
    """Run analyze + segmenter over sentences and measure elapsed time and throughput."""
    if not use_cache:
        reset_cache()
    elif not warm_up_cache:
        reset_cache()

    total_words = 0
    t0 = time.time()

    for sent in sentences:
        tokens = tokenize_sentence(sent)
        total_words += len(tokens)
        if use_cache:
            words_data = analyze_words(tokens)
        else:
            reset_cache()
            words_data = analyze_words(tokens)
        segmenter.segment_sentence(words_data)

    elapsed = time.time() - t0
    wps = total_words / elapsed if elapsed > 0 else 0.0
    stats = get_cache_stats()

    return {
        "total_words": total_words,
        "elapsed_sec": round(elapsed, 4),
        "words_per_sec": round(wps, 1),
        "cache_stats": stats,
        "peak_ram_mb": round(get_peak_ram_mb(), 2),
    }


def main():
    dev_wiki_path = PROJECT_DIR / "data" / "splits" / "dev_wiki.txt"
    out_json = PROJECT_DIR / "results" / "s8_benchmark_accounting.json"

    logger.info("Reading sample of sentences from %s...", dev_wiki_path.name)
    sample_sentences: List[str] = []
    word_budget = 30000  # 30,000 words sample for clean timing comparison
    current_words = 0

    with open(dev_wiki_path, "r", encoding="utf-8") as f:
        for line in f:
            clean = remove_marks(line).strip()
            if not clean:
                continue
            line_w = len(clean.split())
            sample_sentences.append(clean)
            current_words += line_w
            if current_words >= word_budget:
                break

    logger.info("Collected %d sentences with ~%d words", len(sample_sentences), current_words)
    segmenter = StructureSegmenter()

    # 1. Benchmark WITHOUT cache (cold/uncached: resets cache on every sentence)
    logger.info("--- 1. Benchmarking analyze + segmenter WITHOUT cache ---")
    res_no_cache = benchmark_pipeline(sample_sentences, segmenter, use_cache=False)
    logger.info(
        "WITHOUT cache: %d words in %.2fs (%.1f words/sec), peak RAM: %.1f MB",
        res_no_cache["total_words"],
        res_no_cache["elapsed_sec"],
        res_no_cache["words_per_sec"],
        res_no_cache["peak_ram_mb"],
    )

    # 2. Benchmark WITH cache: Pass 1 (Cold Start -> Populating Cache)
    logger.info("--- 2. Benchmarking analyze + segmenter WITH cache (Pass 1 - Cold -> Populating) ---")
    res_cold_cache = benchmark_pipeline(sample_sentences, segmenter, use_cache=True, warm_up_cache=False)
    stats1 = res_cold_cache["cache_stats"]
    hit_rate_pass1 = (stats1["hits"] / (stats1["hits"] + stats1["misses"]) * 100.0) if (stats1["hits"] + stats1["misses"]) > 0 else 0.0
    logger.info(
        "Pass 1: %d words in %.2fs (%.1f words/sec), Cache Hit Rate: %.2f%% (Hits: %d, Misses: %d, Cache Size: %d)",
        res_cold_cache["total_words"],
        res_cold_cache["elapsed_sec"],
        res_cold_cache["words_per_sec"],
        hit_rate_pass1,
        stats1["hits"],
        stats1["misses"],
        stats1["size"],
    )

    # 3. Benchmark WITH cache: Pass 2 (Warm Cache -> High Hit Rate)
    logger.info("--- 3. Benchmarking analyze + segmenter WITH cache (Pass 2 - Warm Cache) ---")
    res_warm_cache = benchmark_pipeline(sample_sentences, segmenter, use_cache=True, warm_up_cache=True)
    stats2 = res_warm_cache["cache_stats"]
    total_calls_pass2 = (stats2["hits"] + stats2["misses"]) - (stats1["hits"] + stats1["misses"])
    hits_pass2 = stats2["hits"] - stats1["hits"]
    hit_rate_pass2 = (hits_pass2 / total_calls_pass2 * 100.0) if total_calls_pass2 > 0 else 0.0
    logger.info(
        "Pass 2 (Warm): %d words in %.2fs (%.1f words/sec), Warm Hit Rate: %.2f%% (Hits: %d / %d calls)",
        res_warm_cache["total_words"],
        res_warm_cache["elapsed_sec"],
        res_warm_cache["words_per_sec"],
        hit_rate_pass2,
        hits_pass2,
        total_calls_pass2,
    )

    # Speedup factor
    speedup = res_warm_cache["words_per_sec"] / res_no_cache["words_per_sec"] if res_no_cache["words_per_sec"] > 0 else 1.0
    logger.info("Cache Speedup Factor: %.2fx", speedup)

    results_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": "HP EliteBook 820 (8 GB RAM, Intel CPU only)",
        "sample_words": current_words,
        "sample_sentences": len(sample_sentences),
        "without_cache": {
            "words_per_sec": res_no_cache["words_per_sec"],
            "elapsed_sec": res_no_cache["elapsed_sec"],
            "total_words": res_no_cache["total_words"],
        },
        "with_cache_cold_populating": {
            "words_per_sec": res_cold_cache["words_per_sec"],
            "elapsed_sec": res_cold_cache["elapsed_sec"],
            "total_words": res_cold_cache["total_words"],
            "hit_rate_pct": round(hit_rate_pass1, 2),
            "hits": stats1["hits"],
            "misses": stats1["misses"],
            "cache_entries": stats1["size"],
        },
        "with_cache_warm": {
            "words_per_sec": res_warm_cache["words_per_sec"],
            "elapsed_sec": res_warm_cache["elapsed_sec"],
            "total_words": res_warm_cache["total_words"],
            "hit_rate_pct": round(hit_rate_pass2, 2),
            "hits": hits_pass2,
            "total_calls": total_calls_pass2,
        },
        "cache_speedup_factor": round(speedup, 2),
        "peak_ram_mb": round(get_peak_ram_mb(), 2),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2, ensure_ascii=False)

    logger.info("Saved S8 compute accounting results to %s", out_json)


if __name__ == "__main__":
    main()

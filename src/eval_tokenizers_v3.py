"""
Evaluate and compare tokenizers: v1, v2, and v3 on dev_wiki_200k_v2.txt (Task 11 R2).

Measures:
- Vocabulary sizes and component breakdown
- Tokens per word (TPW) on dev split
- Fallback rate (% of dev words, excluding punctuation)
- Round-trip reconstruction accuracy (% exact match)
- Gate check: RP v3 fallback <= 10.0% and round trip >= 99.9%
Saves results to projects/arabic-lm/results/b0_tokenizers_v3_comparison.json.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from tokenizers import Tokenizer

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tok_bpe import load_bpe
from tok_rp import RootPatternTokenizer
from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_tok_v3")

PUNCT_MARKS = {".", "،", ":", "(", ")", "-", "؟", "!", "؛", "«", "»", "[", "]", "/", "\\", "—", "–", "…", '"', "'"}


def evaluate_bpe(tokenizer: Tokenizer, words: List[str]) -> Dict[str, Any]:
    """Evaluate Byte-level BPE tokenizer on dev words."""
    total_words = len(words)
    total_tokens = 0
    exact_roundtrip = 0

    t0 = time.time()
    for w in words:
        enc = tokenizer.encode(w)
        total_tokens += len(enc.ids)
        dec = tokenizer.decode(enc.ids)
        if dec == w:
            exact_roundtrip += 1

    tpw = total_tokens / total_words if total_words > 0 else 0.0
    roundtrip_pct = exact_roundtrip / total_words * 100.0 if total_words > 0 else 0.0

    return {
        "vocab_size": tokenizer.get_vocab_size(),
        "tokens_per_word": round(tpw, 3),
        "fallback_rate_pct": 0.0,
        "roundtrip_pct": round(roundtrip_pct, 4),
        "eval_time_sec": round(time.time() - t0, 2),
    }


def evaluate_rp(tokenizer: RootPatternTokenizer, words: List[str]) -> Dict[str, Any]:
    """Evaluate RootPatternTokenizer on dev words."""
    total_words = len(words)
    total_tokens = 0
    exact_roundtrip = 0

    non_punct_words = 0
    fallback_words = 0

    t0 = time.time()
    for w in words:
        rp_info, fb_ids, ww = tokenizer.analyze_word(w)
        ids = tokenizer.encode(w)
        total_tokens += len(ids)

        dec = tokenizer.decode(ids)
        if dec == w:
            exact_roundtrip += 1

        if w not in PUNCT_MARKS:
            non_punct_words += 1
            if fb_ids:
                fallback_words += 1

    tpw = total_tokens / total_words if total_words > 0 else 0.0
    fallback_rate = (fallback_words / non_punct_words * 100.0) if non_punct_words > 0 else 0.0
    roundtrip_pct = exact_roundtrip / total_words * 100.0 if total_words > 0 else 0.0

    return {
        "vocab_size": len(tokenizer.token_to_id),
        "components": {
            "roots": len(tokenizer.roots),
            "patterns": len(tokenizer.patterns),
            "proclitics": len(tokenizer.proclitics),
            "enclitics": len(tokenizer.enclitics),
            "whole_words": len(tokenizer.whole_words),
            "fallback_bpe": tokenizer.fallback.get_vocab_size(),
        },
        "tokens_per_word": round(tpw, 3),
        "fallback_rate_pct": round(fallback_rate, 2),
        "roundtrip_pct": round(roundtrip_pct, 4),
        "eval_time_sec": round(time.time() - t0, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate v1, v2, v3 tokenizers.")
    parser.add_argument("--dev-text", type=Path, default=Path("projects/arabic-lm/data/splits/dev_wiki_200k_v2.txt"))
    parser.add_argument("--out-json", type=Path, default=Path("projects/arabic-lm/results/b0_tokenizers_v3_comparison.json"))
    args = parser.parse_args()

    logger.info("Loading dev words from %s...", args.dev_text)
    words: List[str] = []
    with open(args.dev_text, "r", encoding="utf-8") as f:
        for line in f:
            tokens = line.strip().split()
            words.extend(tokens)
    logger.info("Loaded %d dev words", len(words))

    tok_dir = Path("projects/arabic-lm/data/tokenizers")
    results: Dict[str, Any] = {
        "metadata": {
            "task": "11-R2 Tokenizer Comparison & Gate Verification",
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "dev_words_evaluated": len(words),
        },
        "tokenizers": {},
    }

    # 1. BPE 8k v1
    bpe_v1_path = tok_dir / "bpe_8000.json"
    if bpe_v1_path.exists():
        logger.info("Evaluating BPE 8k v1 (%s)...", bpe_v1_path)
        bpe_v1 = load_bpe(bpe_v1_path)
        results["tokenizers"]["bpe8k_v1"] = evaluate_bpe(bpe_v1, words)

    # 2. BPE 8k v2
    bpe_v2_path = tok_dir / "bpe_8000_v2.json"
    if bpe_v2_path.exists():
        logger.info("Evaluating BPE 8k v2 (%s)...", bpe_v2_path)
        bpe_v2 = load_bpe(bpe_v2_path)
        results["tokenizers"]["bpe8k_v2"] = evaluate_bpe(bpe_v2, words)

    # 3. BPE 8k v3
    bpe_v3_path = tok_dir / "bpe8k_v3" / "tokenizer.json"
    if bpe_v3_path.exists():
        logger.info("Evaluating BPE 8k v3 (%s)...", bpe_v3_path)
        bpe_v3 = load_bpe(bpe_v3_path)
        results["tokenizers"]["bpe8k_v3"] = evaluate_bpe(bpe_v3, words)

    # 4. RP v1
    rp_v1_dir = tok_dir / "rp_tokenizer"
    if rp_v1_dir.exists():
        logger.info("Evaluating RP v1 (%s)...", rp_v1_dir)
        rp_v1 = RootPatternTokenizer.load(rp_v1_dir)
        results["tokenizers"]["rp_v1"] = evaluate_rp(rp_v1, words)

    # 5. RP v2
    rp_v2_dir = tok_dir / "rp_tokenizer_v2"
    if rp_v2_dir.exists():
        logger.info("Evaluating RP v2 (%s)...", rp_v2_dir)
        rp_v2 = RootPatternTokenizer.load(rp_v2_dir)
        results["tokenizers"]["rp_v2"] = evaluate_rp(rp_v2, words)

    # 6. RP v3
    rp_v3_dir = tok_dir / "rp_tokenizer_v3"
    if rp_v3_dir.exists():
        logger.info("Evaluating RP v3 (%s)...", rp_v3_dir)
        rp_v3 = RootPatternTokenizer.load(rp_v3_dir)
        results["tokenizers"]["rp_v3"] = evaluate_rp(rp_v3, words)

    # Gate verification for RP v3
    if "rp_v3" in results["tokenizers"]:
        rp3 = results["tokenizers"]["rp_v3"]
        fb = rp3["fallback_rate_pct"]
        rt = rp3["roundtrip_pct"]
        gate_passed = (fb <= 10.0) and (rt >= 99.9)
        results["gate"] = {
            "fallback_threshold_max": 10.0,
            "fallback_actual_pct": fb,
            "roundtrip_threshold_min": 99.9,
            "roundtrip_actual_pct": rt,
            "passed": gate_passed,
        }
        logger.info("=== Gate Check: Fallback = %.2f%% (<= 10.0%%: %s), Round-Trip = %.4f%% (>= 99.9%%: %s) -> PASSED: %s ===",
                    fb, fb <= 10.0, rt, rt >= 99.9, gate_passed)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info("Saved comparison results to %s", args.out_json)


if __name__ == "__main__":
    main()

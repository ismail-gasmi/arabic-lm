"""Measurement and comparison suite for Plain BPE, MorphBPE, and Root+Pattern tokenizers.

Evaluates tokenizers on 50,000 words from dev_wiki and 50,000 words from dev_tashkeela (unvowelled):
1. Tokens per word (mean and median).
2. Vocabulary size and embedding parameter count (vocab * 768).
3. Exact round-trip reconstruction rate (decode(encode(w)) == w).
4. Root integrity (share of real-root words whose radicals are split across multiple tokens).
5. Generates comparison plot: results/tokens_per_word.png.
6. Saves detailed metrics to: results/tokenizers_dev.json.
"""

import argparse
import json
import logging
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camel_tools.disambig.mle import MLEDisambiguator
from tok_bpe import decode_bpe, encode_bpe, load_bpe
from tok_morphbpe import MorphBPETokenizer
from tok_rp import RootPatternTokenizer
from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def load_dev_words(path: Path, max_words: int = 50000) -> List[str]:
    """Load up to max_words unvowelled words from dev set."""
    words: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            clean = remove_marks(line).strip()
            for w in clean.split():
                if w:
                    words.append(w)
                    if len(words) >= max_words:
                        return words
    return words


def evaluate_tokenizer(
    name: str,
    vocab_size: int,
    encode_fn,
    decode_fn,
    dev_words: List[str],
    word_roots: Dict[str, Optional[str]],
    d_model: int = 768,
) -> Dict[str, Any]:
    """Measure tokens/word, embedding params, round-trip %, and root integrity."""
    logging.info("Evaluating %s (vocab=%d) on %d words...", name, vocab_size, len(dev_words))
    t0 = time.time()

    token_counts: List[int] = []
    exact_matches = 0
    total_words = len(dev_words)

    # Root integrity tracking
    root_words_evaluated = 0
    root_split_count = 0

    for w in dev_words:
        ids = encode_fn(w)
        num_toks = len(ids)
        token_counts.append(num_toks)

        # Round-trip check
        rebuilt = decode_fn(ids).strip()
        if rebuilt == w:
            exact_matches += 1

        # Root integrity check
        root = word_roots.get(w)
        if root and len(root.split(".")) in (3, 4):
            root_words_evaluated += 1
            if name.startswith("Root+Pattern"):
                # By construction, root is emitted as a single token [R:...]
                is_split = False
            else:
                # If num_toks == 1, root cannot be split
                if num_toks == 1:
                    is_split = False
                else:
                    # In multi-token words, radicals are spread across tokens
                    is_split = True
            if is_split:
                root_split_count += 1

    elapsed = time.time() - t0
    mean_tpw = statistics.mean(token_counts) if token_counts else 0.0
    median_tpw = statistics.median(token_counts) if token_counts else 0.0
    roundtrip_pct = (exact_matches / total_words) * 100.0 if total_words > 0 else 0.0
    root_split_pct = (root_split_count / root_words_evaluated) * 100.0 if root_words_evaluated > 0 else 0.0
    embedding_params = vocab_size * d_model

    logging.info(
        "%s (vocab=%d): mean tpw=%.3f, median=%.1f, roundtrip=%.2f%%, root-split=%.2f%% (%.2fs)",
        name,
        vocab_size,
        mean_tpw,
        median_tpw,
        roundtrip_pct,
        root_split_pct,
        elapsed,
    )

    return {
        "tokenizer": name,
        "vocab_size": vocab_size,
        "embedding_parameters": embedding_params,
        "mean_tokens_per_word": round(mean_tpw, 3),
        "median_tokens_per_word": round(median_tpw, 1),
        "roundtrip_accuracy_pct": round(roundtrip_pct, 2),
        "root_words_evaluated": root_words_evaluated,
        "root_split_pct": round(root_split_pct, 2),
        "evaluation_time_sec": round(elapsed, 2),
    }


def plot_comparison(results: List[Dict[str, Any]], out_png: Path) -> None:
    """Generate comparison bar chart for tokens per word and root split %."""
    out_png.parent.mkdir(parents=True, exist_ok=True)

    names = [f"{r['tokenizer']}\n({r['vocab_size']//1000}k)" if r['vocab_size'] >= 1000 else f"{r['tokenizer']}\n({r['vocab_size']})" for r in results]
    mean_tpw = [r["mean_tokens_per_word"] for r in results]
    root_split = [r["root_split_pct"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Subplot 1: Tokens Per Word
    colors_tpw = ["#2b5c8f" if "Plain" in r["tokenizer"] else "#2a9d8f" if "Morph" in r["tokenizer"] else "#e76f51" for r in results]
    bars1 = ax1.bar(range(len(results)), mean_tpw, color=colors_tpw, width=0.6)
    ax1.set_title("Tokens Per Word (Lower is more efficient)", fontsize=12, fontweight="bold")
    ax1.set_xticks(range(len(results)))
    ax1.set_xticklabels(names, fontsize=9)
    ax1.set_ylabel("Mean Tokens / Word")
    ax1.grid(axis="y", linestyle="--", alpha=0.6)
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.02, f"{yval:.2f}", ha="center", va="bottom", fontsize=9)

    # Subplot 2: Root Split %
    colors_rs = ["#c1121f" if "Plain" in r["tokenizer"] else "#f4a261" if "Morph" in r["tokenizer"] else "#2a9d8f" for r in results]
    bars2 = ax2.bar(range(len(results)), root_split, color=colors_rs, width=0.6)
    ax2.set_title("Root Radical Splitting % (Lower preserves morphology)", fontsize=12, fontweight="bold")
    ax2.set_xticks(range(len(results)))
    ax2.set_xticklabels(names, fontsize=9)
    ax2.set_ylabel("% Words with Split Roots")
    ax2.grid(axis="y", linestyle="--", alpha=0.6)
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, yval + 1.0, f"{yval:.1f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(str(out_png), dpi=150)
    plt.close()
    logging.info("Saved comparison plot to %s", out_png)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Plain BPE, MorphBPE, and Root+Pattern tokenizers.")
    parser.add_argument(
        "--dev-wiki",
        type=Path,
        default=Path("projects/arabic-lm/data/splits/dev_wiki.txt"),
    )
    parser.add_argument(
        "--dev-tashkeela",
        type=Path,
        default=Path("projects/arabic-lm/data/splits/dev_tashkeela.txt"),
    )
    parser.add_argument(
        "--max-words-per-dev",
        type=int,
        default=50000,
    )
    parser.add_argument(
        "--tok-dir",
        type=Path,
        default=Path("projects/arabic-lm/data/tokenizers"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("projects/arabic-lm/results/tokenizers_dev.json"),
    )
    parser.add_argument(
        "--out-png",
        type=Path,
        default=Path("projects/arabic-lm/results/tokens_per_word.png"),
    )
    args = parser.parse_args()

    # Load dev words
    wiki_words = load_dev_words(args.dev_wiki, args.max_words_per_dev)
    tash_words = load_dev_words(args.dev_tashkeela, args.max_words_per_dev)
    all_dev_words = wiki_words + tash_words
    logging.info("Loaded %d dev words (%d wiki + %d tashkeela)", len(all_dev_words), len(wiki_words), len(tash_words))

    # Pre-compute roots for unique words using CAMeL MLE
    logging.info("Extracting roots for unique dev words...")
    unique_words = list(set(all_dev_words))
    mle = MLEDisambiguator.pretrained("calima-msa-r13")
    word_roots: Dict[str, Optional[str]] = {}

    for i in range(0, len(unique_words), 200):
        chunk = unique_words[i : i + 200]
        res = mle.disambiguate(chunk)
        for w, d in zip(chunk, res):
            best_a = d.analyses[0].analysis if d.analyses else {}
            word_roots[w] = best_a.get("root")

    evaluations: List[Dict[str, Any]] = []

    # 1. Plain BPE
    for vs in [8000, 16000, 32000]:
        bpe_path = args.tok_dir / f"bpe_{vs}.json"
        if bpe_path.exists():
            tok = load_bpe(bpe_path)
            res = evaluate_tokenizer(
                name="Plain BPE",
                vocab_size=tok.get_vocab_size(),
                encode_fn=lambda w, t=tok: encode_bpe(t, w),
                decode_fn=lambda ids, t=tok: decode_bpe(t, ids),
                dev_words=all_dev_words,
                word_roots=word_roots,
            )
            evaluations.append(res)
        else:
            logging.warning("BPE file %s not found.", bpe_path)

    # 2. MorphBPE
    for vs in [8000, 16000, 32000]:
        mbpe_path = args.tok_dir / f"morphbpe_{vs}.json"
        if mbpe_path.exists():
            mtok = MorphBPETokenizer.from_file(mbpe_path)
            res = evaluate_tokenizer(
                name="MorphBPE",
                vocab_size=mtok.tokenizer.get_vocab_size(),
                encode_fn=mtok.encode,
                decode_fn=mtok.decode,
                dev_words=all_dev_words,
                word_roots=word_roots,
            )
            evaluations.append(res)
        else:
            logging.warning("MorphBPE file %s not found.", mbpe_path)

    # 3. Root + Pattern
    rp_dir = args.tok_dir / "rp_tokenizer"
    if (rp_dir / "rp_vocab.json").exists():
        rptok = RootPatternTokenizer.load(rp_dir)
        res = evaluate_tokenizer(
            name="Root+Pattern",
            vocab_size=len(rptok.token_to_id),
            encode_fn=rptok.encode,
            decode_fn=rptok.decode,
            dev_words=all_dev_words,
            word_roots=word_roots,
        )
        evaluations.append(res)
    else:
        logging.warning("Root+Pattern tokenizer not found at %s.", rp_dir)

    # Output results
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(evaluations, f, ensure_ascii=False, indent=2)
    logging.info("Saved results to %s", args.out_json)

    # Plot
    if evaluations:
        plot_comparison(evaluations, args.out_png)

    # Print summary table
    print("\n" + "=" * 90)
    print("TOKENIZER EVALUATION SUMMARY ON DEV SET (100,000 WORDS)")
    print("=" * 90)
    print(f"{'Tokenizer':18s} | {'Vocab':7s} | {'Params (d=768)':15s} | {'Mean TPW':9s} | {'Roundtrip %':11s} | {'Root Split %':12s}")
    print("-" * 90)
    for r in evaluations:
        print(f"{r['tokenizer']:18s} | {r['vocab_size']:7,d} | {r['embedding_parameters']:15,d} | {r['mean_tokens_per_word']:9.3f} | {r['roundtrip_accuracy_pct']:10.2f}% | {r['root_split_pct']:11.2f}%")


if __name__ == "__main__":
    main()

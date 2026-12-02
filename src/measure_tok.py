"""Comprehensive Tokenizer Measurement Suite (Task 02 - T5).

Evaluates 9 tokenizers on dev_wiki and dev_tashkeela separately (unvowelled):
- Plain BPE (8k, 16k, 32k)
- MorphBPE (8k, 16k, 32k)
- Root + Pattern
- GPT-2 (reference)
- AraBERT v02 (reference)

Metrics computed per tokenizer on each dev set:
1. Tokens per word: Mean, Median, 95th Percentile
2. Vocabulary: Nominal size and Active entries used on dev
3. Embedding parameter count at d_model = 256 (vocab * 256)
4. Exact round-trip rate: decode(encode(w)) == w
5. RP Fallback rate: % of words falling back to 2k BPE
6. Root integrity: % of real-root words whose root radicals sit inside a single token
7. Saves results to results/tokenizers_dev.json and results/tokens_per_word.png
"""

import argparse
import json
import logging
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camel_tools.disambig.mle import MLEDisambiguator
from tok_bpe import decode_bpe, encode_bpe, load_bpe
from tok_morphbpe import MorphBPETokenizer
from tok_rp import RootPatternTokenizer
from transforms import remove_marks
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def load_dev_words(path: Path, max_words: int = 50000) -> List[str]:
    """Load up to max_words unvowelled words from a dev set."""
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


def measure_single_tokenizer(
    name: str,
    vocab_size: int,
    encode_fn,
    decode_fn,
    words: List[str],
    word_roots: Dict[str, Optional[str]],
    is_rp: bool = False,
    rp_tokenizer: Optional[RootPatternTokenizer] = None,
    d_model: int = 256,
) -> Dict[str, Any]:
    """Measure all required metrics on a dataset for one tokenizer."""
    logging.info("Measuring %s on %d words...", name, len(words))
    t0 = time.time()

    token_lengths: List[int] = []
    active_vocab: Set[int] = set()
    exact_matches = 0
    total_words = len(words)

    # Root integrity
    real_root_words = 0
    root_intact_count = 0

    # RP Fallback
    rp_fallback_count = 0

    for w in words:
        ids = encode_fn(w)
        num_toks = len(ids)
        token_lengths.append(num_toks)
        active_vocab.update(ids)

        # Roundtrip check
        rebuilt = decode_fn(ids).strip()
        if rebuilt == w:
            exact_matches += 1

        # Root integrity check
        root = word_roots.get(w)
        if root and len(root.split(".")) in (3, 4):
            real_root_words += 1
            if is_rp and rp_tokenizer is not None:
                # RP emits root as single token [R:...] for analyzed words
                res = rp_tokenizer.analyze_word(w)
                if len(res) == 3:
                    rp_info, fb_ids, ww = res
                else:
                    rp_info, fb_ids = res
                    ww = None

                if rp_info is not None:
                    root_intact_count += 1
                elif ww is not None:
                    root_intact_count += 1
                else:
                    if len(fb_ids) == 1:
                        root_intact_count += 1
            else:
                # For BPE / MorphBPE / Pretrained:
                # If word is 1 token, the root is intact within that token.
                if num_toks == 1:
                    root_intact_count += 1

        # RP fallback check
        if is_rp and rp_tokenizer is not None:
            res = rp_tokenizer.analyze_word(w)
            if len(res) == 3:
                rp_info, fb_ids, ww = res
                if rp_info is None and ww is None:
                    rp_fallback_count += 1
            else:
                rp_info, fb_ids = res
                if rp_info is None:
                    rp_fallback_count += 1

    elapsed = time.time() - t0
    mean_tpw = statistics.mean(token_lengths) if token_lengths else 0.0
    median_tpw = statistics.median(token_lengths) if token_lengths else 0.0
    p95_tpw = float(np.percentile(token_lengths, 95)) if token_lengths else 0.0
    roundtrip_pct = (exact_matches / total_words) * 100.0 if total_words > 0 else 0.0
    root_integrity_pct = (root_intact_count / real_root_words) * 100.0 if real_root_words > 0 else 0.0
    fallback_rate_pct = (rp_fallback_count / total_words) * 100.0 if (is_rp and total_words > 0) else None

    embedding_params = vocab_size * d_model

    return {
        "tokenizer": name,
        "vocab_nominal": vocab_size,
        "vocab_active": len(active_vocab),
        "embedding_params_d256": embedding_params,
        "mean_tpw": round(mean_tpw, 3),
        "median_tpw": round(median_tpw, 1),
        "p95_tpw": round(p95_tpw, 1),
        "roundtrip_pct": round(roundtrip_pct, 2),
        "root_integrity_pct": round(root_integrity_pct, 2),
        "fallback_rate_pct": round(fallback_rate_pct, 2) if fallback_rate_pct is not None else "N/A",
        "eval_seconds": round(elapsed, 2),
    }


def generate_plot(wiki_metrics: List[Dict[str, Any]], tash_metrics: List[Dict[str, Any]], out_png: Path) -> None:
    """Generate side-by-side comparison bar chart for tokens/word and root integrity."""
    out_png.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    labels = [m["tokenizer"].replace(" ", "\n") for m in wiki_metrics]
    x = np.arange(len(labels))
    width = 0.35

    # 1. Tokens Per Word
    wiki_tpw = [m["mean_tpw"] for m in wiki_metrics]
    tash_tpw = [m["mean_tpw"] for m in tash_metrics]

    rects1 = ax1.bar(x - width/2, wiki_tpw, width, label="dev_wiki", color="#1d3557")
    rects2 = ax1.bar(x + width/2, tash_tpw, width, label="dev_tashkeela", color="#457b9d")

    ax1.set_ylabel("Tokens per Word (Lower is better)", fontsize=11)
    ax1.set_title("Tokens Per Word Across Tokenizers", fontsize=12, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    for bar in rects1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.05, f"{yval:.2f}", ha="center", va="bottom", fontsize=7)
    for bar in rects2:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.05, f"{yval:.2f}", ha="center", va="bottom", fontsize=7)

    # 2. Root Integrity %
    wiki_ri = [m["root_integrity_pct"] for m in wiki_metrics]
    tash_ri = [m["root_integrity_pct"] for m in tash_metrics]

    rects3 = ax2.bar(x - width/2, wiki_ri, width, label="dev_wiki", color="#2a9d8f")
    rects4 = ax2.bar(x + width/2, tash_ri, width, label="dev_tashkeela", color="#e76f51")

    ax2.set_ylabel("Root Integrity % (Single-Token Preservation)", fontsize=11)
    ax2.set_title("Root Integrity (Share with Intact Root)", fontsize=12, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylim(0, 115)
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    for bar in rects3:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 1.5, f"{yval:.1f}%", ha="center", va="bottom", fontsize=7)
    for bar in rects4:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 1.5, f"{yval:.1f}%", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    plt.savefig(str(out_png), dpi=150)
    plt.close()
    logging.info("Saved tokens_per_word.png to %s", out_png)


def main():
    parser = argparse.ArgumentParser(description="Task 02 - T5: Tokenizer Comparative Evaluation.")
    parser.add_argument("--dev-wiki", type=Path, default=Path("projects/arabic-lm/data/splits/dev_wiki.txt"))
    parser.add_argument("--dev-tashkeela", type=Path, default=Path("projects/arabic-lm/data/splits/dev_tashkeela.txt"))
    parser.add_argument("--tok-dir", type=Path, default=Path("projects/arabic-lm/data/tokenizers"))
    parser.add_argument("--max-words", type=int, default=50000)
    parser.add_argument("--out-json", type=Path, default=Path("projects/arabic-lm/results/tokenizers_dev.json"))
    parser.add_argument("--out-png", type=Path, default=Path("projects/arabic-lm/results/tokens_per_word.png"))
    args = parser.parse_args()

    # Load words
    wiki_words = load_dev_words(args.dev_wiki, args.max_words)
    tash_words = load_dev_words(args.dev_tashkeela, args.max_words)
    logging.info("Loaded %d dev_wiki words and %d dev_tashkeela words", len(wiki_words), len(tash_words))

    # Pre-compute roots for dev vocabulary
    logging.info("Extracting roots for dev vocabulary...")
    all_unique = list(set(wiki_words + tash_words))
    mle = MLEDisambiguator.pretrained("calima-msa-r13")
    word_roots: Dict[str, Optional[str]] = {}
    for i in range(0, len(all_unique), 500):
        chunk = all_unique[i : i + 500]
        res = mle.disambiguate(chunk)
        for w, d in zip(chunk, res):
            best_a = d.analyses[0].analysis if d.analyses else {}
            word_roots[w] = best_a.get("root")

    # Load tokenizers
    logging.info("Loading tokenizers...")
    tokenizers_dict: Dict[str, Dict[str, Any]] = {}

    # 1-3. Plain BPE
    for vs in [8000, 16000, 32000]:
        p = args.tok_dir / f"bpe_{vs}.json"
        tok = load_bpe(p)
        tokenizers_dict[f"Plain BPE {vs//1000}k"] = {
            "vocab": tok.get_vocab_size(),
            "encode": lambda w, t=tok: encode_bpe(t, w),
            "decode": lambda ids, t=tok: decode_bpe(t, ids),
            "is_rp": False,
            "rp_tok": None,
        }

    # 4-6. MorphBPE
    for vs in [8000, 16000, 32000]:
        p = args.tok_dir / f"morphbpe_{vs}.json"
        mtok = MorphBPETokenizer.from_file(p)
        tokenizers_dict[f"MorphBPE {vs//1000}k"] = {
            "vocab": mtok.tokenizer.get_vocab_size(),
            "encode": mtok.encode,
            "decode": mtok.decode,
            "is_rp": False,
            "rp_tok": None,
        }

    # 7. Root + Pattern v1 (top-50 bug reference)
    rp_v1_dir = args.tok_dir / "rp_tokenizer_v1"
    if rp_v1_dir.exists():
        try:
            rptok_v1 = RootPatternTokenizer.load(rp_v1_dir)
            tokenizers_dict["RP v1 (top-50 bug)"] = {
                "vocab": len(rptok_v1.token_to_id),
                "encode": rptok_v1.encode,
                "decode": rptok_v1.decode,
                "is_rp": True,
                "rp_tok": rptok_v1,
            }
        except Exception as e:
            logging.warning("Could not load RP v1: %s", e)

    # 8. Root + Pattern v2
    rp_dir = args.tok_dir / "rp_tokenizer"
    if rp_dir.exists():
        rptok = RootPatternTokenizer.load(rp_dir)
        tokenizers_dict["RP v2"] = {
            "vocab": len(rptok.token_to_id),
            "encode": rptok.encode,
            "decode": rptok.decode,
            "is_rp": True,
            "rp_tok": rptok,
        }

    # 9. GPT-2 reference
    gpt2_tok = AutoTokenizer.from_pretrained("gpt2")
    tokenizers_dict["GPT-2 (ref)"] = {
        "vocab": len(gpt2_tok),
        "encode": lambda w, t=gpt2_tok: t.encode(w, add_special_tokens=False),
        "decode": lambda ids, t=gpt2_tok: t.decode(ids),
        "is_rp": False,
        "rp_tok": None,
    }

    # 9. AraBERT reference
    arabert_tok = AutoTokenizer.from_pretrained("aubmindlab/bert-base-arabertv02")
    tokenizers_dict["AraBERT (ref)"] = {
        "vocab": len(arabert_tok),
        "encode": lambda w, t=arabert_tok: t.encode(w, add_special_tokens=False),
        "decode": lambda ids, t=arabert_tok: t.decode(ids),
        "is_rp": False,
        "rp_tok": None,
    }

    # Measure on both dev sets
    results_wiki: List[Dict[str, Any]] = []
    results_tash: List[Dict[str, Any]] = []

    logging.info("=== Running Measurements on dev_wiki ===")
    for name, t_info in tokenizers_dict.items():
        m = measure_single_tokenizer(
            name=name,
            vocab_size=t_info["vocab"],
            encode_fn=t_info["encode"],
            decode_fn=t_info["decode"],
            words=wiki_words,
            word_roots=word_roots,
            is_rp=t_info["is_rp"],
            rp_tokenizer=t_info["rp_tok"],
        )
        results_wiki.append(m)

    logging.info("=== Running Measurements on dev_tashkeela ===")
    for name, t_info in tokenizers_dict.items():
        m = measure_single_tokenizer(
            name=name,
            vocab_size=t_info["vocab"],
            encode_fn=t_info["encode"],
            decode_fn=t_info["decode"],
            words=tash_words,
            word_roots=word_roots,
            is_rp=t_info["is_rp"],
            rp_tokenizer=t_info["rp_tok"],
        )
        results_tash.append(m)

    # Save to JSON
    out_data = {
        "dev_wiki": results_wiki,
        "dev_tashkeela": results_tash,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out_data, f, ensure_ascii=False, indent=2)
    logging.info("Saved JSON results to %s", args.out_json)

    # Plot
    generate_plot(results_wiki, results_tash, args.out_png)

    # Print markdown table
    print("\n" + "=" * 115)
    print("TOKENIZER COMPARATIVE MEASUREMENTS (Task 02 - T5)")
    print("=" * 115)
    print(f"{'Tokenizer':16s} | {'Vocab':7s} | {'Params(d256)':12s} | {'Wiki TPW':8s} | {'Wiki P95':8s} | {'Wiki RI%':8s} | {'Tash TPW':8s} | {'Tash RI%':8s} | {'Roundtrip%':10s}")
    print("-" * 115)
    for w_m, t_m in zip(results_wiki, results_tash):
        print(f"{w_m['tokenizer']:16s} | {w_m['vocab_nominal']:7,d} | {w_m['embedding_params_d256']:12,d} | {w_m['mean_tpw']:8.3f} | {w_m['p95_tpw']:8.1f} | {w_m['root_integrity_pct']:7.1f}% | {t_m['mean_tpw']:8.3f} | {t_m['root_integrity_pct']:7.1f}% | {w_m['roundtrip_pct']:9.1f}%")


if __name__ == "__main__":
    main()

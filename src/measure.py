"""Compute redundancy numbers (Bits per character and Tokens per word) for Arabic text.

Evaluates character n-gram models (n=1 to 6 with smoothing) and tokenizers
(GPT-2 BPE and AraBERT) on original and transformed Arabic corpora.
Produces results table and saves comparison chart to results/bpc.png.
"""

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from transformers import AutoTokenizer

from transforms import (
    dotless,
    edge_dots_only,
    merge_dal_ra,
    remove_marks,
    remove_vowels_keep_shadda,
    shadda_to_double,
)


class CharNGramModel:
    """Character n-gram language model with Lidstone (Add-k) smoothing."""

    def __init__(self, n: int, k: float = 0.05):
        self.n = n
        self.k = k
        self.vocab = set()
        self.counts = defaultdict(Counter)
        self.context_totals = Counter()
        self.unigram_counts = Counter()
        self.total_chars = 0

    def fit(self, text: str):
        self.vocab = set(text)
        self.total_chars = len(text)
        if self.n == 1:
            self.unigram_counts.update(text)
            return

        n = self.n
        for i in range(n - 1, len(text)):
            ctx = text[i - n + 1 : i]
            char = text[i]
            self.counts[ctx][char] += 1
            self.context_totals[ctx] += 1
        self.unigram_counts.update(text)

    def bits_per_character(self, test_text: str) -> float:
        if not test_text:
            return 0.0

        v_size = max(len(self.vocab), 1)
        k = self.k
        n = self.n
        log_prob_sum = 0.0
        evaluated_chars = 0

        if n == 1:
            total_tokens = self.total_chars + k * v_size
            for ch in test_text:
                count = self.unigram_counts.get(ch, 0)
                prob = (count + k) / total_tokens
                log_prob_sum += math.log2(prob)
                evaluated_chars += 1
            return -log_prob_sum / evaluated_chars if evaluated_chars else 0.0

        for i in range(n - 1, len(test_text)):
            ctx = test_text[i - n + 1 : i]
            char = test_text[i]
            ctx_total = self.context_totals.get(ctx, 0)
            char_count = self.counts[ctx].get(char, 0)

            # Lidstone smoothed conditional probability
            prob = (char_count + k) / (ctx_total + k * v_size)
            log_prob_sum += math.log2(prob)
            evaluated_chars += 1

        return -log_prob_sum / evaluated_chars if evaluated_chars else 0.0


def apply_transform(transform_name: str, text: str) -> str:
    if transform_name == "original":
        return text
    elif transform_name == "remove_marks":
        return remove_marks(text)
    elif transform_name == "shadda_to_double":
        # Keep shadda while stripping short vowels, then expand shadda to double letter
        return shadda_to_double(remove_vowels_keep_shadda(text))
    elif transform_name == "dotless":
        return dotless(text)
    elif transform_name == "merge_dal_ra":
        return merge_dal_ra(dotless(text))
    elif transform_name == "edge_dots_only":
        return edge_dots_only(remove_marks(text))
    else:
        raise ValueError(f"Unknown transform: {transform_name}")


def measure_tokenizers(
    text: str, gpt2_tok, arabert_tok, max_words: int = 50000
) -> Tuple[float, float]:
    """Measure tokens per word for GPT-2 and AraBERT."""
    words = text.split()
    if len(words) > max_words:
        sample_words = words[:max_words]
    else:
        sample_words = words

    word_count = len(sample_words)
    if word_count == 0:
        return 0.0, 0.0

    chunk_size = 200

    # GPT-2 tokenization in chunks
    gpt2_token_count = 0
    for i in range(0, len(sample_words), chunk_size):
        chunk_text = " ".join(sample_words[i : i + chunk_size])
        tokens = gpt2_tok.encode(chunk_text, truncation=False)
        gpt2_token_count += len(tokens)
    tpw_gpt2 = round(gpt2_token_count / word_count, 3)

    # AraBERT tokenization in chunks
    arabert_token_count = 0
    for i in range(0, len(sample_words), chunk_size):
        chunk_text = " ".join(sample_words[i : i + chunk_size])
        tokens = arabert_tok.encode(chunk_text, add_special_tokens=False)
        arabert_token_count += len(tokens)
    tpw_arabert = round(arabert_token_count / word_count, 3)

    return tpw_gpt2, tpw_arabert


def run_redundancy_measurements(
    corpus_path: Path,
    out_table_path: Path,
    out_plot_path: Path,
    max_words: int = 200000,
    train_ratio: float = 0.90,
) -> Dict[str, any]:
    print(f"Loading corpus from {corpus_path} (max_words={max_words:,})...")
    words = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            for w in line.strip().split():
                words.append(w)
                if len(words) >= max_words:
                    break
            if len(words) >= max_words:
                break

    split_idx = int(len(words) * train_ratio)
    train_raw = " ".join(words[:split_idx])
    test_raw = " ".join(words[split_idx:])

    print(f"Corpus split: {split_idx:,} train words, {len(words) - split_idx:,} test words")

    print("Loading tokenizers (GPT-2 and AraBERT)...")
    gpt2_tok = AutoTokenizer.from_pretrained("gpt2")
    arabert_tok = AutoTokenizer.from_pretrained("aubmindlab/bert-base-arabertv02")

    transforms = [
        ("original", "Original (Fully Vowelled)"),
        ("remove_marks", "No Marks (Unvowelled)"),
        ("shadda_to_double", "Shadda to Double Consonant"),
        ("dotless", "Dotless Skeleton (Rasm)"),
        ("merge_dal_ra", "Merge Dal / Raa"),
        ("edge_dots_only", "Edge Dots Only (1st & Last)"),
    ]

    results = []
    n_values = [1, 2, 3, 4, 5, 6]

    for key, label in transforms:
        print(f"\nProcessing transform: {label} ({key})...")
        train_transformed = apply_transform(key, train_raw)
        test_transformed = apply_transform(key, test_raw)

        print(f"  Train chars: {len(train_transformed):,}, Test chars: {len(test_transformed):,}")

        # Measure bits per character for n = 1 to 6
        bpc_scores = {}
        for n in n_values:
            model = CharNGramModel(n=n, k=0.05)
            model.fit(train_transformed)
            bpc = model.bits_per_character(test_transformed)
            bpc_scores[f"bpc_n{n}"] = round(bpc, 3)
            print(f"    n={n}: {bpc:.3f} bits/char")

        # Measure tokens per word
        tpw_gpt2, tpw_arabert = measure_tokenizers(test_transformed, gpt2_tok, arabert_tok)
        print(f"    Tokens/word: GPT-2 = {tpw_gpt2}, AraBERT = {tpw_arabert}")

        row = {
            "transform_key": key,
            "transform_label": label,
            "tpw_gpt2": tpw_gpt2,
            "tpw_arabert": tpw_arabert,
        }
        row.update(bpc_scores)
        results.append(row)

    # Save results JSON
    out_table_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_table_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {out_table_path}")

    # Generate plot bpc.png
    out_plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6), dpi=150)
    markers = ["o", "s", "^", "D", "v", "x"]

    for idx, row in enumerate(results):
        y_vals = [row[f"bpc_n{n}"] for n in n_values]
        plt.plot(
            n_values,
            y_vals,
            marker=markers[idx % len(markers)],
            linewidth=2,
            label=row["transform_label"],
        )

    plt.title("Arabic Text Redundancy: Bits Per Character vs n-gram Order (Phase 2)", fontsize=13)
    plt.xlabel("Character n-gram Order (n)", fontsize=11)
    plt.ylabel("Bits Per Character (BPC)", fontsize=11)
    plt.xticks(n_values)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    plt.savefig(out_plot_path)
    plt.close()
    print(f"Chart saved to {out_plot_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Measure Arabic text redundancy")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("/home/smello/ezmo/projects/arabic-lm/data/clean/tashkeela_clean.txt"),
    )
    parser.add_argument(
        "--out-table",
        type=Path,
        default=Path("/home/smello/ezmo/projects/arabic-lm/results/redundancy_table.json"),
    )
    parser.add_argument(
        "--out-plot",
        type=Path,
        default=Path("/home/smello/ezmo/projects/arabic-lm/results/bpc.png"),
    )
    parser.add_argument("--max-words", type=int, default=200000)
    args = parser.parse_args()

    run_redundancy_measurements(
        corpus_path=args.corpus,
        out_table_path=args.out_table,
        out_plot_path=args.out_plot,
        max_words=args.max_words,
    )


if __name__ == "__main__":
    main()

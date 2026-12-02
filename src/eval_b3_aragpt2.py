"""Evaluation of published reference model AraGPT2 on dev text (Task 08 - Part B3).

Evaluates aubmindlab/aragpt2-base (~135M parameters) on the SAME dev text used in A5:
- 200,000 words of dev_wiki.txt (windows of 128 words, identical to A5)
- Computes Bits Per Character (BPC) using surface character count (with spaces)
- Computes Bits Per Word (BPW) and Bits Per Token (BPT)
- Saves results to projects/arabic-lm/results/b3_aragpt2_dev_bpc.json
"""

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.data import (
    build_sentence_aware_windows,
    compute_window_characters,
    create_128_word_windows,
    load_corpus_words,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_b3_aragpt2")


def evaluate_aragpt2_bpc(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    windows: List[List[str]],
    device: torch.device,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Compute bits per character on windows of surface text."""
    model.eval()
    total_nats = 0.0
    total_chars = 0
    total_tokens = 0
    total_words = sum(len(w) for w in windows)

    t0 = time.time()
    logger.info("Evaluating AraGPT2 on %d windows (%d words)...", len(windows), total_words)

    for i in range(0, len(windows), batch_size):
        batch_wins = windows[i : i + batch_size]
        batch_texts = [" ".join(win) for win in batch_wins]
        batch_chars = sum(compute_window_characters(win) for win in batch_wins)

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=1024,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits  # [B, T, V]

            # Shift logits and targets for causal language modeling
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            shift_mask = attention_mask[:, 1:].contiguous()

            # Cross entropy over valid tokens
            flat_logits = shift_logits.view(-1, shift_logits.size(-1))
            flat_labels = shift_labels.view(-1)
            valid = shift_mask.view(-1).bool()

            if valid.sum() > 0:
                loss = F.cross_entropy(flat_logits[valid], flat_labels[valid], reduction="sum")
                total_nats += loss.item()
                total_tokens += valid.sum().item()

        total_chars += batch_chars
        if (i // batch_size) % 50 == 0:
            logger.info("Processed %d / %d windows...", i, len(windows))

    elapsed = time.time() - t0
    total_bits = total_nats / math.log(2.0)
    bpc = total_bits / total_chars if total_chars > 0 else 0.0
    bpt = total_bits / total_tokens if total_tokens > 0 else 0.0
    bpw = total_bits / total_words if total_words > 0 else 0.0

    logger.info(
        "Evaluation finished in %.2fs: BPC=%.4f, BPW=%.4f, BPT=%.4f (chars=%d, tokens=%d)",
        elapsed, bpc, bpw, bpt, total_chars, total_tokens,
    )

    return {
        "model": "aubmindlab/aragpt2-base",
        "num_windows": len(windows),
        "total_words": total_words,
        "total_chars": total_chars,
        "total_tokens": total_tokens,
        "total_bits": round(total_bits, 2),
        "dev_bpc": round(bpc, 4),
        "dev_bpw": round(bpw, 4),
        "dev_bpt": round(bpt, 4),
        "elapsed_sec": round(elapsed, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate AraGPT2 reference on dev text.")
    parser.add_argument("--dev-corpus", type=str, default=str(PROJECT_DIR / "data" / "splits" / "dev_wiki.txt"), help="Path to dev corpus.")
    parser.add_argument("--eval-words", type=int, default=200000, help="Number of words to evaluate.")
    parser.add_argument("--window-size", type=int, default=128, help="Window size in words.")
    parser.add_argument("--batch-size", type=int, default=16, help="Evaluation batch size.")
    parser.add_argument("--out-json", type=str, default=str(PROJECT_DIR / "results" / "b3_aragpt2_dev_bpc_v2.json"), help="Output json path.")
    parser.add_argument("--legacy", action="store_true", default=False, help="Use legacy fixed 128-word windows instead of sentence-aware.")
    parser.add_argument("--device", type=str, default="cpu", help="Device to use.")
    args = parser.parse_args()

    device = torch.device(args.device)
    logger.info("Using device: %s", device)

    model_name = "aubmindlab/aragpt2-base"
    logger.info("Loading tokenizer and model: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    emb_params = model.get_input_embeddings().weight.numel()
    non_emb_params = total_params - emb_params
    logger.info(
        "AraGPT2 params: total = %s (%d), emb = %s (%d), non_emb = %s (%d)",
        f"{total_params:,}", total_params, f"{emb_params:,}", emb_params, f"{non_emb_params:,}", non_emb_params,
    )

    if args.legacy:
        logger.info("Loading %d words from %s (legacy fixed 128-word windows)...", args.eval_words, args.dev_corpus)
        words = load_corpus_words(args.dev_corpus, max_words=args.eval_words)
        windows = create_128_word_windows(words, window_size=args.window_size)
    else:
        logger.info("Loading %d words from %s (v2 sentence-aware windows)...", args.eval_words, args.dev_corpus)
        windows, words_count = build_sentence_aware_windows(args.dev_corpus, max_words=args.eval_words, window_size=args.window_size)

    logger.info("Created %d windows (%d words)", len(windows), sum(len(w) for w in windows))

    res = evaluate_aragpt2_bpc(
        model=model,
        tokenizer=tokenizer,
        windows=windows,
        device=device,
        batch_size=args.batch_size,
    )

    out_file = Path(args.out_json)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    
    output_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_metadata": {
            "model_id": "aubmindlab/aragpt2-base",
            "architecture": "GPT-2 Decoder (12 layers, 12 heads, 768 d_model)",
            "total_params": total_params,
            "embedding_params": emb_params,
            "non_embedding_params": non_emb_params,
            "vocab_size": tokenizer.vocab_size,
            "training_data": "Arabic Wikipedia + OSCAR + news corpora (~77 GB uncompressed text, ~8.5B tokens)",
            "context_length": 1024,
            "training_overlap_note": "Trained on Arabic Wikipedia, which may include or overlap with our dev split text.",
        },
        "windowing": "sentence_aware_v2" if not args.legacy else "fixed_128_words",
        "dev_wiki_bpc_eval": res,
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    logger.info("Saved AraGPT2 reference evaluation to %s", out_file)


if __name__ == "__main__":
    main()

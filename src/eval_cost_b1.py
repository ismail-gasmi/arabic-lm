"""Cost and Efficiency Benchmark Suite (Task 08 - Part B1).

Measures for plain BPE (8k, 16k, 32k), MorphBPE (8k, 16k, 32k), RP v2, AraBERT, AraGPT2, GPT-2:
1. Tokenizer efficiency on dev_wiki and dev_tashkeela:
   - tokens per word
   - tokens per 1,000 characters
   - characters per token
   - vocabulary size and embedding parameters
2. Model parameters and checkpoint file size on disk for A5 models:
   - bpe8k_flat, rp_flat, bpe8k_pooled, rp_pooled
3. Training throughput (words/sec) across seeds 101-103
4. Inference latency (ms per 1,000 words) on EZMO CPU
5. Synthesis and plain cost comparison.
"""

import argparse
import gc
import json
import logging
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tok_bpe import decode_bpe, encode_bpe, load_bpe
from tok_morphbpe import MorphBPETokenizer
from tok_rp import RootPatternTokenizer
from transforms import remove_marks
from lm.model import GPTDecoder, LMConfig
from lm.pooled import PooledLMConfig, WordPooledLM
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_cost_b1")


def load_dev_words(path: Path, max_words: int = 50000) -> Tuple[List[str], int]:
    """Load up to max_words unvowelled words and compute total character count."""
    words: List[str] = []
    total_chars = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            clean = remove_marks(line).strip()
            for w in clean.split():
                if w:
                    words.append(w)
                    total_chars += len(w)
                    if len(words) >= max_words:
                        return words, total_chars
    return words, total_chars


def evaluate_tokenizer_efficiency(
    name: str,
    vocab_size: int,
    encode_fn: Callable[[str], List[int]],
    words: List[str],
    total_chars: int,
) -> Dict[str, Any]:
    """Evaluate tokens per word, tokens per 1k chars, and chars per token."""
    t0 = time.time()
    total_tokens = 0
    token_counts: List[int] = []

    for w in words:
        tok_ids = encode_fn(w)
        num_toks = len(tok_ids)
        token_counts.append(num_toks)
        total_tokens += num_toks

    elapsed = time.time() - t0
    n_words = len(words)
    mean_tpw = total_tokens / n_words if n_words > 0 else 0.0
    median_tpw = statistics.median(token_counts) if token_counts else 0.0
    tokens_per_1k_chars = (total_tokens / total_chars * 1000.0) if total_chars > 0 else 0.0
    chars_per_token = (total_chars / total_tokens) if total_tokens > 0 else 0.0

    return {
        "tokenizer": name,
        "vocab_size": vocab_size,
        "total_words": n_words,
        "total_chars": total_chars,
        "total_tokens": total_tokens,
        "mean_tokens_per_word": round(mean_tpw, 4),
        "median_tokens_per_word": round(median_tpw, 2),
        "tokens_per_1k_chars": round(tokens_per_1k_chars, 2),
        "chars_per_token": round(chars_per_token, 3),
        "embedding_params_d128": vocab_size * 128,
        "embedding_params_d768": vocab_size * 768,
        "elapsed_sec": round(elapsed, 2),
    }


def load_a5_model(arm: str, ckpt_path: Path, device: torch.device) -> nn.Module:
    """Load model architecture and weights from checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device)
    config_path = SRC_DIR / "lm" / "configs" / f"{arm}.json"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    model_type = cfg.get("model_type", "flat")
    vocab_size = cfg.get("vocab_size", 8000)

    if model_type == "flat":
        lm_cfg = LMConfig(
            d_model=cfg.get("d_model", 128),
            n_layers=cfg.get("n_layers", 4),
            n_heads=cfg.get("n_heads", 4),
            vocab_size=vocab_size,
            max_seq_len=cfg.get("max_seq_len", 512),
            dropout=0.0,
        )
        model = GPTDecoder(lm_cfg).to(device)
    elif model_type == "pooled":
        p_cfg = PooledLMConfig(
            d_model=cfg.get("d_model", 128),
            n_layers=cfg.get("n_layers", 4),
            n_heads=cfg.get("n_heads", 4),
            vocab_size=vocab_size,
            max_tokens_per_word=cfg.get("max_tokens_per_word", 8),
            n_local_layers=cfg.get("n_local_layers", 1),
            dropout=0.0,
        )
        model = WordPooledLM(p_cfg).to(device)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def benchmark_cpu_inference(
    model: nn.Module,
    model_type: str,
    words: List[str],
    tokenizer_type: str,
    tokenizer_obj: Any,
    device: torch.device,
    n_words: int = 1000,
    n_repeats: int = 10,
) -> Dict[str, Any]:
    """Measure inference latency per n_words on CPU."""
    eval_words = words[:n_words]
    
    if model_type == "flat":
        # Flat model: tokenize words and flatten into sequence
        if tokenizer_type == "bpe":
            tok_ids = []
            for w in eval_words:
                tok_ids.extend(encode_bpe(tokenizer_obj, w))
        elif tokenizer_type == "rp":
            tok_ids = tokenizer_obj.encode(" ".join(eval_words))
        else:
            raise ValueError(f"Unknown tokenizer: {tokenizer_type}")

        # Split into windows of max_seq_len=512
        seq_len = 512
        chunks = [tok_ids[i:i+seq_len] for i in range(0, len(tok_ids), seq_len)]
        tensors = [torch.tensor([c], dtype=torch.long, device=device) for c in chunks if len(c) > 0]

        # Warmup
        with torch.no_grad():
            for _ in range(3):
                for t in tensors:
                    _ = model(t)

        # Timed runs
        timings = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            with torch.no_grad():
                for t in tensors:
                    _ = model(t)
            timings.append(time.perf_counter() - t0)

    elif model_type == "pooled":
        # Pooled model: windows of 128 words, shape [1, 128, 8]
        window_size = 128
        max_toks_per_word = 8
        eow_id = 1
        windows = [eval_words[i:i+window_size] for i in range(0, len(eval_words), window_size)]
        
        batches = []
        for win in windows:
            w_ids = torch.zeros((1, len(win), max_toks_per_word), dtype=torch.long, device=device)
            w_mask = torch.zeros((1, len(win), max_toks_per_word), dtype=torch.bool, device=device)
            for j, w in enumerate(win):
                if tokenizer_type == "bpe":
                    tids = encode_bpe(tokenizer_obj, w)[:max_toks_per_word - 1]
                elif tokenizer_type == "rp":
                    tids = tokenizer_obj.encode(w)[:max_toks_per_word - 1]
                else:
                    raise ValueError(f"Unknown: {tokenizer_type}")
                seq = tids + [eow_id]
                w_ids[0, j, :len(seq)] = torch.tensor(seq, dtype=torch.long)
                w_mask[0, j, :len(seq)] = True
            batches.append((w_ids, w_mask))

        # Warmup
        with torch.no_grad():
            for _ in range(3):
                for w_ids, w_mask in batches:
                    _ = model(w_ids, w_mask)

        # Timed runs
        timings = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            with torch.no_grad():
                for w_ids, w_mask in batches:
                    _ = model(w_ids, w_mask)
            timings.append(time.perf_counter() - t0)

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    mean_sec = statistics.mean(timings)
    sd_sec = statistics.stdev(timings) if len(timings) > 1 else 0.0
    ms_per_1k_words = mean_sec * 1000.0
    words_per_sec = n_words / mean_sec if mean_sec > 0 else 0.0

    return {
        "n_words": n_words,
        "n_repeats": n_repeats,
        "mean_latency_ms": round(ms_per_1k_words, 2),
        "sd_latency_ms": round(sd_sec * 1000.0, 2),
        "throughput_words_per_sec": round(words_per_sec, 1),
    }


def benchmark_aragpt2_inference(
    words: List[str],
    device: torch.device,
    n_words: int = 1000,
    n_repeats: int = 5,
) -> Optional[Dict[str, Any]]:
    """Benchmark AraGPT2 inference latency on CPU for reference."""
    try:
        tok = AutoTokenizer.from_pretrained("aubmindlab/aragpt2-base")
        model = AutoModelForCausalLM.from_pretrained("aubmindlab/aragpt2-base").to(device)
        model.eval()

        eval_words = words[:n_words]
        text = " ".join(eval_words)
        inputs = tok(text, return_tensors="pt", truncation=True, max_length=1024).to(device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(2):
                _ = model(**inputs)

        timings = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model(**inputs)
            timings.append(time.perf_counter() - t0)

        mean_sec = statistics.mean(timings)
        ms_per_1k = mean_sec * 1000.0
        words_per_sec = n_words / mean_sec

        del model
        gc.collect()

        return {
            "model": "AraGPT2-base (135M params)",
            "n_words": n_words,
            "mean_latency_ms": round(ms_per_1k, 2),
            "throughput_words_per_sec": round(words_per_sec, 1),
        }
    except Exception as e:
        logger.warning("Could not benchmark AraGPT2: %s", e)
        return None


def main():
    device = torch.device("cpu")
    logger.info("Running on device: %s", device)

    dev_wiki_path = PROJECT_DIR / "data" / "splits" / "dev_wiki.txt"
    dev_tash_path = PROJECT_DIR / "data" / "splits" / "dev_tashkeela.txt"
    tok_dir = PROJECT_DIR / "data" / "tokenizers"
    a5_dir = PROJECT_DIR / "results" / "checkpoints" / "a5"
    out_json = PROJECT_DIR / "results" / "b1_cost_metrics.json"

    # Step 1: Load Dev Words (50,000 words each)
    logger.info("Loading 50,000 words from dev_wiki...")
    wiki_words, wiki_chars = load_dev_words(dev_wiki_path, max_words=50000)
    logger.info("Loaded %d wiki words (%d chars)", len(wiki_words), wiki_chars)

    logger.info("Loading 50,000 words from dev_tashkeela...")
    tash_words, tash_chars = load_dev_words(dev_tash_path, max_words=50000)
    logger.info("Loaded %d tashkeela words (%d chars)", len(tash_words), tash_chars)

    # Step 2: Initialize Tokenizers
    logger.info("Loading tokenizers...")
    tokenizers: Dict[str, Dict[str, Any]] = {}

    # Plain BPE (8k, 16k, 32k)
    for vs in [8000, 16000, 32000]:
        p = tok_dir / f"bpe_{vs}.json"
        tok = load_bpe(p)
        tokenizers[f"Plain BPE {vs//1000}k"] = {
            "vocab": tok.get_vocab_size(),
            "encode": lambda w, t=tok: encode_bpe(t, w),
            "obj": tok,
            "type": "bpe",
        }

    # MorphBPE (8k, 16k, 32k)
    for vs in [8000, 16000, 32000]:
        p = tok_dir / f"morphbpe_{vs}.json"
        mtok = MorphBPETokenizer.from_file(p)
        tokenizers[f"MorphBPE {vs//1000}k"] = {
            "vocab": mtok.tokenizer.get_vocab_size(),
            "encode": mtok.encode,
            "obj": mtok,
            "type": "morphbpe",
        }

    # RP v2
    rp_dir = tok_dir / "rp_tokenizer"
    rptok = RootPatternTokenizer.load(rp_dir)
    tokenizers["RP v2"] = {
        "vocab": len(rptok.token_to_id),
        "encode": rptok.encode,
        "obj": rptok,
        "type": "rp",
    }

    # Pretrained references
    arabert_tok = AutoTokenizer.from_pretrained("aubmindlab/bert-base-arabertv02")
    tokenizers["AraBERT v02 (ref)"] = {
        "vocab": len(arabert_tok),
        "encode": lambda w, t=arabert_tok: t.encode(w, add_special_tokens=False),
        "obj": arabert_tok,
        "type": "hf",
    }

    aragpt2_tok = AutoTokenizer.from_pretrained("aubmindlab/aragpt2-base")
    tokenizers["AraGPT2 (ref)"] = {
        "vocab": len(aragpt2_tok),
        "encode": lambda w, t=aragpt2_tok: t.encode(w, add_special_tokens=False),
        "obj": aragpt2_tok,
        "type": "hf",
    }

    gpt2_tok = AutoTokenizer.from_pretrained("gpt2")
    tokenizers["GPT-2 vanilla (ref)"] = {
        "vocab": len(gpt2_tok),
        "encode": lambda w, t=gpt2_tok: t.encode(w, add_special_tokens=False),
        "obj": gpt2_tok,
        "type": "hf",
    }

    # Step 3: Evaluate Tokenizer Efficiency
    logger.info("=== Evaluating Tokenizers on dev_wiki ===")
    wiki_results = []
    for name, tinfo in tokenizers.items():
        res = evaluate_tokenizer_efficiency(name, tinfo["vocab"], tinfo["encode"], wiki_words, wiki_chars)
        wiki_results.append(res)
        logger.info(
            "dev_wiki | %s (vocab=%d): %.3f tokens/word, %.2f tokens/1k chars, %.3f chars/token",
            name, res["vocab_size"], res["mean_tokens_per_word"], res["tokens_per_1k_chars"], res["chars_per_token"],
        )

    logger.info("=== Evaluating Tokenizers on dev_tashkeela ===")
    tash_results = []
    for name, tinfo in tokenizers.items():
        res = evaluate_tokenizer_efficiency(name, tinfo["vocab"], tinfo["encode"], tash_words, tash_chars)
        tash_results.append(res)
        logger.info(
            "dev_tashkeela | %s (vocab=%d): %.3f tokens/word, %.2f tokens/1k chars, %.3f chars/token",
            name, res["vocab_size"], res["mean_tokens_per_word"], res["tokens_per_1k_chars"], res["chars_per_token"],
        )

    # Step 4: Model Parameters, File Sizes, and Training Throughput
    logger.info("=== Gathering A5 Model Architecture Specs and Training Throughput ===")
    arms = ["bpe8k_flat", "rp_flat", "bpe8k_pooled", "rp_pooled"]
    seeds = [101, 102, 103]
    model_specs: Dict[str, Any] = {}

    for arm in arms:
        throughputs = []
        wall_times = []
        peak_rams = []
        total_p = None
        non_emb_p = None
        file_size_bytes = 0

        for seed in seeds:
            s_file = a5_dir / f"{arm}_s{seed}" / "summary.json"
            if s_file.exists():
                with open(s_file, "r", encoding="utf-8") as f:
                    sdata = json.load(f)
                throughputs.append(sdata.get("words_per_sec", 0.0))
                wall_times.append(sdata.get("wall_time_sec", 0.0))
                peak_rams.append(sdata.get("peak_ram_mb", 0.0))
                if total_p is None:
                    total_p = sdata.get("total_params")
                    non_emb_p = sdata.get("non_embedding_params")

            ckpt_f = a5_dir / f"{arm}_s{seed}" / "checkpoint_latest.pt"
            if ckpt_f.exists() and file_size_bytes == 0:
                file_size_bytes = os.path.getsize(ckpt_f)

        emb_p = (total_p - non_emb_p) if (total_p and non_emb_p) else None
        mean_tp = statistics.mean(throughputs) if throughputs else 0.0
        sd_tp = statistics.stdev(throughputs) if len(throughputs) > 1 else 0.0
        mean_wall = statistics.mean(wall_times) if wall_times else 0.0
        mean_ram = statistics.mean(peak_rams) if peak_rams else 0.0

        model_specs[arm] = {
            "arm": arm,
            "total_params": total_p,
            "non_embedding_params": non_emb_p,
            "embedding_params": emb_p,
            "checkpoint_size_mb": round(file_size_bytes / (1024 * 1024), 2),
            "training_words_per_sec_mean": round(mean_tp, 1),
            "training_words_per_sec_sd": round(sd_tp, 1),
            "training_wall_time_hours": round(mean_wall / 3600.0, 2),
            "peak_ram_mb": round(mean_ram, 1),
        }
        logger.info(
            "Model %s: %s params (%s emb), ckpt=%.1f MB, train=%.1f w/s (%.2f h)",
            arm, f"{total_p:,}", f"{emb_p:,}", model_specs[arm]["checkpoint_size_mb"], mean_tp, mean_wall / 3600.0,
        )

    # Step 5: Benchmark CPU Inference Latency
    logger.info("=== Benchmarking CPU Inference Latency per 1,000 words ===")
    inference_results: Dict[str, Any] = {}

    for arm in arms:
        ckpt_path = a5_dir / f"{arm}_s101" / "checkpoint_latest.pt"
        if not ckpt_path.exists():
            logger.warning("Checkpoint %s not found, skipping inference bench", ckpt_path)
            continue

        model_type = "pooled" if "pooled" in arm else "flat"
        tok_type = "rp" if "rp" in arm else "bpe"
        tok_obj = rptok if tok_type == "rp" else tokenizers["Plain BPE 8k"]["obj"]

        logger.info("Loading %s for inference benchmark...", arm)
        m = load_a5_model(arm, ckpt_path, device)
        inf_res = benchmark_cpu_inference(
            model=m,
            model_type=model_type,
            words=wiki_words,
            tokenizer_type=tok_type,
            tokenizer_obj=tok_obj,
            device=device,
            n_words=1000,
            n_repeats=10,
        )
        inference_results[arm] = inf_res
        logger.info(
            "%s inference: %.2f ms / 1,000 words (throughput: %.1f words/sec)",
            arm, inf_res["mean_latency_ms"], inf_res["throughput_words_per_sec"],
        )
        del m
        gc.collect()

    # Benchmark reference AraGPT2 on CPU
    logger.info("Benchmarking AraGPT2 reference inference on CPU...")
    aragpt2_inf = benchmark_aragpt2_inference(wiki_words, device=device, n_words=1000, n_repeats=5)
    if aragpt2_inf:
        inference_results["aragpt2_base"] = aragpt2_inf
        logger.info(
            "AraGPT2 reference inference: %.2f ms / 1,000 words (throughput: %.1f words/sec)",
            aragpt2_inf["mean_latency_ms"], aragpt2_inf["throughput_words_per_sec"],
        )

    # Step 6: Save Results
    final_output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform": "EZMO HP EliteBook 820 CPU (Ubuntu 24.04 LTS)",
        "dev_wiki_tokenizers": wiki_results,
        "dev_tashkeela_tokenizers": tash_results,
        "model_architecture_and_training": model_specs,
        "cpu_inference_benchmarks": inference_results,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2, ensure_ascii=False)
    logger.info("Saved cost metrics to %s", out_json)


if __name__ == "__main__":
    main()

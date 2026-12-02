"""Language Model Training Script for Arabic LM (Flat and Word-Pooled Arms).

Tasks 03 - T4 and T5:
- Supports 5 arms: bpe8k_flat, morphbpe8k_flat, rp_flat, rp_pooled, bpe8k_pooled.
- Config: d_model 128, 4 layers, 4 heads, AdamW, lr 1e-3 with cosine decay and 200 warmup steps.
- Train words: first 2M words of train_wiki, batch 16 windows of 128 words.
- Eval on first 200k words of dev_wiki every 200 steps and at end.
- Per-arm timeout: max 40 minutes.
- Checkpointing: saves every N minutes and resumes from checkpoint (--resume).
- Supports --device cuda (T5 requirement).
- Logs step, train loss, dev bits/char, unseen words BPW, words/sec to results/smoke/<arm>.jsonl.
"""

import argparse
import json
import logging
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.data import (
    FlatLMDataset,
    PooledLMDataset,
    build_sentence_aware_windows,
    create_128_word_windows,
    flat_collate_fn,
    load_corpus_words,
    load_sentence_aware_windows,
    pooled_collate_fn,
)
from lm.eval_lm import evaluate_bpc_flat, evaluate_bpc_pooled, evaluate_unseen_words_bpw
from lm.model import GPTDecoder, LMConfig
from lm.run_config import resolve_seed, seed_everything
from lm.unseen_scoring import load_unseen_set, score_unseen_in_context, summarize_occurrences
from lm.pooled import PooledLMConfig, WordPooledLM
from tok_bpe import load_bpe
from tok_morphbpe import MorphBPETokenizer
from tok_rp import RootPatternTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def get_peak_ram_mb() -> float:
    """Return max RSS in MB."""
    # On Linux ru_maxrss is in kilobytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def build_lr_scheduler(
    optimizer: optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    base_lr: float,
    min_lr: float = 1e-5,
):
    """Cosine learning rate scheduler with linear warmup."""
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr / base_lr + (1.0 - min_lr / base_lr) * cosine

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def load_tokenizer_and_encode_fn(
    tokenizer_type: str,
    tokenizer_path: Path,
) -> Tuple[Any, Any, int]:
    """Load tokenizer and return (tokenizer_obj, encode_fn, vocab_size)."""
    if tokenizer_type == "bpe":
        tok = load_bpe(tokenizer_path)
        encode_fn = lambda t: tok.encode(t).ids
        vocab_size = tok.get_vocab_size()
    elif tokenizer_type == "morphbpe":
        tok = MorphBPETokenizer.from_file(tokenizer_path)
        encode_fn = lambda t: tok.encode(t)
        vocab_size = tok.tokenizer.get_vocab_size()
    elif tokenizer_type == "rp":
        tok = RootPatternTokenizer.load(tokenizer_path)
        encode_fn = lambda t: tok.encode(t)
        vocab_size = len(tok.token_to_id)
    else:
        raise ValueError(f"Unknown tokenizer_type: {tokenizer_type}")

    return tok, encode_fn, vocab_size


def build_model(
    model_type: str,
    cfg_dict: Dict[str, Any],
    vocab_size: int,
    device: torch.device,
) -> nn.Module:
    """Instantiate Flat or WordPooled language model."""
    if model_type == "flat":
        lm_cfg = LMConfig(
            d_model=cfg_dict.get("d_model", 128),
            n_layers=cfg_dict.get("n_layers", 4),
            n_heads=cfg_dict.get("n_heads", 4),
            vocab_size=vocab_size,
            max_seq_len=cfg_dict.get("max_seq_len", 512),
            dropout=cfg_dict.get("dropout", 0.0),
            use_state=cfg_dict.get("use_state", False),
            use_aux=cfg_dict.get("use_aux", False),
            aux_loss_weight=cfg_dict.get("aux_loss_weight", 0.2),
        )
        return GPTDecoder(lm_cfg).to(device)
    elif model_type == "pooled":
        p_cfg = PooledLMConfig(
            d_model=cfg_dict.get("d_model", 128),
            n_layers=cfg_dict.get("n_layers", 4),
            n_heads=cfg_dict.get("n_heads", 4),
            vocab_size=vocab_size,
            max_tokens_per_word=cfg_dict.get("max_tokens_per_word", 8),
            n_local_layers=cfg_dict.get("n_local_layers", 1),
            dropout=cfg_dict.get("dropout", 0.0),
            pattern_mode=cfg_dict.get("pattern_mode", "free"),
            pattern_features_path=cfg_dict.get("pattern_features_path", "projects/arabic-lm/data/pattern_features.json"),
            operator_rank=cfg_dict.get("operator_rank", 8),
            residual_scale=cfg_dict.get("residual_scale", 0.1),
            root_mode=cfg_dict.get("root_mode", "free"),
            root_features_path=cfg_dict.get("root_features_path", "projects/arabic-lm/data/meaning/root_char_features.json"),
            root_residual_scale=cfg_dict.get("root_residual_scale", 0.1),
        )
        return WordPooledLM(p_cfg).to(device)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def train_step(
    model: nn.Module,
    batch: Dict[str, Any],
    model_type: str,
    optimizer: optim.Optimizer,
    scheduler: Any,
    device: torch.device,
    grad_accum_steps: int = 1,
    should_step: bool = True,
) -> float:
    """Execute forward, backward (scaled by grad_accum_steps), and optionally clip & step."""
    if model_type == "flat":
        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        state_ids = batch["state_ids"].to(device) if "state_ids" in batch else None
        tool_ids = batch["tool_ids"].to(device) if "tool_ids" in batch else None
        aux_targets = {k: v.to(device) for k, v in batch["aux_targets"].items()} if "aux_targets" in batch else None
        _, loss = model(input_ids, targets=targets, state_ids=state_ids, tool_ids=tool_ids, aux_targets=aux_targets)
    elif model_type == "pooled":
        word_tok_ids = batch["word_token_ids"].to(device)
        word_mask = batch["word_mask"].to(device)
        targets = batch["targets"].to(device)
        target_mask = batch["target_mask"].to(device)
        _, loss = model(word_tok_ids, word_mask, targets=targets, target_mask=target_mask)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    scaled_loss = loss / grad_accum_steps
    scaled_loss.backward()

    if should_step:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        optimizer.zero_grad()

    return loss.item()


def save_checkpoint(
    path: Path,
    step: int,
    words_seen: int,
    loss: float,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: Any,
    seed: int,
):
    """Save model, optimizer, scheduler, seed and RNG state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "words_seen": words_seen,
            "loss": loss,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "seed": seed,
            "rng_state": torch.get_rng_state(),
        },
        path,
    )


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Load model, optimizer, scheduler and restore RNG state."""
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt and ckpt["scheduler"] is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if "rng_state" in ckpt and ckpt["rng_state"] is not None:
        torch.set_rng_state(ckpt["rng_state"])
    return ckpt


def train(args):
    stop_file = Path("/home/smello/ezmo/STOP_B2")
    if stop_file.exists():
        logging.warning("STOP_B2 flag detected! Halting new train runs immediately as requested by planner.")
        sys.exit(0)

    device = torch.device(args.device)
    logging.info("Using device: %s", device)

    # Load configuration
    with open(args.config, "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)

    if args.arm:
        cfg_dict["arm"] = args.arm

    # Set seed (audit fix): the config's "seed" field used to be ignored, so every
    # run without an explicit --seed used 13. resolve_seed() refuses conflicts.
    seed = resolve_seed(args.seed, cfg_dict)
    seed_everything(seed)
    logging.info("Effective seed: %d", seed)

    arm_name = cfg_dict.get("arm", Path(args.config).stem)
    model_type = cfg_dict.get("model_type", "flat")
    tokenizer_type = cfg_dict.get("tokenizer_type", "bpe")
    tokenizer_path = Path(cfg_dict.get("tokenizer_path"))

    logging.info("Arm: %s | Model: %s | Tokenizer: %s", arm_name, model_type, tokenizer_type)

    # Tokenizer
    tok_obj, encode_fn, vocab_size = load_tokenizer_and_encode_fn(tokenizer_type, tokenizer_path)
    logging.info("Tokenizer loaded from %s. Nominal vocab: %d", tokenizer_path, vocab_size)

    # Load text splits
    train_corpus = Path("projects/arabic-lm/data/splits/train_wiki.txt")
    dev_corpus = Path("projects/arabic-lm/data/splits/dev_wiki.txt")
    unseen_dev_path = Path("projects/arabic-lm/results/unseen_words_dev.json")

    is_v2 = (
        "v2" in arm_name
        or "state" in arm_name
        or "aux" in arm_name
        or getattr(args, "sentence_windows", False)
        or cfg_dict.get("sentence_windows", False)
    )
    if is_v2:
        logging.info("Loading training sentence-aware windows from %s (limit=%d words)...", train_corpus, args.train_words)
        train_windows, train_words_count = build_sentence_aware_windows(str(train_corpus), max_words=args.train_words, window_size=128)
        logging.info("Loaded %d train windows (exact words: %d)", len(train_windows), train_words_count)

        logging.info("Loading dev sentence-aware windows from %s (limit=%d words)...", dev_corpus, args.eval_words)
        dev_windows, dev_words_count = build_sentence_aware_windows(str(dev_corpus), max_words=args.eval_words, window_size=128)
        logging.info("Loaded %d dev windows (exact words: %d)", len(dev_windows), dev_words_count)
        unseen_dev_path = Path("projects/arabic-lm/results/unseen_morph_dev_v2.json")
    else:
        logging.info("Loading training words from %s (limit=%d)...", train_corpus, args.train_words)
        train_words = load_corpus_words(str(train_corpus), max_words=args.train_words)
        train_windows = create_128_word_windows(train_words, window_size=128)
        logging.info("Loaded %d train words -> %d windows of 128 words", len(train_words), len(train_windows))

        logging.info("Loading dev words from %s (limit=%d)...", dev_corpus, args.eval_words)
        dev_words = load_corpus_words(str(dev_corpus), max_words=args.eval_words)
        dev_windows = create_128_word_windows(dev_words, window_size=128)
        logging.info("Loaded %d dev words -> %d windows of 128 words", len(dev_words), len(dev_windows))

    # Datasets and Loaders
    grad_accum = args.grad_accum_steps if args.grad_accum_steps is not None else cfg_dict.get("grad_accum_steps", 1)
    grad_accum = max(1, int(grad_accum))

    if args.batch_size is not None:
        effective_batch_size = args.batch_size
        micro_batch_size = max(1, effective_batch_size // grad_accum)
    elif "micro_batch_size" in cfg_dict:
        micro_batch_size = int(cfg_dict["micro_batch_size"])
        effective_batch_size = micro_batch_size * grad_accum
    elif "batch_size" in cfg_dict:
        base_bs = int(cfg_dict["batch_size"])
        if base_bs <= 8 and grad_accum > 1:
            micro_batch_size = base_bs
            effective_batch_size = micro_batch_size * grad_accum
        else:
            effective_batch_size = base_bs
            micro_batch_size = max(1, effective_batch_size // grad_accum)
    else:
        effective_batch_size = 16
        micro_batch_size = max(1, 16 // grad_accum)

    eval_batch_size = min(micro_batch_size, 8)
    logging.info(
        "Batch configuration: effective_batch_size=%d, grad_accum_steps=%d, micro_batch_size=%d, eval_batch_size=%d",
        effective_batch_size, grad_accum, micro_batch_size, eval_batch_size,
    )

    if model_type == "flat":
        use_state = cfg_dict.get("use_state", False)
        use_aux = cfg_dict.get("use_aux", False)
        train_ds = FlatLMDataset(
            train_windows,
            encode_fn=encode_fn,
            max_seq_len=cfg_dict.get("max_seq_len", 512),
            use_state=use_state,
            use_aux=use_aux,
            tokenizer_obj=tok_obj,
        )
        train_loader = DataLoader(
            train_ds, batch_size=micro_batch_size, shuffle=True, collate_fn=flat_collate_fn,
            generator=torch.Generator().manual_seed(seed),  # same order on --resume
        )

        dev_ds = FlatLMDataset(
            dev_windows,
            encode_fn=encode_fn,
            max_seq_len=cfg_dict.get("max_seq_len", 512),
            use_state=use_state,
            use_aux=False,
            tokenizer_obj=tok_obj,
        )
        dev_loader = DataLoader(dev_ds, batch_size=eval_batch_size, shuffle=False, collate_fn=flat_collate_fn)

    elif model_type == "pooled":
        eow_id = vocab_size
        train_ds = PooledLMDataset(
            train_windows,
            encode_word_fn=encode_fn,
            eow_token_id=eow_id,
            max_tokens_per_word=cfg_dict.get("max_tokens_per_word", 8),
            num_words=128,
        )
        train_loader = DataLoader(
            train_ds, batch_size=micro_batch_size, shuffle=True, collate_fn=pooled_collate_fn,
            generator=torch.Generator().manual_seed(seed),  # same order on --resume
        )

        dev_ds = PooledLMDataset(
            dev_windows,
            encode_word_fn=encode_fn,
            eow_token_id=eow_id,
            max_tokens_per_word=cfg_dict.get("max_tokens_per_word", 8),
            num_words=128,
        )
        dev_loader = DataLoader(dev_ds, batch_size=eval_batch_size, shuffle=False, collate_fn=pooled_collate_fn)

    model = build_model(model_type, cfg_dict, vocab_size, device)

    total_params, non_emb_params = model.count_params()
    logging.info("Model: total params = %d, non-embedding params = %d", total_params, non_emb_params)

    # Optimizer & Scheduler
    lr = cfg_dict.get("learning_rate", 1e-3)
    warmup_steps = cfg_dict.get("warmup_steps", 200)
    total_steps = len(train_loader) // grad_accum  # total optimizer steps
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = build_lr_scheduler(optimizer, warmup_steps=warmup_steps, total_steps=total_steps, base_lr=lr)

    # Checkpoint setup
    ckpt_dir = Path(args.checkpoint_dir) / arm_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt_file = ckpt_dir / "checkpoint_latest.pt"

    start_step = 0
    words_seen = 0
    if args.resume and latest_ckpt_file.exists():
        logging.info("Resuming from checkpoint %s...", latest_ckpt_file)
        ckpt = load_checkpoint(latest_ckpt_file, model, optimizer, scheduler, device)
        start_step = ckpt["step"]
        words_seen = ckpt.get("words_seen", start_step * effective_batch_size * 128)
        logging.info("Resumed at step %d (%d words seen). Loss was %.4f", start_step, words_seen, ckpt.get("loss", 0.0))

    # Log setup
    out_log_path = Path(args.out_log) if args.out_log else Path(f"projects/arabic-lm/results/smoke/{arm_name}.jsonl")
    out_log_path.parent.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    last_ckpt_time = time.time()
    total_words_processed_session = 0

    logging.info("Starting training loop: %d total optimizer steps (micro_batches=%d, accum=%d)...", total_steps, len(train_loader), grad_accum)

    step = start_step
    initial_dev_bpc = None
    final_dev_bpc = None
    final_unseen_bpw = None
    final_unseen_occ = None
    unseen_set = load_unseen_set(unseen_dev_path)

    accum_loss = 0.0
    accum_count = 0
    optimizer.zero_grad()
    loss_val = 0.0

    model.train()
    for mb_idx, batch in enumerate(train_loader):
        if mb_idx < start_step * grad_accum:
            continue

        is_step = ((mb_idx + 1) % grad_accum == 0) or ((mb_idx + 1) == len(train_loader))

        mb_loss = train_step(
            model=model,
            batch=batch,
            model_type=model_type,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            grad_accum_steps=grad_accum,
            should_step=is_step,
        )
        accum_loss += mb_loss
        accum_count += 1

        if "num_words" in batch:
            batch_words = batch["num_words"]
        else:
            mb_seq_len = len(batch["input_ids"]) if model_type == "flat" else len(batch["word_token_ids"])
            batch_words = mb_seq_len * 128
        words_seen += batch_words
        total_words_processed_session += batch_words

        if is_step:
            step += 1
            loss_val = accum_loss / max(1, accum_count)
            accum_loss = 0.0
            accum_count = 0

            max_steps = getattr(args, "max_steps", None)
            if max_steps is not None and step >= max_steps:
                logging.info("Reached max_steps=%d. Stopping training.", max_steps)
                break

            # Evaluation interval
            if step % args.eval_interval == 0 or step == 1 or step == total_steps:
                model.eval()
                if model_type == "flat":
                    eval_res = evaluate_bpc_flat(model, dev_loader, device=device)
                else:
                    eval_res = evaluate_bpc_pooled(model, dev_loader, device=device)

                dev_bpc = eval_res["bpc"]
                if initial_dev_bpc is None:
                    initial_dev_bpc = dev_bpc
                final_dev_bpc = dev_bpc

                # Unseen words BPW (audit fix): scored IN CONTEXT, with the same
                # tokenization the model was trained on. The old isolated score is
                # kept only as "unseen_bpw_isolated_legacy" so old runs can be compared.
                unseen_occ = score_unseen_in_context(
                    model=model,
                    model_type=model_type,
                    encode_fn=encode_fn,
                    windows=dev_windows,
                    unseen_set=unseen_set,
                    device=device,
                    eow_token_id=vocab_size if model_type == "pooled" else None,
                    max_seq_len=cfg_dict.get("max_seq_len", 512),
                    max_tokens_per_word=cfg_dict.get("max_tokens_per_word", 8),
                    use_state=use_state,
                    tokenizer_obj=tok_obj,
                )
                unseen_res = summarize_occurrences(unseen_occ["bits"])
                legacy_res = evaluate_unseen_words_bpw(
                    model=model,
                    windows=dev_windows,
                    encode_fn=encode_fn,
                    unseen_words_path=unseen_dev_path,
                    device=device,
                    is_pooled=(model_type == "pooled"),
                    eow_token_id=vocab_size if model_type == "pooled" else None,
                )
                unseen_res["unseen_bpw_isolated_legacy"] = legacy_res["unseen_bpw"]
                unseen_res["unseen_skipped"] = unseen_occ["skipped"]
                final_unseen_bpw = unseen_res["unseen_bpw"]
                final_unseen_occ = unseen_occ

                elapsed = time.time() - start_time
                wps = total_words_processed_session / elapsed if elapsed > 0 else 0.0

                log_entry = {
                    "step": step,
                    "words_seen": words_seen,
                    "train_loss": round(loss_val, 4),
                    "dev_bpc": dev_bpc,
                    "unseen_bpw": unseen_res["unseen_bpw"],
                    "unseen_count": unseen_res["unseen_count"],
                    "unseen_bpw_isolated_legacy": unseen_res["unseen_bpw_isolated_legacy"],
                    "unseen_skipped": unseen_res["unseen_skipped"],
                    "seed": seed,
                    "words_per_sec": round(wps, 1),
                    "peak_ram_mb": round(get_peak_ram_mb(), 1),
                    "elapsed_sec": round(elapsed, 1),
                }
                with open(out_log_path, "a", encoding="utf-8") as f_log:
                    f_log.write(json.dumps(log_entry) + "\n")

                logging.info(
                    "Step %d/%d (%d words) | Loss: %.4f | Dev BPC: %.4f | Unseen BPW: %.4f | %.1f w/s",
                    step,
                    total_steps,
                    words_seen,
                    loss_val,
                    dev_bpc,
                    unseen_res["unseen_bpw"],
                    wps,
                )
                model.train()

            # Checkpointing
            checkpoint_interval_mins = getattr(args, "checkpoint_interval_mins", 10.0)
            if time.time() - last_ckpt_time >= checkpoint_interval_mins * 60:
                save_checkpoint(latest_ckpt_file, step, words_seen, loss_val, model, optimizer, scheduler, seed)
                logging.info("Saved periodic checkpoint to %s at step %d", latest_ckpt_file, step)
                last_ckpt_time = time.time()

            # Timeout check
            max_minutes = getattr(args, "max_minutes", 40.0)
            if time.time() - start_time >= max_minutes * 60:
                logging.warning("Reached wall-clock timeout of %d minutes. Stopping arm.", max_minutes)
                save_checkpoint(latest_ckpt_file, step, words_seen, loss_val, model, optimizer, scheduler, seed)
                break

    # Save final checkpoint
    save_checkpoint(
        latest_ckpt_file,
        step,
        words_seen,
        loss_val if "loss_val" in locals() else 0.0,
        model,
        optimizer,
        scheduler,
        seed,
    )
    logging.info("Saved final checkpoint to %s", latest_ckpt_file)

    total_wall_time = time.time() - start_time
    wps_final = total_words_processed_session / total_wall_time if total_wall_time > 0 else 0.0
    bpc_improved = "YES" if (initial_dev_bpc and final_dev_bpc and final_dev_bpc < initial_dev_bpc) else "NO"

    summary = {
        "arm": arm_name,
        "total_params": total_params,
        "non_embedding_params": non_emb_params,
        "words_seen": words_seen,
        "wall_time_sec": round(total_wall_time, 2),
        "peak_ram_mb": round(get_peak_ram_mb(), 1),
        "words_per_sec": round(wps_final, 1),
        "initial_dev_bpc": initial_dev_bpc,
        "final_dev_bpc": final_dev_bpc,
        "bpc_decreased": bpc_improved,
        "unseen_bpw_monitor": final_unseen_bpw,
        "seed": seed,
    }

    # Task 11 R3: unseen_occurrences.json is written exclusively by eval_b2_suite.py
    # over the whole dev split Group (i) set (2,684 occurrences).

    summary_file = ckpt_dir / "summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logging.info("Arm %s finished: %s", arm_name, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train Arabic Language Model.")
    parser.add_argument("--config", type=Path, required=True, help="Path to arm config JSON")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    parser.add_argument("--train-words", type=int, default=2000000, help="Train words limit (default: 2M)")
    parser.add_argument("--eval-words", type=int, default=200000, help="Dev words limit (default: 200k)")
    parser.add_argument("--eval-interval", type=int, default=200, help="Eval every N steps")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("projects/arabic-lm/results/checkpoints"))
    parser.add_argument("--checkpoint-interval-mins", type=float, default=10.0)
    parser.add_argument("--max-minutes", type=float, default=40.0)
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    parser.add_argument("--out-log", type=Path, default=None)
    parser.add_argument("--arm", type=str, default=None, help="Arm name override")
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Seed. If omitted, the config's \"seed\" is used (else 13). Conflicts raise an error.",
    )
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Micro-batches to accumulate before stepping")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size override (effective batch size)")
    parser.add_argument("--max-steps", type=int, default=None, help="Stop after N optimizer steps")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()

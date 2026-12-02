"""
Training Script for Character-Level Arabic Diacritizer (Task 17 Step D1).

Executes:
  - Dataset caching & DataLoader preparation.
  - Bidirectional LSTM character model training.
  - Graceful slicing with --max-hours (< 3h) and --resume.
  - Validation loss monitoring and checkpointing (latest and best).
  - Full evaluation on Fadel val.txt using standard Tashkeela metrics.
  - Saves training_curve.json, summary.json, and eval_val.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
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
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Import Fadel helpers
FADEL_DIR = PROJECT_DIR / "data" / "external" / "fadel"
HELPERS_DIR = FADEL_DIR / "helpers"
if str(HELPERS_DIR) not in sys.path:
    sys.path.insert(0, str(HELPERS_DIR))

from diacritize.char_model import CharDiacritizer, CharVocab, DiacriticVocab, load_canonical_vocabs
from diacritize.data import get_cached_dataset, pad_chunk_collate
from diacritization_stat import clear_line, get_diacritics_classes
from generate.eval_full_diacritizer import compute_standard_fadel_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_char_diacritizer")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_val_loss(
    model: CharDiacritizer,
    val_loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    max_batches: int = 100,
) -> float:
    """Computes cross-entropy validation loss on val chunks."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for i, (x, y, lengths) in enumerate(val_loader):
            if i >= max_batches:
                break
            x = x.to(device)
            y = y.to(device)
            lengths = lengths.to(device)

            logits = model(x, lengths=lengths)
            loss = loss_fn(logits.view(-1, model.num_classes), y.view(-1))
            mask = (y != -100)
            n_tokens = mask.sum().item()
            if n_tokens > 0:
                total_loss += loss.item() * n_tokens
                total_tokens += n_tokens

    model.train()
    return total_loss / max(1, total_tokens)


def run_full_val_benchmark(
    model: CharDiacritizer,
    val_txt_path: Path,
    char_vocab: CharVocab,
    diac_vocab: DiacriticVocab,
    device: torch.device,
    max_sentences: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Evaluates model predictions across Fadel val.txt using compute_standard_fadel_metrics.
    Returns standard DER and WER metrics.
    """
    model.eval()
    logger.info(f"Running full validation benchmark on {val_txt_path}...")

    with open(val_txt_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    if max_sentences is not None:
        lines = lines[:max_sentences]

    arabic_letters = char_vocab.arabic_letters
    diac_classes = diac_vocab.classes

    gold_cleaned: List[str] = []
    preds: List[str] = []

    t0 = time.time()
    for l_idx, line in enumerate(lines):
        cl = clear_line(line, arabic_letters, diac_classes)
        if not cl.split():
            continue

        gold_cleaned.append(cl)
        # Undiacritized raw line
        raw = "".join([c for c in cl if c in arabic_letters or c == " "])
        pred_line = model.predict_line(raw, char_vocab, diac_vocab, device=device)
        preds.append(pred_line)

        if (l_idx + 1) % 500 == 0 or (l_idx + 1) == len(lines):
            logger.info(f"Evaluated {l_idx + 1} / {len(lines)} sentences...")

    eval_time = time.time() - t0
    logger.info(f"Inference completed in {eval_time:.2f}s. Computing Tashkeela metrics...")
    metrics = compute_standard_fadel_metrics(gold_cleaned, preds, arabic_letters, diac_classes)
    metrics["eval_seconds"] = round(eval_time, 2)
    return metrics


def train_diacritizer(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device)
    logger.info(f"Using device: {device}, seed: {args.seed}")

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt_path = ckpt_dir / "checkpoint_latest.pt"
    best_ckpt_path = ckpt_dir / "checkpoint_best.pt"
    curve_json_path = ckpt_dir / "training_curve.json"
    summary_json_path = ckpt_dir / "summary.json"
    eval_json_path = ckpt_dir / "eval_val.json"

    # 1. Load Vocabularies
    char_vocab, diac_vocab = load_canonical_vocabs(args.constants_dir)
    logger.info(f"Loaded char_vocab ({len(char_vocab)} tokens), diac_vocab ({len(diac_vocab)} classes)")

    # 2. Datasets
    cache_train = PROJECT_DIR / "data" / "cache" / "fadel_train_chunks.pt"
    cache_val = PROJECT_DIR / "data" / "cache" / "fadel_val_chunks.pt"

    train_dataset = get_cached_dataset(
        Path(args.train_txt), cache_train, char_vocab, diac_vocab, max_chunk_len=args.max_chunk_len
    )
    val_dataset = get_cached_dataset(
        Path(args.val_txt), cache_val, char_vocab, diac_vocab, max_chunk_len=args.max_chunk_len
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: pad_chunk_collate(b, pad_idx=char_vocab.PAD_IDX),
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: pad_chunk_collate(b, pad_idx=char_vocab.PAD_IDX),
        num_workers=0,
    )

    logger.info(f"Train batches per epoch: {len(train_loader):,}, Val batches: {len(val_loader):,}")

    # 3. Model & Optimizer
    model = CharDiacritizer(
        vocab_size=len(char_vocab),
        num_classes=len(diac_vocab),
        embed_dim=args.embed_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        pad_idx=char_vocab.PAD_IDX,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {total_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1, min_lr=1e-5)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    start_epoch = 0
    start_batch_idx = 0
    global_step = 0
    cum_elapsed_sec = 0.0
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []

    # 4. Resume Checkpoint if available
    if args.resume and latest_ckpt_path.exists():
        logger.info(f"Resuming training from {latest_ckpt_path}...")
        ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        
        is_mid_epoch = ckpt.get("is_mid_epoch", False)
        if is_mid_epoch:
            start_epoch = ckpt.get("epoch", 0)
            start_batch_idx = ckpt.get("batch_idx", 0)
        else:
            start_epoch = ckpt.get("epoch", 0) + 1
            start_batch_idx = 0

        global_step = ckpt.get("global_step", 0)
        cum_elapsed_sec = ckpt.get("cum_elapsed_sec", 0.0)
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        history = ckpt.get("history", [])
        logger.info(f"Resumed at epoch {start_epoch + 1}, batch {start_batch_idx}, step {global_step}, elapsed {cum_elapsed_sec/3600.0:.2f}h")

    # 5. Training Loop
    slice_start_time = time.time()
    max_slice_sec = args.max_hours * 3600.0
    total_budget_sec = args.total_hours * 3600.0

    epoch = start_epoch
    early_exit_reason = ""

    while True:
        # Check cumulative and slice budgets
        if cum_elapsed_sec >= total_budget_sec:
            early_exit_reason = f"Reached total budget of {args.total_hours:.1f} hours"
            break

        slice_spent = time.time() - slice_start_time
        if slice_spent >= max_slice_sec:
            early_exit_reason = f"Reached slice time limit of {args.max_hours:.2f} hours (< 3h constraint)"
            break

        epoch_start = time.time()
        model.train()
        epoch_loss = 0.0
        epoch_tokens = 0

        logger.info(f"--- Epoch {epoch + 1} Starting (resuming at batch {start_batch_idx}) ---")
        epoch_interrupted = False

        for batch_idx, (x, y, lengths) in enumerate(train_loader):
            if epoch == start_epoch and batch_idx < start_batch_idx:
                continue

            step_start = time.time()
            x = x.to(device)
            y = y.to(device)
            lengths = lengths.to(device)

            optimizer.zero_grad()
            logits = model(x, lengths=lengths)
            loss = loss_fn(logits.view(-1, model.num_classes), y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            global_step += 1
            mask = (y != -100)
            n_tokens = mask.sum().item()
            if n_tokens > 0:
                epoch_loss += loss.item() * n_tokens
                epoch_tokens += n_tokens

            # Log periodic progress
            if (batch_idx + 1) % 200 == 0 or (batch_idx + 1) == len(train_loader):
                step_dur = time.time() - step_start
                avg_train_loss = epoch_loss / max(1, epoch_tokens)
                curr_slice_sec = cum_elapsed_sec + (time.time() - slice_start_time)
                logger.info(
                    f"Epoch {epoch + 1} [{batch_idx + 1}/{len(train_loader)}] | "
                    f"Loss: {avg_train_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e} | "
                    f"Elapsed: {curr_slice_sec/3600.0:.2f}h"
                )

            # Check intra-epoch slice budget every 10 batches
            if (batch_idx + 1) % 10 == 0:
                slice_spent = time.time() - slice_start_time
                if slice_spent >= max_slice_sec:
                    early_exit_reason = f"Reached slice time limit of {args.max_hours:.2f} hours (< 3h constraint)"
                    epoch_time = time.time() - epoch_start
                    cum_elapsed_sec += epoch_time
                    ckpt_payload = {
                        "epoch": epoch,
                        "batch_idx": batch_idx + 1,
                        "is_mid_epoch": True,
                        "global_step": global_step,
                        "cum_elapsed_sec": cum_elapsed_sec,
                        "best_val_loss": best_val_loss,
                        "history": history,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "config": vars(args),
                    }
                    torch.save(ckpt_payload, latest_ckpt_path)
                    logger.info(
                        f"Saved mid-epoch slice checkpoint at epoch {epoch + 1}, batch {batch_idx + 1}/{len(train_loader)} "
                        f"({cum_elapsed_sec/3600.0:.2f}h elapsed). Exiting slice."
                    )
                    epoch_interrupted = True
                    break

        if epoch_interrupted:
            break

        start_batch_idx = 0
        epoch_time = time.time() - epoch_start
        cum_elapsed_sec += epoch_time
        avg_train_loss = epoch_loss / max(1, epoch_tokens)

        # Validation Loss
        val_loss = evaluate_val_loss(model, val_loader, loss_fn, device, max_batches=150)
        scheduler.step(val_loss)

        logger.info(
            f"=== Epoch {epoch + 1} Finished in {epoch_time/60.0:.1f}m | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} ==="
        )

        record = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(val_loss, 4),
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_seconds": round(epoch_time, 2),
            "cum_elapsed_hours": round(cum_elapsed_sec / 3600.0, 3),
        }
        history.append(record)

        # Save latest checkpoint
        ckpt_payload = {
            "epoch": epoch,
            "batch_idx": 0,
            "is_mid_epoch": False,
            "global_step": global_step,
            "cum_elapsed_sec": cum_elapsed_sec,
            "best_val_loss": best_val_loss,
            "history": history,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": vars(args),
        }
        torch.save(ckpt_payload, latest_ckpt_path)

        # Save best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_payload["best_val_loss"] = best_val_loss
            torch.save(ckpt_payload, best_ckpt_path)
            logger.info(f"New best validation loss: {best_val_loss:.4f}! Saved {best_ckpt_path}")

        # Write training curve json
        with open(curve_json_path, "w", encoding="utf-8") as f:
            json.dump({"history": history, "best_val_loss": best_val_loss}, f, indent=2)

        epoch += 1

    logger.info(f"Training loop paused/completed: {early_exit_reason}")

    # 6. Check if full training completed to run evaluation
    is_fully_done = (cum_elapsed_sec >= total_budget_sec) or (epoch >= args.max_epochs)
    if is_fully_done or args.force_eval:
        logger.info("==================================================")
        logger.info("Training finished! Running full Fadel val benchmark...")
        logger.info("==================================================")
        if best_ckpt_path.exists():
            best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(best_ckpt["model_state_dict"])
            logger.info(f"Loaded best checkpoint from epoch {best_ckpt.get('epoch', 0) + 1}")

        val_metrics = run_full_val_benchmark(
            model=model,
            val_txt_path=Path(args.val_txt),
            char_vocab=char_vocab,
            diac_vocab=diac_vocab,
            device=device,
        )

        with open(eval_json_path, "w", encoding="utf-8") as f:
            json.dump(val_metrics, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved validation evaluation to {eval_json_path}")

    # Summary
    max_ram_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = {
        "step": "17-D1",
        "date": "2026-11-23",
        "seed": args.seed,
        "epochs_completed": epoch,
        "global_steps": global_step,
        "cum_elapsed_hours": round(cum_elapsed_sec / 3600.0, 3),
        "best_val_loss": round(best_val_loss, 4),
        "peak_ram_mb": round(max_ram_kb / 1024.0, 2),
        "early_exit_reason": early_exit_reason,
        "is_fully_done": is_fully_done,
    }
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved run summary to {summary_json_path}: Peak RAM {summary['peak_ram_mb']} MB")


def main():
    parser = argparse.ArgumentParser(description="Train Character-Level Arabic Diacritizer")
    parser.add_argument("--train-txt", default=str(FADEL_DIR / "dataset" / "train.txt"))
    parser.add_argument("--val-txt", default=str(FADEL_DIR / "dataset" / "val.txt"))
    parser.add_argument("--constants-dir", default=str(HELPERS_DIR / "constants"))
    parser.add_argument("--checkpoint-dir", default=str(PROJECT_DIR / "results" / "checkpoints" / "d1" / "char_diacritizer_s101"))
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-chunk-len", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--max-hours", type=float, default=2.6, help="Max hours for this slice (< 3h)")
    parser.add_argument("--total-hours", type=float, default=8.0, help="Cumulative target budget")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force-eval", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    train_diacritizer(args)


if __name__ == "__main__":
    main()

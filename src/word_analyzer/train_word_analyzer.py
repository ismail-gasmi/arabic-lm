"""
Task 22 Step A2: Training Script for Small Word Analyzer.
Character-level BiLSTM with multi-task heads for:
- Radicals r1, r2, r3 (Root)
- Stem Pattern Classification
- Clitic Sequence Tagging

Features:
- Sliced execution (< 3h pieces with --resume, max 6h total budget)
- Seed 101 support
- Peak RAM tracking
- Full metric logging (root accuracy, pattern accuracy, clitic accuracy)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = Path("/home/smello/ezmo")

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from word_analyzer.dataset import (
    WordAnalyzerDataset,
    build_vocabularies,
    collate_word_analyzer_batch,
)
from word_analyzer.model import SmallWordAnalyzer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_word_analyzer")

DEFAULT_DATA_DIR = PROJECT_DIR / "data" / "word_analyzer"
DEFAULT_CKPT_DIR = PROJECT_DIR / "results" / "checkpoints" / "word_analyzer" / "word_analyzer_s101"


def get_peak_ram_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Runs full evaluation on dev set and returns comprehensive metrics."""
    model.eval()
    total_samples = 0
    total_loss = 0.0
    total_loss_root = 0.0
    total_loss_pat = 0.0
    total_loss_bio = 0.0

    r1_correct = 0
    r2_correct = 0
    r3_correct = 0
    root_exact_correct = 0

    pat_correct = 0

    bio_tokens_total = 0
    bio_tokens_correct = 0
    bio_seq_exact_correct = 0

    with torch.no_grad():
        for batch in val_loader:
            char_ids = batch["char_ids"].to(device)
            char_lens = batch["char_lens"].to(device)
            r1_ids = batch["r1_ids"].to(device)
            r2_ids = batch["r2_ids"].to(device)
            r3_ids = batch["r3_ids"].to(device)
            pattern_ids = batch["pattern_ids"].to(device)
            bio_ids = batch["bio_ids"].to(device)

            batch_size = char_ids.size(0)
            total_samples += batch_size

            out = model(char_ids, char_lens)
            loss, m = model.compute_loss(out, r1_ids, r2_ids, r3_ids, pattern_ids, bio_ids)

            total_loss += m["loss_total"] * batch_size
            total_loss_root += m["loss_root"] * batch_size
            total_loss_pat += m["loss_pattern"] * batch_size
            total_loss_bio += m["loss_clitics"] * batch_size

            # Root predictions
            pred_r1 = out["logits_r1"].argmax(dim=-1)
            pred_r2 = out["logits_r2"].argmax(dim=-1)
            pred_r3 = out["logits_r3"].argmax(dim=-1)

            c_r1 = (pred_r1 == r1_ids)
            c_r2 = (pred_r2 == r2_ids)
            c_r3 = (pred_r3 == r3_ids)

            r1_correct += c_r1.sum().item()
            r2_correct += c_r2.sum().item()
            r3_correct += c_r3.sum().item()
            root_exact_correct += (c_r1 & c_r2 & c_r3).sum().item()

            # Pattern prediction
            pred_pat = out["logits_pattern"].argmax(dim=-1)
            pat_correct += (pred_pat == pattern_ids).sum().item()

            # Clitic BIO sequence prediction
            pred_bio = out["logits_clitics"].argmax(dim=-1)  # (batch, seq_len)
            mask = (bio_ids != -100)
            bio_tokens_total += mask.sum().item()
            bio_tokens_correct += ((pred_bio == bio_ids) & mask).sum().item()

            # Sequence exact match
            seq_match = ((pred_bio == bio_ids) | ~mask).all(dim=-1)
            bio_seq_exact_correct += seq_match.sum().item()

    return {
        "val_loss": total_loss / max(1, total_samples),
        "val_loss_root": total_loss_root / max(1, total_samples),
        "val_loss_pat": total_loss_pat / max(1, total_samples),
        "val_loss_bio": total_loss_bio / max(1, total_samples),
        "root_exact_acc": (root_exact_correct / total_samples) * 100.0,
        "r1_acc": (r1_correct / total_samples) * 100.0,
        "r2_acc": (r2_correct / total_samples) * 100.0,
        "r3_acc": (r3_correct / total_samples) * 100.0,
        "pattern_acc": (pat_correct / total_samples) * 100.0,
        "clitic_token_acc": (bio_tokens_correct / max(1, bio_tokens_total)) * 100.0,
        "clitic_seq_acc": (bio_seq_exact_correct / total_samples) * 100.0,
    }


def train(args: argparse.Namespace):
    torch.set_num_threads(2)
    device = torch.device(args.device)
    set_seed(args.seed)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt_path = ckpt_dir / "checkpoint_latest.pt"
    best_ckpt_path = ckpt_dir / "checkpoint_best.pt"
    vocab_path = ckpt_dir / "vocabularies.json"
    curve_path = ckpt_dir / "training_curve.json"
    summary_path = ckpt_dir / "summary.json"

    logger.info("Device: %s | Seed: %d | Ckpt Dir: %s", device, args.seed, ckpt_dir)

    # 1. Load Data
    data_dir = Path(args.data_dir)
    train_path = data_dir / "word_analyzer_train.json"
    dev_path = data_dir / "word_analyzer_dev.json"

    logger.info("Loading training data from %s...", train_path)
    with open(train_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)

    logger.info("Loading dev data from %s...", dev_path)
    with open(dev_path, "r", encoding="utf-8") as f:
        dev_data = json.load(f)

    # 2. Vocabularies
    if vocab_path.exists():
        logger.info("Loading vocabularies from %s...", vocab_path)
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
    else:
        logger.info("Building vocabularies from training set...")
        vocab = build_vocabularies(train_data)
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(vocab, f, ensure_ascii=False, indent=2)

    num_chars = len(vocab["char_to_id"])
    num_radicals = len(vocab["radical_to_id"])
    num_patterns = len(vocab["pattern_to_id"])
    num_bio = len(vocab["bio_to_id"])

    logger.info("Vocabularies: %d chars, %d radicals, %d pattern classes, %d BIO tags",
                num_chars, num_radicals, num_patterns, num_bio)

    # 3. Datasets and DataLoaders
    train_ds = WordAnalyzerDataset(train_data, vocab)
    dev_ds = WordAnalyzerDataset(dev_data, vocab)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_word_analyzer_batch,
        num_workers=0,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_word_analyzer_batch,
        num_workers=0,
    )

    logger.info("Train batches: %d | Dev batches: %d", len(train_loader), len(dev_loader))

    # 4. Model, Optimizer, Scheduler
    model = SmallWordAnalyzer(
        num_chars=num_chars,
        num_radicals=num_radicals,
        num_patterns=num_patterns,
        num_bio_tags=num_bio,
        embed_dim=args.embed_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    total_params = sum(p.num_grad_elements() if hasattr(p, 'num_grad_elements') else p.numel() for p in model.parameters())
    logger.info("Model parameters: %d (%.2fM)", total_params, total_params / 1e6)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1, min_lr=1e-5)

    start_epoch = 0
    start_batch_idx = 0
    global_step = 0
    cum_elapsed_sec = 0.0
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []

    # 5. Resume Checkpoint if available
    if args.resume and latest_ckpt_path.exists():
        logger.info("Resuming training from %s...", latest_ckpt_path)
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
        logger.info("Resumed at epoch %d, batch %d, step %d, elapsed %.2fh, best val loss %.4f",
                    start_epoch + 1, start_batch_idx, global_step, cum_elapsed_sec / 3600.0, best_val_loss)

    # 6. Training Loop with Slice Ceiling
    slice_start_time = time.time()
    max_slice_sec = args.max_hours * 3600.0
    total_budget_sec = args.total_hours * 3600.0

    epoch = start_epoch
    early_exit_reason = ""

    while True:
        if cum_elapsed_sec >= total_budget_sec:
            early_exit_reason = f"Reached total budget of {args.total_hours:.1f} hours"
            break

        slice_spent = time.time() - slice_start_time
        if slice_spent >= max_slice_sec:
            early_exit_reason = f"Reached slice time limit of {args.max_hours:.2f} hours (< 3h constraint)"
            break

        if epoch >= args.max_epochs:
            early_exit_reason = f"Completed all {args.max_epochs} epochs"
            break

        logger.info("--- Epoch %d Starting (resuming at batch %d) ---", epoch + 1, start_batch_idx)
        model.train()

        running_loss = 0.0
        running_root = 0.0
        running_pat = 0.0
        running_bio = 0.0
        running_tokens = 0

        epoch_start_time = time.time()
        slice_interrupted = False

        for batch_idx, batch in enumerate(train_loader):
            if batch_idx < start_batch_idx:
                continue

            # Check slice budget every batch
            slice_spent = time.time() - slice_start_time
            if slice_spent >= max_slice_sec:
                logger.info("Slice budget reached mid-epoch at epoch %d, batch %d/%d (%.2fh elapsed)",
                            epoch + 1, batch_idx, len(train_loader), (cum_elapsed_sec + slice_spent) / 3600.0)

                # Save mid-epoch checkpoint
                torch.save({
                    "epoch": epoch,
                    "batch_idx": batch_idx,
                    "global_step": global_step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "cum_elapsed_sec": cum_elapsed_sec + slice_spent,
                    "best_val_loss": best_val_loss,
                    "history": history,
                    "is_mid_epoch": True,
                }, latest_ckpt_path)

                slice_interrupted = True
                break

            char_ids = batch["char_ids"].to(device)
            char_lens = batch["char_lens"].to(device)
            r1_ids = batch["r1_ids"].to(device)
            r2_ids = batch["r2_ids"].to(device)
            r3_ids = batch["r3_ids"].to(device)
            pattern_ids = batch["pattern_ids"].to(device)
            bio_ids = batch["bio_ids"].to(device)

            batch_size = char_ids.size(0)

            optimizer.zero_grad()
            out = model(char_ids, char_lens)
            loss, m = model.compute_loss(out, r1_ids, r2_ids, r3_ids, pattern_ids, bio_ids)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            global_step += 1
            running_loss += m["loss_total"] * batch_size
            running_root += m["loss_root"] * batch_size
            running_pat += m["loss_pattern"] * batch_size
            running_bio += m["loss_clitics"] * batch_size
            running_tokens += batch_size

            # Periodic logging
            if (batch_idx + 1) % args.log_interval == 0 or (batch_idx + 1) == len(train_loader):
                cur_lr = optimizer.param_groups[0]["lr"]
                elapsed_h = (cum_elapsed_sec + (time.time() - slice_start_time)) / 3600.0
                logger.info(
                    "Epoch %d [%d/%d] | Loss: %.4f (Root: %.4f, Pat: %.4f, Clit: %.4f) | LR: %.2e | Elapsed: %.2fh | RAM: %.1f MB",
                    epoch + 1, batch_idx + 1, len(train_loader),
                    running_loss / max(1, running_tokens),
                    running_root / max(1, running_tokens),
                    running_pat / max(1, running_tokens),
                    running_bio / max(1, running_tokens),
                    cur_lr, elapsed_h, get_peak_ram_mb(),
                )

        if slice_interrupted:
            break

        # End of epoch evaluation
        start_batch_idx = 0
        epoch_sec = time.time() - epoch_start_time
        cum_elapsed_sec += epoch_sec
        slice_start_time = time.time()  # reset timer for next epoch inside slice

        val_metrics = evaluate(model, dev_loader, device)
        scheduler.step(val_metrics["val_loss"])

        epoch_summary = {
            "epoch": epoch + 1,
            "train_loss": running_loss / max(1, running_tokens),
            "val_loss": val_metrics["val_loss"],
            "root_exact_acc": val_metrics["root_exact_acc"],
            "r1_acc": val_metrics["r1_acc"],
            "r2_acc": val_metrics["r2_acc"],
            "r3_acc": val_metrics["r3_acc"],
            "pattern_acc": val_metrics["pattern_acc"],
            "clitic_token_acc": val_metrics["clitic_token_acc"],
            "clitic_seq_acc": val_metrics["clitic_seq_acc"],
            "lr": optimizer.param_groups[0]["lr"],
            "cum_elapsed_hours": cum_elapsed_sec / 3600.0,
            "peak_ram_mb": get_peak_ram_mb(),
        }
        history.append(epoch_summary)

        logger.info(
            "=== Epoch %d Done in %.1fm | Train Loss: %.4f | Val Loss: %.4f | Root Exact: %.2f%% | Pat Acc: %.2f%% | Clitic Seq: %.2f%% ===",
            epoch + 1, epoch_sec / 60.0, epoch_summary["train_loss"], val_metrics["val_loss"],
            val_metrics["root_exact_acc"], val_metrics["pattern_acc"], val_metrics["clitic_seq_acc"],
        )

        # Save latest checkpoint
        torch.save({
            "epoch": epoch,
            "batch_idx": 0,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "cum_elapsed_sec": cum_elapsed_sec,
            "best_val_loss": best_val_loss,
            "history": history,
            "is_mid_epoch": False,
        }, latest_ckpt_path)

        # Save best checkpoint
        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": best_val_loss,
                "val_metrics": val_metrics,
                "history": history,
                "cum_elapsed_sec": cum_elapsed_sec,
            }, best_ckpt_path)
            logger.info("New best validation loss: %.4f! Saved %s", best_val_loss, best_ckpt_path)

        # Update curve JSON
        with open(curve_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        epoch += 1

    total_spent_h = cum_elapsed_sec / 3600.0
    logger.info("Training paused/completed: %s (Total spent: %.2fh, Peak RAM: %.1f MB)",
                early_exit_reason, total_spent_h, get_peak_ram_mb())

    is_fully_done = (epoch >= args.max_epochs or cum_elapsed_sec >= total_budget_sec)
    summary_data = {
        "is_fully_done": is_fully_done,
        "epochs_completed": epoch,
        "best_val_loss": best_val_loss,
        "cum_elapsed_hours": total_spent_h,
        "peak_ram_mb": get_peak_ram_mb(),
        "exit_reason": early_exit_reason,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Train Small Word Analyzer")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--checkpoint-dir", type=str, default=str(DEFAULT_CKPT_DIR))
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--max-hours", type=float, default=2.8)
    parser.add_argument("--total-hours", type=float, default=6.0)
    parser.add_argument("--log-interval", type=int, default=200)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()

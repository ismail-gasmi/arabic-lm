"""
Task 24 Step T2: Training Pipeline for Trained Role and Case Tagger.

Features:
- Dual-head training: CrossEntropy on 12 syntactic roles + 4 syntactic cases.
- Masked loss over padding tokens.
- Supports modular feature ablation (--no-reader-features).
- Saves checkpoint_latest.pt and checkpoint_best.pt.
- Slice management: supports --resume and --max-runtime-hours (< 3.0h ceiling).
- Saves full evaluation metrics and per-role/case breakdown to eval_val.json.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import logging
import math
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tagger.model import (
    RoleTagger,
    RoleTaggerConfig,
    TaggerDataset,
    build_tagger_config_from_meta,
    collate_tagger_batch,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("tagger_train")

DATA_DIR = PROJECT_DIR / "data" / "tagger"
DEFAULT_CHECKPOINT_DIR = PROJECT_DIR / "results" / "checkpoints" / "tagger" / "s101"


def get_peak_ram_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def evaluate(
    model: RoleTagger,
    loader: DataLoader,
    meta: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    vocab = meta["vocab_mappings"]
    id2role = {v: k for k, v in vocab["role2id"].items()}
    id2case = {v: k for k, v in vocab["case2id"].items()}

    total_loss = 0.0
    total_role_loss = 0.0
    total_case_loss = 0.0
    total_words = 0

    role_correct = 0
    case_correct = 0

    role_counts = defaultdict(int)
    role_correct_counts = defaultdict(int)
    case_counts = defaultdict(int)
    case_correct_counts = defaultdict(int)

    with torch.no_grad():
        for batch in loader:
            char_ids = batch["char_ids"].to(device)
            char_mask = batch["char_mask"].to(device)
            cat_feats = {k: v.to(device) for k, v in batch["cat_features"].items()}
            cont_feats = {k: v.to(device) for k, v in batch["cont_features"].items()}
            word_mask = batch["word_mask"].to(device)
            gold_roles = batch["gold_roles"].to(device)
            gold_cases = batch["gold_cases"].to(device)

            out = model(
                char_ids=char_ids,
                char_mask=char_mask,
                cat_features=cat_feats,
                cont_features=cont_feats,
                word_mask=word_mask,
                gold_roles=gold_roles,
                gold_cases=gold_cases,
            )

            total_loss += out["loss"].item() * word_mask.sum().item()
            total_role_loss += out["loss_role"].item() * word_mask.sum().item()
            total_case_loss += out["loss_case"].item() * word_mask.sum().item()

            pred_roles = out["role_logits"].argmax(dim=-1)
            pred_cases = out["case_logits"].argmax(dim=-1)

            for b in range(word_mask.size(0)):
                for s in range(word_mask.size(1)):
                    if not word_mask[b, s]:
                        continue
                    total_words += 1
                    g_r = gold_roles[b, s].item()
                    p_r = pred_roles[b, s].item()
                    g_c = gold_cases[b, s].item()
                    p_c = pred_cases[b, s].item()

                    role_counts[g_r] += 1
                    if p_r == g_r:
                        role_correct += 1
                        role_correct_counts[g_r] += 1

                    case_counts[g_c] += 1
                    if p_c == g_c:
                        case_correct += 1
                        case_correct_counts[g_c] += 1

    avg_loss = total_loss / max(1, total_words)
    role_acc = role_correct / max(1, total_words)
    case_acc = case_correct / max(1, total_words)

    per_role_acc = {}
    for r_id, cnt in role_counts.items():
        r_name = id2role.get(r_id, str(r_id))
        per_role_acc[r_name] = {
            "count": cnt,
            "correct": role_correct_counts[r_id],
            "accuracy": round((role_correct_counts[r_id] / cnt) * 100.0, 2),
        }

    per_case_acc = {}
    for c_id, cnt in case_counts.items():
        c_name = id2case.get(c_id, str(c_id))
        per_case_acc[c_name] = {
            "count": cnt,
            "correct": case_correct_counts[c_id],
            "accuracy": round((case_correct_counts[c_id] / cnt) * 100.0, 2),
        }

    return {
        "val_loss": round(avg_loss, 4),
        "val_role_loss": round(total_role_loss / max(1, total_words), 4),
        "val_case_loss": round(total_case_loss / max(1, total_words), 4),
        "role_accuracy_pct": round(role_acc * 100.0, 2),
        "case_accuracy_pct": round(case_acc * 100.0, 2),
        "per_role_accuracy": per_role_acc,
        "per_case_accuracy": per_case_acc,
        "total_words_evaluated": total_words,
    }


def train(args: argparse.Namespace) -> None:
    torch.set_num_threads(2)
    device = torch.device("cpu")
    t_start = time.time()

    torch.manual_seed(args.seed)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    meta_path = DATA_DIR / "tagger_meta.json"
    train_path = DATA_DIR / "tagger_train.json"
    dev_path = DATA_DIR / "tagger_dev.json"

    logger.info("Loading tagger datasets from %s...", DATA_DIR)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(train_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)
    with open(dev_path, "r", encoding="utf-8") as f:
        dev_data = json.load(f)

    logger.info("Loaded %d train sentences (%d words), %d dev sentences (%d words).",
                len(train_data), meta["splits"]["train"]["words"],
                len(dev_data), meta["splits"]["dev"]["words"])

    train_dataset = TaggerDataset(train_data, meta)
    dev_dataset = TaggerDataset(dev_data, meta)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_tagger_batch(b, meta),
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_tagger_batch(b, meta),
    )

    use_reader = not args.no_reader_features
    config = build_tagger_config_from_meta(meta, use_reader_features=use_reader)
    config.dropout = args.dropout
    model = RoleTagger(config).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Initialized RoleTagger (use_reader_features=%s). Trainable parameters: %s",
                use_reader, f"{total_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    start_epoch = 1
    best_role_acc = 0.0
    history: List[Dict[str, Any]] = []

    latest_ckpt_path = save_dir / "checkpoint_latest.pt"
    best_ckpt_path = save_dir / "checkpoint_best.pt"

    if args.resume and latest_ckpt_path.exists():
        logger.info("Resuming training from %s...", latest_ckpt_path)
        ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_role_acc = ckpt.get("best_role_acc", 0.0)
        history = ckpt.get("history", [])
        logger.info("Resumed from epoch %d (best_role_acc=%.2f%%).", start_epoch - 1, best_role_acc)

    max_seconds = args.max_runtime_hours * 3600.0

    for epoch in range(start_epoch, args.epochs + 1):
        t_epoch_start = time.time()
        model.train()
        train_loss = 0.0
        train_role_loss = 0.0
        train_case_loss = 0.0
        train_words = 0

        for b_idx, batch in enumerate(train_loader):
            optimizer.zero_grad()
            char_ids = batch["char_ids"].to(device)
            char_mask = batch["char_mask"].to(device)
            cat_feats = {k: v.to(device) for k, v in batch["cat_features"].items()}
            cont_feats = {k: v.to(device) for k, v in batch["cont_features"].items()}
            word_mask = batch["word_mask"].to(device)
            gold_roles = batch["gold_roles"].to(device)
            gold_cases = batch["gold_cases"].to(device)

            out = model(
                char_ids=char_ids,
                char_mask=char_mask,
                cat_features=cat_feats,
                cont_features=cont_feats,
                word_mask=word_mask,
                gold_roles=gold_roles,
                gold_cases=gold_cases,
            )

            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            n_w = word_mask.sum().item()
            train_loss += loss.item() * n_w
            train_role_loss += out["loss_role"].item() * n_w
            train_case_loss += out["loss_case"].item() * n_w
            train_words += n_w

        avg_train_loss = train_loss / max(1, train_words)
        epoch_time = time.time() - t_epoch_start

        # Evaluate on dev
        val_metrics = evaluate(model, dev_loader, meta, device)
        scheduler.step(val_metrics["role_accuracy_pct"])

        current_lr = optimizer.param_groups[0]["lr"]
        val_role_acc = val_metrics["role_accuracy_pct"]
        val_case_acc = val_metrics["case_accuracy_pct"]

        is_best = val_role_acc > best_role_acc
        if is_best:
            best_role_acc = val_role_acc

        epoch_record = {
            "epoch": epoch,
            "epoch_time_s": round(epoch_time, 2),
            "lr": current_lr,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": val_metrics["val_loss"],
            "role_accuracy_pct": val_role_acc,
            "case_accuracy_pct": val_case_acc,
            "is_best": is_best,
        }
        history.append(epoch_record)

        logger.info(
            "Epoch %2d/%2d [%.1fs] | Train Loss: %.4f | Val Loss: %.4f | Role Acc: %.2f%% | Case Acc: %.2f%%%s",
            epoch, args.epochs, epoch_time, avg_train_loss, val_metrics["val_loss"],
            val_role_acc, val_case_acc, " [BEST]" if is_best else ""
        )

        # Checkpoint state
        ckpt_state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "config": config,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_role_acc": best_role_acc,
            "history": history,
            "val_metrics": val_metrics,
        }
        torch.save(ckpt_state, latest_ckpt_path)
        if is_best:
            torch.save(ckpt_state, best_ckpt_path)

        # Runtime safety check (< 3.0h ceiling)
        elapsed = time.time() - t_start
        if elapsed + (epoch_time * 1.5) > max_seconds:
            logger.info("Approaching runtime ceiling (%.1f s elapsed). Terminating slice gracefully.", elapsed)
            break

    # Save final eval_val.json
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    eval_val_path = save_dir / "eval_val.json"
    eval_val_data = {
        "task": "24-T2",
        "seed": args.seed,
        "use_reader_features": use_reader,
        "total_parameters": total_params,
        "wall_clock_runtime_s": round(time.time() - t_start, 2),
        "peak_ram_mb": round(get_peak_ram_mb(), 1),
        "memory_ceiling_mb": 3500.0,
        "best_epoch": best_ckpt["epoch"],
        "best_val_metrics": best_ckpt["val_metrics"],
        "training_history": history,
    }
    with open(eval_val_path, "w", encoding="utf-8") as f:
        json.dump(eval_val_data, f, indent=2, ensure_ascii=False)
    logger.info("Saved final evaluation report to %s", eval_val_path)
    logger.info("Training complete. Peak RAM: %.1f MB. Best Role Acc: %.2f%%.",
                eval_val_data["peak_ram_mb"], best_role_acc)


def main():
    parser = argparse.ArgumentParser(description="Task 24 Step T2: Trained Role & Case Tagger Training")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay (default: 1e-4)")
    parser.add_argument("--epochs", type=int, default=15, help="Number of epochs (default: 15)")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout probability (default: 0.2)")
    parser.add_argument("--seed", type=int, default=101, help="Random seed (default: 101)")
    parser.add_argument("--no-reader-features", action="store_true", help="Disable reader features (for ablation)")
    parser.add_argument("--save-dir", type=str, default=str(DEFAULT_CHECKPOINT_DIR), help="Save directory")
    parser.add_argument("--resume", action="store_true", help="Resume training from latest checkpoint")
    parser.add_argument("--max-runtime-hours", type=float, default=2.8, help="Max runtime in hours (< 3.0h)")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()

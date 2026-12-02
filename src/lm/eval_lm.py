"""Evaluation routines for Language Models: Bits Per Character (BPC) and Unseen Words BPW.

Task 03 - T3 / T4:
- bits per character = total -log2 p over a set of windows / total unvowelled characters in those windows' text (spaces between words counted).
  Character count comes from the surface text, never from tokens.
- bits per word on words in results/unseen_words_dev.json.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from lm.data import compute_window_characters


def evaluate_bpc_flat(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate bits per character on flat LM."""
    model.eval()
    total_nats = 0.0
    total_chars = 0
    total_tokens = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            targets = batch["targets"].to(device)
            chars = batch["total_chars"]

            state_ids = batch.get("state_ids")
            if state_ids is not None:
                state_ids = state_ids.to(device)
            tool_ids = batch.get("tool_ids")
            if tool_ids is not None:
                tool_ids = tool_ids.to(device)

            logits, _ = model(input_ids, state_ids=state_ids, tool_ids=tool_ids)
            # Cross entropy per token (nats)
            # Flatten
            logits_flat = logits.view(-1, logits.size(-1))
            targets_flat = targets.view(-1)
            valid_mask = targets_flat != -100

            if valid_mask.sum() == 0:
                continue

            loss = F.cross_entropy(logits_flat[valid_mask], targets_flat[valid_mask], reduction="sum")
            total_nats += loss.item()
            total_chars += chars
            total_tokens += valid_mask.sum().item()

    total_bits = total_nats / math.log(2.0)
    bpc = total_bits / total_chars if total_chars > 0 else 0.0
    bpt = total_bits / total_tokens if total_tokens > 0 else 0.0

    return {
        "bpc": round(bpc, 4),
        "bits_per_token": round(bpt, 4),
        "total_bits": round(total_bits, 2),
        "total_chars": total_chars,
        "total_tokens": total_tokens,
    }


def evaluate_bpc_pooled(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate bits per character on word-pooled LM."""
    model.eval()
    total_nats = 0.0
    total_chars = 0
    total_tokens = 0

    with torch.no_grad():
        for batch in dataloader:
            word_tok_ids = batch["word_token_ids"].to(device)
            word_mask = batch["word_mask"].to(device)
            targets = batch["targets"].to(device)
            target_mask = batch["target_mask"].to(device)
            chars = batch["total_chars"]

            logits, _ = model(word_tok_ids, word_mask)

            flat_logits = logits.view(-1, logits.size(-1))
            flat_targets = targets.view(-1)
            valid_mask = target_mask.view(-1).bool()

            if valid_mask.sum() == 0:
                continue

            loss = F.cross_entropy(flat_logits[valid_mask], flat_targets[valid_mask], reduction="sum")
            total_nats += loss.item()
            total_chars += chars
            total_tokens += valid_mask.sum().item()

    total_bits = total_nats / math.log(2.0)
    bpc = total_bits / total_chars if total_chars > 0 else 0.0
    bpt = total_bits / total_tokens if total_tokens > 0 else 0.0

    return {
        "bpc": round(bpc, 4),
        "bits_per_token": round(bpt, 4),
        "total_bits": round(total_bits, 2),
        "total_chars": total_chars,
        "total_tokens": total_tokens,
    }


def evaluate_unseen_words_bpw(
    model: nn.Module,
    windows: List[List[str]],
    encode_fn,
    unseen_words_path: Path,
    device: torch.device,
    is_pooled: bool = False,
    eow_token_id: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate bits per word on unseen dev words."""
    if not unseen_words_path.exists():
        return {"unseen_bpw": 0.0, "unseen_count": 0}

    with open(unseen_words_path, "r", encoding="utf-8") as f:
        unseen_dict = json.load(f)
    unseen_set = set(unseen_dict.keys())

    model.eval()
    total_bits = 0.0
    total_words_scored = 0

    with torch.no_grad():
        for win in windows:
            for w in win:
                if w in unseen_set:
                    tok_ids = encode_fn(w)
                    if not tok_ids:
                        continue

                    # Score word in isolation
                    if not is_pooled:
                        # Flat: predict tok_ids
                        inp = torch.tensor([[0] + tok_ids[:-1]], dtype=torch.long, device=device)
                        tar = torch.tensor([tok_ids], dtype=torch.long, device=device)
                        logits, _ = model(inp)
                        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), tar.view(-1), reduction="sum")
                        total_bits += loss.item() / math.log(2.0)
                        total_words_scored += 1
                    else:
                        # Pooled: local decoder predicts tok_ids + EOW
                        max_toks = 8
                        k = min(len(tok_ids), max_toks)
                        w_ids = torch.zeros((1, 1, max_toks), dtype=torch.long, device=device)
                        w_ids[0, 0, :k] = torch.tensor(tok_ids[:k], dtype=torch.long, device=device)
                        w_mask = torch.zeros((1, 1, max_toks), dtype=torch.float32, device=device)
                        w_mask[0, 0, :k] = 1.0

                        targets = torch.full((1, 1, 1 + max_toks), -100, dtype=torch.long, device=device)
                        t_mask = torch.zeros((1, 1, 1 + max_toks), dtype=torch.float32, device=device)
                        for j in range(k):
                            targets[0, 0, j] = tok_ids[j]
                            t_mask[0, 0, j] = 1.0
                        targets[0, 0, k] = eow_token_id
                        t_mask[0, 0, k] = 1.0

                        logits, _ = model(w_ids, w_mask)
                        flat_log = logits.view(-1, logits.size(-1))
                        flat_tar = targets.view(-1)
                        v_mask = t_mask.view(-1).bool()
                        loss = F.cross_entropy(flat_log[v_mask], flat_tar[v_mask], reduction="sum")
                        total_bits += loss.item() / math.log(2.0)
                        total_words_scored += 1

    bpw = total_bits / total_words_scored if total_words_scored > 0 else 0.0
    return {
        "unseen_bpw": round(bpw, 4),
        "unseen_count": total_words_scored,
    }

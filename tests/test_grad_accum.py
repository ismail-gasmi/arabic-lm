"""Unit tests for gradient accumulation equivalence (Task 08 - A5).

Verifies that accumulating gradients across micro-batches produces the exact same
gradient (tolerance 1e-5) as computing gradients over the full batch in a single pass.
Tests both Flat (GPTDecoder) and Pooled (WordPooledLM) architectures.
"""

import copy
import sys
from pathlib import Path
import pytest
import torch
import torch.nn as nn

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.model import GPTDecoder, LMConfig
from lm.pooled import PooledLMConfig, WordPooledLM


def test_grad_accum_flat_matches_full_batch():
    """Verify gradient accumulation on GPTDecoder matches full-batch gradients within 1e-5."""
    torch.manual_seed(42)
    device = torch.device("cpu")

    cfg = LMConfig(vocab_size=50, d_model=32, n_layers=2, n_heads=2, max_seq_len=64)
    model_full = GPTDecoder(cfg).to(device)
    model_accum = copy.deepcopy(model_full)

    # Synthetic batch: 4 sequences of length 16
    batch_size = 4
    seq_len = 16
    input_ids = torch.randint(0, 50, (batch_size, seq_len), device=device)
    targets = torch.randint(0, 50, (batch_size, seq_len), device=device)

    # 1. Full batch execution
    model_full.zero_grad()
    _, loss_full = model_full(input_ids, targets=targets)
    loss_full.backward()

    # 2. Gradient accumulation: 2 micro-batches of size 2
    model_accum.zero_grad()
    micro_batch_size = 2
    grad_accum_steps = 2
    for i in range(grad_accum_steps):
        mb_input = input_ids[i * micro_batch_size : (i + 1) * micro_batch_size]
        mb_targets = targets[i * micro_batch_size : (i + 1) * micro_batch_size]
        _, mb_loss = model_accum(mb_input, targets=mb_targets)
        # Scaled by grad_accum_steps
        (mb_loss / grad_accum_steps).backward()

    # Compare gradients parameter by parameter
    max_diff = 0.0
    for (name_f, p_f), (name_a, p_a) in zip(model_full.named_parameters(), model_accum.named_parameters()):
        assert p_f.grad is not None, f"Gradient for {name_f} is None in full model"
        assert p_a.grad is not None, f"Gradient for {name_a} is None in accum model"
        diff = torch.max(torch.abs(p_f.grad - p_a.grad)).item()
        if diff > max_diff:
            max_diff = diff
        assert torch.allclose(p_f.grad, p_a.grad, atol=1e-5, rtol=1e-5), (
            f"Gradient mismatch in {name_f}: max diff {diff:.6e} > 1e-5"
        )

    print(f"Flat model max grad diff: {max_diff:.6e}")


def test_grad_accum_pooled_matches_full_batch():
    """Verify gradient accumulation on WordPooledLM matches full-batch gradients within 1e-5."""
    torch.manual_seed(42)
    device = torch.device("cpu")

    cfg = PooledLMConfig(
        vocab_size=50,
        d_model=32,
        n_layers=2,
        n_heads=2,
        max_tokens_per_word=4,
        n_local_layers=1,
    )
    model_full = WordPooledLM(cfg).to(device)
    model_accum = copy.deepcopy(model_full)

    # Synthetic batch: 4 windows, each 8 words, each word up to 4 tokens
    batch_size = 4
    num_words = 8
    max_toks = 4
    word_tok_ids = torch.randint(1, 49, (batch_size, num_words, max_toks), device=device)
    word_mask = torch.ones((batch_size, num_words, max_toks), device=device)
    targets = torch.randint(1, 49, (batch_size, num_words, 1 + max_toks), device=device)
    target_mask = torch.ones((batch_size, num_words, 1 + max_toks), device=device)

    # 1. Full batch execution
    model_full.zero_grad()
    _, loss_full = model_full(word_tok_ids, word_mask, targets=targets, target_mask=target_mask)
    loss_full.backward()

    # 2. Gradient accumulation: 2 micro-batches of size 2
    model_accum.zero_grad()
    micro_batch_size = 2
    grad_accum_steps = 2
    for i in range(grad_accum_steps):
        mb_wt = word_tok_ids[i * micro_batch_size : (i + 1) * micro_batch_size]
        mb_wm = word_mask[i * micro_batch_size : (i + 1) * micro_batch_size]
        mb_tar = targets[i * micro_batch_size : (i + 1) * micro_batch_size]
        mb_tm = target_mask[i * micro_batch_size : (i + 1) * micro_batch_size]
        _, mb_loss = model_accum(mb_wt, mb_wm, targets=mb_tar, target_mask=mb_tm)
        (mb_loss / grad_accum_steps).backward()

    # Compare gradients parameter by parameter
    max_diff = 0.0
    for (name_f, p_f), (name_a, p_a) in zip(model_full.named_parameters(), model_accum.named_parameters()):
        assert p_f.grad is not None, f"Gradient for {name_f} is None in full model"
        assert p_a.grad is not None, f"Gradient for {name_a} is None in accum model"
        diff = torch.max(torch.abs(p_f.grad - p_a.grad)).item()
        if diff > max_diff:
            max_diff = diff
        assert torch.allclose(p_f.grad, p_a.grad, atol=1e-5, rtol=1e-5), (
            f"Gradient mismatch in {name_f}: max diff {diff:.6e} > 1e-5"
        )

    print(f"Pooled model max grad diff: {max_diff:.6e}")

"""Architecture and gradient flow unit test for WordPooledLM tree_intensity mode (Task 08 - A4).

Replaces test_t4_results.py (which asserted experimental numbers) with a rigorous test
of model code:
1. Instantiates WordPooledLM with root_mode="tree_intensity".
2. Runs a forward pass on a 2-word window.
3. Verifies output shapes.
4. Runs backward pass and asserts gradients are non-zero across:
   - c1_embeddings
   - c1c2_embeddings
   - weight_embeddings
   - tok_embeddings
"""

import sys
from pathlib import Path
import pytest
import torch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.pooled import PooledLMConfig, WordPooledLM


def test_tree_intensity_forward_and_backward_gradient_flow():
    cfg = PooledLMConfig(
        d_model=32,
        n_layers=2,
        n_heads=2,
        vocab_size=9072,
        max_tokens_per_word=8,
        n_local_layers=1,
        root_mode="tree_intensity",
        root_features_path="projects/arabic-lm/data/meaning/root_branch_intensity_features.json",
    )
    model = WordPooledLM(cfg)

    # 2-word window, batch size 1
    # Word 0: token id 50 (in root range [19, 3760))
    # Word 1: token id 100 (in root range)
    word_tok_ids = torch.zeros((1, 2, 8), dtype=torch.long)
    word_tok_ids[0, 0, 0] = 50
    word_tok_ids[0, 1, 0] = 100
    word_mask = torch.ones((1, 2, 8), dtype=torch.float32)

    targets = torch.full((1, 2, 9), 10, dtype=torch.long)
    target_mask = torch.ones((1, 2, 9), dtype=torch.float32)

    logits, loss = model(word_tok_ids, word_mask, targets=targets, target_mask=target_mask)

    # Verify forward shapes
    assert logits.shape == (1, 2, 9, model.total_vocab), f"Unexpected logits shape: {logits.shape}"
    assert loss is not None and loss.item() > 0.0

    # Verify backward gradient flow
    loss.backward()

    assert model.tok_embeddings.weight.grad is not None
    assert model.c1_embeddings.weight.grad is not None
    assert model.c1c2_embeddings.weight.grad is not None
    assert model.weight_embeddings.weight.grad is not None

    assert torch.any(model.tok_embeddings.weight.grad != 0), "tok_embeddings received zero gradients"
    assert torch.any(model.c1_embeddings.weight.grad != 0), "c1_embeddings received zero gradients"
    assert torch.any(model.c1c2_embeddings.weight.grad != 0), "c1c2_embeddings received zero gradients"
    assert torch.any(model.weight_embeddings.weight.grad != 0), "weight_embeddings received zero gradients"

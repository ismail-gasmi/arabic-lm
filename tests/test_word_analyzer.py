"""
Unit tests for Task 22: Small Word Analyzer.
Tests:
1. Tensor shape verification across all multi-task heads
2. Loss computation and gradient propagation
3. Overfit test on a small batch (loss -> 0, 100% accuracy)
"""

import sys
from pathlib import Path
import pytest
import torch
import torch.optim as optim

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from word_analyzer.model import SmallWordAnalyzer
from word_analyzer.dataset import collate_word_analyzer_batch, BIO_TO_ID


def test_word_analyzer_shapes():
    num_chars = 40
    num_radicals = 30
    num_patterns = 100
    num_bio = 5

    model = SmallWordAnalyzer(
        num_chars=num_chars,
        num_radicals=num_radicals,
        num_patterns=num_patterns,
        num_bio_tags=num_bio,
        embed_dim=32,
        hidden_size=64,
        num_layers=2,
    )
    model.eval()

    batch_size = 4
    seq_len = 7
    char_ids = torch.randint(1, num_chars, (batch_size, seq_len))
    char_lens = torch.tensor([7, 5, 4, 2], dtype=torch.long)
    # Zero out padding
    for i, l in enumerate(char_lens):
        char_ids[i, l:] = 0

    with torch.no_grad():
        out = model(char_ids, char_lens)

    assert out["logits_r1"].shape == (batch_size, num_radicals)
    assert out["logits_r2"].shape == (batch_size, num_radicals)
    assert out["logits_r3"].shape == (batch_size, num_radicals)
    assert out["logits_pattern"].shape == (batch_size, num_patterns)
    assert out["logits_clitics"].shape == (batch_size, seq_len, num_bio)
    assert out["word_repr"].shape == (batch_size, 128)  # 64 * 2


def test_word_analyzer_loss_and_gradients():
    model = SmallWordAnalyzer(
        num_chars=40,
        num_radicals=30,
        num_patterns=50,
        num_bio_tags=5,
        embed_dim=32,
        hidden_size=64,
    )
    model.train()

    batch_size = 3
    seq_len = 5
    char_ids = torch.randint(1, 40, (batch_size, seq_len))
    char_lens = torch.tensor([5, 4, 3], dtype=torch.long)
    for i, l in enumerate(char_lens):
        char_ids[i, l:] = 0

    r1_ids = torch.randint(0, 30, (batch_size,))
    r2_ids = torch.randint(0, 30, (batch_size,))
    r3_ids = torch.randint(0, 30, (batch_size,))
    pattern_ids = torch.randint(0, 50, (batch_size,))
    bio_ids = torch.randint(0, 5, (batch_size, seq_len))
    for i, l in enumerate(char_lens):
        bio_ids[i, l:] = -100

    out = model(char_ids, char_lens)
    loss, metrics = model.compute_loss(out, r1_ids, r2_ids, r3_ids, pattern_ids, bio_ids)

    assert torch.isfinite(loss)
    assert loss.item() > 0.0

    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter {name} has no gradient"


def test_word_analyzer_overfit():
    """Overfits on a tiny 4-word batch to verify optimization and representation capacity."""
    torch.manual_seed(42)

    num_chars = 30
    num_radicals = 15
    num_patterns = 10
    num_bio = 5

    model = SmallWordAnalyzer(
        num_chars=num_chars,
        num_radicals=num_radicals,
        num_patterns=num_patterns,
        num_bio_tags=num_bio,
        embed_dim=32,
        hidden_size=64,
        num_layers=1,
        dropout=0.0,
    )
    model.train()

    batch = [
        {"char_ids": [2, 5, 8], "r1_id": 1, "r2_id": 2, "r3_id": 3, "pattern_id": 4, "bio_ids": [0, 0, 0]},
        {"char_ids": [10, 2, 5, 8, 12], "r1_id": 1, "r2_id": 2, "r3_id": 3, "pattern_id": 4, "bio_ids": [1, 0, 0, 0, 3]},
        {"char_ids": [4, 7], "r1_id": 0, "r2_id": 0, "r3_id": 0, "pattern_id": 0, "bio_ids": [0, 0]},
        {"char_ids": [3, 6, 9], "r1_id": 5, "r2_id": 6, "r3_id": 7, "pattern_id": 2, "bio_ids": [0, 0, 0]},
    ]
    collated = collate_word_analyzer_batch(batch)

    optimizer = optim.Adam(model.parameters(), lr=0.02)

    initial_loss = None
    final_loss = None

    for step in range(50):
        optimizer.zero_grad()
        out = model(collated["char_ids"], collated["char_lens"])
        loss, _ = model.compute_loss(
            out,
            collated["r1_ids"],
            collated["r2_ids"],
            collated["r3_ids"],
            collated["pattern_ids"],
            collated["bio_ids"],
        )
        if initial_loss is None:
            initial_loss = loss.item()
        loss.backward()
        optimizer.step()
        final_loss = loss.item()

    assert final_loss < 0.1, f"Expected final loss < 0.1, got {final_loss:.4f}"
    assert final_loss < initial_loss * 0.05, f"Loss did not drop by >95%: init={initial_loss:.4f}, final={final_loss:.4f}"

    # Verify 100% accuracy on batch
    model.eval()
    with torch.no_grad():
        out = model(collated["char_ids"], collated["char_lens"])
        pred_r1 = out["logits_r1"].argmax(dim=-1)
        pred_r2 = out["logits_r2"].argmax(dim=-1)
        pred_r3 = out["logits_r3"].argmax(dim=-1)
        pred_pat = out["logits_pattern"].argmax(dim=-1)

        assert torch.equal(pred_r1, collated["r1_ids"])
        assert torch.equal(pred_r2, collated["r2_ids"])
        assert torch.equal(pred_r3, collated["r3_ids"])
        assert torch.equal(pred_pat, collated["pattern_ids"])

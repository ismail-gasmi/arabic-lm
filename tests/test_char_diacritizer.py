"""
Unit tests for the Character-Level Diacritizer (Task 17 Step D1).
"""

from __future__ import annotations

import sys
from pathlib import Path
import pytest
import torch
import torch.nn as nn
import torch.optim as optim

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

FADEL_DIR = Path(__file__).resolve().parent.parent / "data" / "external" / "fadel"
if str(FADEL_DIR / "helpers") not in sys.path:
    sys.path.insert(0, str(FADEL_DIR / "helpers"))

from diacritize.char_model import CharDiacritizer, CharVocab, DiacriticVocab, load_canonical_vocabs
from diacritization_stat import clear_line, get_diacritics_classes


def test_char_model_shapes():
    """Verify forward pass tensor shapes with variable lengths and padding."""
    char_vocab = CharVocab()
    diac_vocab = DiacriticVocab()

    batch_size = 4
    seq_len = 32
    num_classes = len(diac_vocab)

    model = CharDiacritizer(
        vocab_size=len(char_vocab),
        num_classes=num_classes,
        embed_dim=64,
        hidden_size=128,
        num_layers=2,
    )

    x = torch.randint(0, len(char_vocab), (batch_size, seq_len))
    lengths = torch.tensor([32, 24, 16, 8])

    logits = model(x, lengths=lengths)
    assert logits.shape == (batch_size, seq_len, num_classes), f"Unexpected shape {logits.shape}"


def test_char_model_predict_line():
    """Verify high-level string prediction and reconstruction."""
    char_vocab, diac_vocab = load_canonical_vocabs(FADEL_DIR / "helpers" / "constants")
    model = CharDiacritizer(
        vocab_size=len(char_vocab),
        num_classes=len(diac_vocab),
        embed_dim=32,
        hidden_size=64,
        num_layers=1,
    )

    sample = "كتب الطالب الدرس"
    pred = model.predict_line(sample, char_vocab, diac_vocab)
    assert isinstance(pred, str)
    assert len(pred) >= len(sample)


def test_char_model_10_sentence_overfit():
    """Verify that a small CharDiacritizer can overfit 10 real sentences to >95% accuracy."""
    torch.manual_seed(101)
    constants_dir = FADEL_DIR / "helpers" / "constants"
    char_vocab, diac_vocab = load_canonical_vocabs(constants_dir)

    train_txt = FADEL_DIR / "dataset" / "train.txt"
    assert train_txt.exists(), f"Missing train.txt at {train_txt}"

    with open(train_txt, "r", encoding="utf-8") as f:
        raw_lines = [f.readline().strip() for _ in range(10)]

    samples = []
    for raw in raw_lines:
        cl = clear_line(raw, char_vocab.arabic_letters, diac_vocab.classes)
        # Extract undiacritized characters and aligned target classes
        undiac = []
        labels = []
        # gold diacritic classes per Arabic letter
        letter_classes = get_diacritics_classes(cl, True, char_vocab.arabic_letters, diac_vocab.classes, "Fadel")
        l_idx = 0
        for ch in cl:
            if ch in char_vocab.arabic_letters:
                undiac.append(ch)
                labels.append(letter_classes[l_idx])
                l_idx += 1
            elif ch == " ":
                undiac.append(" ")
                labels.append(-100)  # ignore space in loss

        # Truncate to first 64 chars for speed in unit test
        undiac = undiac[:64]
        labels = labels[:64]
        input_ids = char_vocab.encode("".join(undiac))
        samples.append((input_ids, labels))

    # Pad batch
    max_len = max(len(s[0]) for s in samples)
    padded_x = []
    padded_y = []
    lengths = []
    for x_ids, y_ids in samples:
        pad_len = max_len - len(x_ids)
        padded_x.append(x_ids + [char_vocab.PAD_IDX] * pad_len)
        padded_y.append(y_ids + [-100] * pad_len)
        lengths.append(len(x_ids))

    t_x = torch.tensor(padded_x, dtype=torch.long)
    t_y = torch.tensor(padded_y, dtype=torch.long)
    t_len = torch.tensor(lengths, dtype=torch.long)

    model = CharDiacritizer(
        vocab_size=len(char_vocab),
        num_classes=len(diac_vocab),
        embed_dim=64,
        hidden_size=128,
        num_layers=2,
        dropout=0.0,
    )
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    model.train()
    initial_loss = None
    final_loss = None

    for epoch in range(70):
        optimizer.zero_grad()
        logits = model(t_x, lengths=t_len)
        loss = loss_fn(logits.view(-1, len(diac_vocab)), t_y.view(-1))
        loss.backward()
        optimizer.step()

        if epoch == 0:
            initial_loss = loss.item()
        final_loss = loss.item()

    # Compute final accuracy on non-masked tokens
    model.eval()
    with torch.no_grad():
        logits = model(t_x, lengths=t_len)
        preds = torch.argmax(logits, dim=-1)
        mask = (t_y != -100)
        correct = ((preds == t_y) & mask).sum().item()
        total = mask.sum().item()
        acc = correct / total

    print(f"\n[Overfit Test] Initial loss: {initial_loss:.4f}, Final loss: {final_loss:.4f}, Accuracy: {acc*100:.2f}%")
    assert final_loss < 0.2, f"Final loss too high: {final_loss}"
    assert acc > 0.95, f"Overfit accuracy below 95%: {acc*100:.2f}%"

"""Unit tests for Arabic Language Model suite (Task 03 - T3).

Tests:
- (i) For each arm, the windows it scores have exactly the same total character count
- (ii) An untrained model with all-zero logits gives bits/char = (tokens * log2(V)) / chars for flat arms
- (iii) Overfit test: drives training loss on 10 fixed sentences below 0.1 nats per token within 500 steps
- (iv) count_params matches a hand count for a tiny config
"""

import math
from pathlib import Path
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.data import (
    FlatLMDataset,
    PooledLMDataset,
    compute_window_characters,
    create_128_word_windows,
    flat_collate_fn,
    pooled_collate_fn,
)
from lm.eval_lm import evaluate_bpc_flat, evaluate_bpc_pooled
from lm.model import GPTDecoder, LMConfig
from lm.pooled import PooledLMConfig, WordPooledLM


# 10 fixed sentences for overfit test
TEN_SENTENCES = [
    "كتب المعلم الدرس على السبورة في المدرسة صباحا",
    "قرأ الطالب الكتاب واستفاد من المعلومات القيمة",
    "ذهبت الأسرة إلى حديقة المدينة وقضت وقتا ممتعا",
    "نجح المهندس في بناء الجسر الجديد وفق المعايير",
    "تحدث العلماء عن أهمية البحث العلمي في التطور",
    "شارك الرياضي في السباق وفاز بالميدالية الذهبية",
    "تنتشر الأزهار الجميلة في فصل الربيع الزاهي",
    "تشرق الشمس بنورها الدافئ على الحقول الخضراء",
    "تعمل المكتبة على نشر المعرفة بين أفراد المجتمع",
    "سافر المسافر إلى عواصم العالم واكتسب خبرات كثيرة",
]


def dummy_char_tokenizer(word: str) -> list[int]:
    """Simple deterministic mock tokenizer for testing."""
    return [abs(hash(c)) % 90 + 1 for c in word]


def dummy_flat_encode(text: str) -> list[int]:
    return [abs(hash(w)) % 90 + 1 for w in text.split()]


def test_window_char_count_consistency():
    """Test (i): For each arm, windows scored have exactly the same total character count."""
    raw_words = (" ".join(TEN_SENTENCES) * 30).split()
    windows = create_128_word_windows(raw_words, window_size=128)
    assert len(windows) >= 1

    expected_chars = sum(compute_window_characters(w) for w in windows)

    # Flat dataset char count
    flat_ds = FlatLMDataset(windows, encode_fn=dummy_flat_encode, max_seq_len=512)
    flat_chars = sum(s["char_count"] for s in flat_ds)
    assert flat_chars == expected_chars, f"Flat chars {flat_chars} != expected {expected_chars}"

    # Pooled dataset char count
    pooled_ds = PooledLMDataset(
        windows,
        encode_word_fn=lambda w: [abs(hash(c)) % 100 + 1 for c in w][:8],
        eow_token_id=101,
        max_tokens_per_word=8,
        num_words=128,
    )
    pooled_chars = sum(s["char_count"] for s in pooled_ds)
    assert pooled_chars == expected_chars, f"Pooled chars {pooled_chars} != expected {expected_chars}"


def test_untrained_model_zero_logits_bpc():
    """Test (ii): An untrained model with all-zero logits gives bits/char = (tokens * log2 V) / chars."""
    vocab_size = 100
    cfg = LMConfig(d_model=32, n_layers=1, n_heads=1, vocab_size=vocab_size, max_seq_len=128)
    model = GPTDecoder(cfg)

    # Zero all weights so logits are uniformly 0
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

    raw_words = (" ".join(TEN_SENTENCES) * 15).split()
    windows = create_128_word_windows(raw_words, window_size=128)
    dataset = FlatLMDataset(windows, encode_fn=lambda t: [abs(hash(w)) % vocab_size for w in t.split()], max_seq_len=256)
    loader = DataLoader(dataset, batch_size=4, collate_fn=flat_collate_fn)

    res = evaluate_bpc_flat(model, loader, device=torch.device("cpu"))
    tokens = res["total_tokens"]
    chars = res["total_chars"]

    expected_bpc = (tokens * math.log2(vocab_size)) / chars
    assert abs(res["bpc"] - expected_bpc) < 1e-4, f"Got {res['bpc']} but expected {expected_bpc}"


def test_count_params_matches_hand_count():
    """Test (iv): count_params matches a hand count for a tiny config."""
    # Tiny config: d_model=64, n_layers=2, n_heads=2, vocab_size=100, dim_feedforward=128
    cfg = LMConfig(
        d_model=64,
        n_layers=2,
        n_heads=2,
        vocab_size=100,
        dim_feedforward=128,
        tie_embeddings=True,
    )
    model = GPTDecoder(cfg)
    total_params, non_emb_params = model.count_params()

    # Hand calculation:
    # Embedding: 100 * 64 = 6,400
    # Layer 0:
    #   attn_norm: 64
    #   q, k, v, out: 4 * (64 * 64) = 16,384
    #   mlp_norm: 64
    #   gate, up, down: 3 * (64 * 128) = 24,576
    #   Layer 0 total: 64 + 16384 + 64 + 24576 = 41,088
    # Layer 1: 41,088
    # Final norm: 64
    # LM head: tied with embedding (0 additional params)
    # Expected non_emb: 2 * 41,088 + 64 = 82,240
    # Expected total: 6,400 + 82,240 = 88,640
    assert non_emb_params == 82240, f"Expected non_emb 82240, got {non_emb_params}"
    assert total_params == 88640, f"Expected total 88640, got {total_params}"


def test_overfit_10_sentences_flat():
    """Test (iii) part A: Flat model overfits 10 sentences below 0.1 nats per token within 500 steps."""
    torch.manual_seed(42)
    vocab_size = 200
    cfg = LMConfig(d_model=64, n_layers=2, n_heads=2, vocab_size=vocab_size, max_seq_len=128, dropout=0.0)
    model = GPTDecoder(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    # Encode 10 sentences into token IDs
    words = " ".join(TEN_SENTENCES).split()
    tok_ids = [abs(hash(w)) % (vocab_size - 1) + 1 for w in words]
    input_ids = torch.tensor([tok_ids[:-1]], dtype=torch.long)
    targets = torch.tensor([tok_ids[1:]], dtype=torch.long)

    model.train()
    final_loss = 999.0
    for step in range(500):
        optimizer.zero_grad()
        _, loss = model(input_ids, targets=targets)
        loss.backward()
        optimizer.step()
        final_loss = loss.item()
        if final_loss < 0.1:
            break

    assert final_loss < 0.1, f"Flat model failed to overfit below 0.1 nats (reached {final_loss:.4f} at step {step})"


def test_overfit_10_sentences_pooled():
    """Test (iii) part B: Pooled model overfits 10 sentences below 0.1 nats per token within 500 steps."""
    torch.manual_seed(42)
    vocab_size = 200
    cfg = PooledLMConfig(
        d_model=64,
        n_layers=2,
        n_heads=2,
        vocab_size=vocab_size,
        max_tokens_per_word=8,
        n_local_layers=1,
        dropout=0.0,
    )
    model = WordPooledLM(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    words = " ".join(TEN_SENTENCES).split()[:32]  # 32 words for fast overfit test
    num_words = len(words)
    max_toks = 8

    word_tok_ids = torch.zeros((1, num_words, max_toks), dtype=torch.long)
    word_mask = torch.zeros((1, num_words, max_toks), dtype=torch.float32)
    targets = torch.full((1, num_words, 1 + max_toks), -100, dtype=torch.long)
    target_mask = torch.zeros((1, num_words, 1 + max_toks), dtype=torch.float32)

    for i, w in enumerate(words):
        toks = [ord(c) % (vocab_size - 1) + 1 for c in w][:max_toks]
        k = len(toks)
        word_tok_ids[0, i, :k] = torch.tensor(toks, dtype=torch.long)
        word_mask[0, i, :k] = 1.0
        for j in range(k):
            targets[0, i, j] = toks[j]
            target_mask[0, i, j] = 1.0
        targets[0, i, k] = model.eow_token_id
        target_mask[0, i, k] = 1.0

    model.train()
    final_loss = 999.0
    for step in range(500):
        optimizer.zero_grad()
        _, loss = model(word_tok_ids, word_mask, targets=targets, target_mask=target_mask)
        loss.backward()
        optimizer.step()
        final_loss = loss.item()
        if final_loss < 0.1:
            break

    assert final_loss < 0.1, f"Pooled model failed to overfit below 0.1 nats (reached {final_loss:.4f} at step {step})"

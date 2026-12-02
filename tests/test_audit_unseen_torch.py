"""Audit tests for in-context unseen-word scoring with real (tiny, untrained) models.

Needs torch; skipped where torch isn't installed (run on EZMO).
Checks that the per-word costs add up exactly to what the model's own forward
pass gives for the same tokens, for both a flat and a pooled model.
"""

import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.model import GPTDecoder, LMConfig  # noqa: E402
from lm.pooled import PooledLMConfig, WordPooledLM  # noqa: E402
from lm.unseen_scoring import score_unseen_in_context  # noqa: E402

from test_audit_unseen_scoring import VOCAB, fake_encode  # noqa: E402

WINDOWS = [["abc", "de", "fgh", "ij", "abc"], ["ij", "abc", "de"]]
ALL_WORDS = {w for win in WINDOWS for w in win}
LN2 = math.log(2.0)


def _flat_model():
    torch.manual_seed(0)
    cfg = LMConfig(d_model=32, n_layers=1, n_heads=2, vocab_size=len(VOCAB), max_seq_len=64)
    return GPTDecoder(cfg).eval()


def _pooled_model():
    torch.manual_seed(0)
    cfg = PooledLMConfig(d_model=32, n_layers=1, n_heads=2, vocab_size=len(VOCAB), max_tokens_per_word=8)
    return WordPooledLM(cfg).eval()


def test_flat_word_costs_sum_to_window_nll_after_first_word():
    model = _flat_model()
    occ = score_unseen_in_context(model, "flat", fake_encode, WINDOWS, ALL_WORDS, torch.device("cpu"))
    assert occ["skipped"] == {"no_span": 0, "truncated": 0, "too_many_tokens": 0, "empty_encoding": 0}
    for wi, win in enumerate(WINDOWS):
        toks = fake_encode(" ".join(win))
        first_word_len = len(fake_encode(win[0]))
        with torch.no_grad():
            logits, _ = model(torch.tensor([toks[:-1]]))
        logp = F.log_softmax(logits[0], dim=-1)
        expected = -sum(logp[p - 1, toks[p]].item() for p in range(first_word_len, len(toks))) / LN2
        got = sum(b for o, b in occ["bits"].items() if o.startswith(f"{wi}:"))
        assert abs(got - expected) < 1e-4


def test_pooled_word_costs_match_model_loss():
    model = _pooled_model()
    eow = len(VOCAB)
    occ = score_unseen_in_context(
        model, "pooled", fake_encode, WINDOWS, ALL_WORDS, torch.device("cpu"), eow_token_id=eow
    )
    win = WINDOWS[0]
    n, k = len(win), 8
    ids = torch.zeros((1, n, k), dtype=torch.long)
    mask = torch.zeros((1, n, k))
    tgt = torch.full((1, n, k + 1), -100, dtype=torch.long)
    tmask = torch.zeros((1, n, k + 1))
    for j, w in enumerate(win):
        t = fake_encode(w)
        ids[0, j, : len(t)] = torch.tensor(t)
        mask[0, j, : len(t)] = 1
        if j >= 1:  # position 0 is never scored
            tgt[0, j, : len(t)] = torch.tensor(t)
            tgt[0, j, len(t)] = eow
            tmask[0, j, : len(t) + 1] = 1
    with torch.no_grad():
        logits, _ = model(ids, mask)
    flat = logits.view(-1, logits.size(-1))[tmask.view(-1).bool()]
    expected = F.cross_entropy(flat, tgt.view(-1)[tmask.view(-1).bool()], reduction="sum").item() / LN2
    got = sum(b for o, b in occ["bits"].items() if o.startswith("0:"))
    assert abs(got - expected) < 1e-4


def test_flat_and_pooled_score_the_same_occurrences():
    flat = score_unseen_in_context(_flat_model(), "flat", fake_encode, WINDOWS, ALL_WORDS, torch.device("cpu"))
    pooled = score_unseen_in_context(
        _pooled_model(), "pooled", fake_encode, WINDOWS, ALL_WORDS, torch.device("cpu"), eow_token_id=len(VOCAB)
    )
    assert set(flat["bits"]) == set(pooled["bits"])
    assert all(not o.endswith(":0") for o in flat["bits"])


def test_pooled_skips_words_longer_than_max_tokens_instead_of_truncating():
    model = _pooled_model()
    windows = [["ab", "abcdefghij", "cd"]]  # 10 tokens > 8
    occ = score_unseen_in_context(
        model, "pooled", fake_encode, windows, {"abcdefghij", "cd"}, torch.device("cpu"), eow_token_id=len(VOCAB)
    )
    assert occ["skipped"]["too_many_tokens"] == 1
    assert set(occ["bits"]) == {"0:2"}

"""Audit tests for unseen-word scoring helpers (no torch needed).

The fake tokenizer behaves like the project's byte-level BPE with
add_prefix_space=False: a space is merged into the next word's first piece.
"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.unseen_scoring import (
    candidate_occurrences,
    compare_arms,
    occurrence_id,
    summarize_occurrences,
    word_token_span,
)

ALPHABET = "abcdefghij"
VOCAB = {"<pad>": 0}
for _c in ALPHABET:
    VOCAB[_c] = len(VOCAB)
    VOCAB[" " + _c] = len(VOCAB)


def fake_encode(text):
    toks, i = [], 0
    while i < len(text):
        if text[i] == " ":
            toks.append(VOCAB[" " + text[i + 1]])
            i += 2
        else:
            toks.append(VOCAB[text[i]])
            i += 1
    return toks


WINDOW = ["abc", "de", "fgh", "ij"]


def test_old_concatenation_drops_spaces_and_differs_from_training_encoding():
    """The bug in eval_unseen_types.py: per-word encode + concat != training encoding."""
    training_tokens = fake_encode(" ".join(WINDOW))
    concatenated = [t for w in WINDOW for t in fake_encode(w)]
    assert concatenated != training_tokens
    assert len(concatenated) == len(training_tokens)  # same length, different (space-less) pieces


def test_isolated_word_encoding_differs_from_in_context_encoding():
    """The bug in eval_lm.evaluate_unseen_words_bpw: the word alone has no space piece."""
    full = fake_encode(" ".join(WINDOW))
    s, e = word_token_span(fake_encode, WINDOW, 2, full)
    assert full[s:e] != fake_encode(WINDOW[2])
    assert full[s] == VOCAB[" f"]


def test_spans_cover_the_window_exactly_and_include_leading_space():
    full = fake_encode(" ".join(WINDOW))
    spans = [word_token_span(fake_encode, WINDOW, i, full) for i in range(len(WINDOW))]
    assert spans[0] == (0, 3)
    assert spans[1] == (3, 5)  # " d", "e"
    # Spans tile the token sequence with no gaps or overlaps.
    for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
        assert e1 == s2
    assert spans[-1][1] == len(full)


def test_span_is_none_when_prefix_property_fails():
    def weird_encode(text):  # tokenization of a prefix is not a prefix of the whole
        return [len(text)]

    full = weird_encode(" ".join(WINDOW))
    assert word_token_span(weird_encode, WINDOW, 1, full) is None


def test_candidate_occurrences_skip_position_zero():
    windows = [["xx", "yy", "xx"], ["yy", "xx"]]
    occ = candidate_occurrences(windows, {"xx"})
    assert occ == [(0, 2), (1, 1)]  # (0, 0) excluded: a flat model can't score it


def test_compare_arms_uses_only_common_occurrences():
    a = {occurrence_id(0, 1): 10.0, occurrence_id(0, 2): 30.0}
    b = {occurrence_id(0, 1): 20.0}  # arm b skipped (0, 2), e.g. >8 tokens
    res = compare_arms({"a": a, "b": b})
    assert res["n_common"] == 1
    assert res["arms"]["a"]["bpw_common"] == 10.0
    assert res["arms"]["b"]["bpw_common"] == 20.0
    # The naive per-arm means would be 20.0 vs 20.0 here, hiding the difference.
    assert summarize_occurrences(a)["unseen_bpw"] == 20.0

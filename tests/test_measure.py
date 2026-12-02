"""Tests for redundancy measurement models."""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from measure import CharNGramModel


def test_char_ngram_unigram():
    text = "aaaaabbbbb"
    model = CharNGramModel(n=1, k=0.01)
    model.fit(text)
    # P(a) approx 0.5, so -log2(0.5) is approx 1.0 bit
    bpc = model.bits_per_character("ababab")
    assert 0.95 <= bpc <= 1.05


def test_char_ngram_higher_order():
    train = "كتب الطالب الدرس وقرأ الطالب الكتاب"
    test = "كتب الطالب الكتاب"
    m1 = CharNGramModel(n=1)
    m1.fit(train)
    bpc1 = m1.bits_per_character(test)

    m3 = CharNGramModel(n=3)
    m3.fit(train)
    bpc3 = m3.bits_per_character(test)

    # 3-gram model should have lower entropy (bits per char) than unigram on matching context
    assert bpc3 < bpc1

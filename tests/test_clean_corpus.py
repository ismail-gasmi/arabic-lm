"""Tests for Arabic corpus cleaning and normalization."""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from clean_corpus import clean_arabic_text


def test_clean_arabic_removes_html_and_urls():
    raw = "<p>قال المعلم: مرحباً بكم في https://example.com/arabic</p>"
    cleaned = clean_arabic_text(raw)
    assert "<p>" not in cleaned
    assert "http" not in cleaned
    assert "قال المعلم: مرحباً بكم في" == cleaned


def test_clean_arabic_preserves_harakat():
    vocalized = "كَتَبَ الطَّالِبُ الدَّرْسَ بِعِنَايَةٍ."
    cleaned = clean_arabic_text(vocalized)
    assert cleaned == vocalized
    # Check that fatḥa, shadda, kasra, tanwin remain
    assert "َ" in cleaned
    assert "ّ" in cleaned
    assert "ٍ" in cleaned


def test_clean_arabic_removes_tatweel():
    with_tatweel = "كـــــتـــــاب"
    cleaned = clean_arabic_text(with_tatweel)
    assert cleaned == "كتاب"


def test_clean_arabic_preserves_punctuation():
    text = "هل كتبت الدرس؟ نعم، كتبته!"
    cleaned = clean_arabic_text(text)
    assert "؟" in cleaned
    assert "،" in cleaned
    assert "!" in cleaned

"""
Tests for load_corpus_words_v2 (Task 10 E0).
Verifies:
  1. Punctuation marks become their own words instead of gluing to words.
  2. Legacy load_corpus_words remains untouched.
  3. Max words limit is strictly respected.
  4. Both Arabic and Western punctuation delimiters are handled.
"""

from pathlib import Path
import sys
import tempfile
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.data import load_corpus_words, load_corpus_words_v2


def test_punctuation_isolated_as_separate_words():
    content = "أنشأ المركز في ، وزارة الصناعة. «علي الجائفي»، ولفترة غير محددة؟"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as f:
        f.write(content)
        temp_path = f.name

    try:
        # v2 loader
        words_v2 = load_corpus_words_v2(temp_path)
        assert "." in words_v2
        assert "الصناعة" in words_v2
        assert "الصناعة." not in words_v2
        assert "«" in words_v2
        assert "»" in words_v2
        assert "،" in words_v2
        assert "؟" in words_v2

        # Expected full sequence
        expected = [
            "أنشأ", "المركز", "في", "،", "وزارة", "الصناعة", ".",
            "«", "علي", "الجائفي", "»", "،", "ولفترة", "غير", "محددة", "؟"
        ]
        assert words_v2 == expected

        # v1 legacy loader keeps glued punctuation
        words_v1 = load_corpus_words(temp_path)
        assert "الصناعة." in words_v1
        assert "«علي" in words_v1
        assert "الجائفي»،" in words_v1
    finally:
        Path(temp_path).unlink(missing_ok=True)


def test_max_words_respected():
    content = "كلمة اولى، كلمة ثانية. كلمة ثالثة؟"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as f:
        f.write(content)
        temp_path = f.name

    try:
        words = load_corpus_words_v2(temp_path, max_words=3)
        assert len(words) == 3
        assert words == ["كلمة", "اولى", "،"]
    finally:
        Path(temp_path).unlink(missing_ok=True)

"""Unit tests for sentence-aware windowing (Task 11 B0).

Tests:
1. Sentence splitting at . ؟ ! and line breaks.
2. Window packing up to window_size words.
3. No window crossing line breaks (article boundaries).
4. Oversized sentence (> window_size) chunking.
5. Exact word identity matching load_corpus_words_v2.
"""

from pathlib import Path
import sys
import tempfile
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.data import build_sentence_aware_windows, load_corpus_words_v2, load_sentence_aware_windows


def test_sentence_aware_windows_basic():
    text = (
        "هذه الجملة الأولى. وهذه الجملة الثانية! وهل هذه الثالثة؟ نعم بالتأكيد.\n"
        "السطر الثاني جملة جديدة تماما."
    )
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as f:
        f.write(text)
        temp_path = f.name

    try:
        windows, total_words = build_sentence_aware_windows(temp_path, window_size=128)
        assert len(windows) == 2  # One per line because each line fits in 128 words
        assert total_words == 21
        assert windows[0] == [
            "هذه", "الجملة", "الأولى", ".",
            "وهذه", "الجملة", "الثانية", "!",
            "وهل", "هذه", "الثالثة", "؟",
            "نعم", "بالتأكيد", "."
        ]
        assert windows[1] == ["السطر", "الثاني", "جملة", "جديدة", "تماما", "."]

        # Verify word-level consistency
        v2_words = load_corpus_words_v2(temp_path)
        flat_words = [w for win in windows for w in win]
        assert v2_words == flat_words
    finally:
        Path(temp_path).unlink(missing_ok=True)


def test_sentence_aware_windows_packing():
    # Construct a file where sentences must be packed into multiple windows per line
    # Sentences of 4 words each
    line1 = " ".join([f"كلمة{i} أخرى هنا." for i in range(40)])  # 40 * 4 = 160 words
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as f:
        f.write(line1)
        temp_path = f.name

    try:
        windows, total_words = build_sentence_aware_windows(temp_path, window_size=10)
        # Window size 10: sentences are 4 words each.
        # Win 0: sent0 + sent1 = 8 words (next sent would make 12 > 10, so win 0 has 8 words)
        # Each window has 8 words (2 sentences)
        for win in windows:
            assert len(win) <= 10
            assert len(win) > 0
        assert total_words == 160
        flat_words = [w for win in windows for w in win]
        assert len(flat_words) == 160
    finally:
        Path(temp_path).unlink(missing_ok=True)


def test_sentence_aware_windows_oversized_sentence():
    # A single sentence with no punctuation of 25 words with window_size=10
    line = " ".join([f"كلمة{i}" for i in range(25)])
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as f:
        f.write(line)
        temp_path = f.name

    try:
        windows, total_words = build_sentence_aware_windows(temp_path, window_size=10)
        assert total_words == 25
        assert len(windows) == 3
        assert len(windows[0]) == 10
        assert len(windows[1]) == 10
        assert len(windows[2]) == 5
    finally:
        Path(temp_path).unlink(missing_ok=True)


def test_sentence_aware_windows_max_words():
    line = "هذه جملة تجريبية. وهذه جملة أخرى طويلة جدا."
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as f:
        f.write(line)
        temp_path = f.name

    try:
        windows, total_words = build_sentence_aware_windows(temp_path, max_words=5, window_size=128)
        assert total_words == 5
        flat_words = [w for win in windows for w in win]
        assert len(flat_words) == 5
        v2_words = load_corpus_words_v2(temp_path, max_words=5)
        assert flat_words == v2_words
    finally:
        Path(temp_path).unlink(missing_ok=True)

"""Tests for root extraction accuracy evaluation against QAC."""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eval_roots import root_matches


def test_root_matches_exact():
    """Verify exact root matching ignoring dots."""
    assert root_matches("ك.ت.ب", "كتب")
    assert root_matches("ر.ح.م", "رحم")
    assert root_matches("د.ح.ر.ج", "دحرج")
    assert not root_matches("ك.ت.ب", "كسب")


def test_root_matches_weak_wildcard():
    """Verify '#' in CAMeL roots matches weak letters and hamza variants."""
    # Waw
    assert root_matches("س.م.#", "سمو")
    assert root_matches("ق.#.ل", "قول")
    assert root_matches("#.ص.ل", "وصل")

    # Yaa / Alif Maqsura
    assert root_matches("ب.ن.#", "بني")
    assert root_matches("ب.ن.#", "بنى")
    assert root_matches("ه.#.ن", "هين")

    # Hamza variants
    assert root_matches("#.ل.ه", "اله")
    assert root_matches("#.م.ر", "أمر")
    assert root_matches("س.#.ل", "سأل")
    assert root_matches("ق.ر.#", "قرأ")

    # Negative: non-weak consonant mismatch
    assert not root_matches("س.م.#", "سمك")
    assert not root_matches("#.ت.ب", "كتب")


def test_root_matches_empty_or_none():
    """Verify graceful handling of None and empty strings."""
    assert not root_matches(None, "كتب")
    assert not root_matches("ك.ت.ب", None)
    assert not root_matches("", "")

"""Tests for roots census logic."""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from morph import get_roots_and_patterns


def test_morph_extracts_known_roots():
    roots, patterns = get_roots_and_patterns("استعمال")
    assert "ع.م.ل" in roots
    assert any("1" in p for p in patterns)

    roots2, patterns2 = get_roots_and_patterns("كاتب")
    assert "ك.ت.ب" in roots2

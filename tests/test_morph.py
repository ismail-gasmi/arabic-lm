"""Tests for morphological analysis wrapper using CAMeL Tools."""

import sys
from pathlib import Path

# Ensure src is on sys.path
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from morph import (
    analyses_compatible_with_diacritics,
    analyze_word,
    get_roots_and_patterns,
    summarize_analyses,
)


def test_analyze_ktb():
    """Verify that analyzing 'كتب' returns expected root and patterns."""
    word = "كتب"
    analyses = analyze_word(word)
    assert len(analyses) > 0, f"Expected analyses for {word}, got empty list"

    roots, patterns = get_roots_and_patterns(word)
    assert "ك.ت.ب" in roots, f"Expected 'ك.ت.ب' in roots, got {roots}"
    assert any("1" in p for p in patterns), f"Expected pattern templates, got {patterns}"


def test_summarize_ktb():
    summary = summarize_analyses("كتب")
    assert "ك.ت.ب" in summary
    assert "Analyses for 'كتب':" in summary


def test_diacritic_filtering_kataba_and_kutub():
    """Verify analyses_compatible_with_diacritics filters كَتَبَ to verb and كُتُب to noun."""
    all_analyses = analyze_word("كتب")
    assert len(all_analyses) == 8

    # 1. كَتَبَ: verb only
    kataba_analyses = analyses_compatible_with_diacritics("كَتَبَ", all_analyses)
    assert len(kataba_analyses) == 1
    assert kataba_analyses[0]["pos"] == "verb"
    assert kataba_analyses[0]["diac"] == "كَتَبَ"

    # 2. كُتُب: noun only (plural forms)
    kutub_analyses = analyses_compatible_with_diacritics("كُتُب", all_analyses)
    assert len(kutub_analyses) >= 1
    assert all(a["pos"] == "noun" for a in kutub_analyses)

    # 3. Unvowelled كتب: retains all analyses
    unvowelled = analyses_compatible_with_diacritics("كتب", all_analyses)
    assert len(unvowelled) == len(all_analyses)


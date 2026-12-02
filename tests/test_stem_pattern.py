"""Tests for stem pattern extraction from CAMeL Tools analyses."""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camel_tools.morphology.analyzer import Analyzer
from camel_tools.morphology.database import MorphologyDB
from stem_pattern import extract_stem_pattern, extract_unvowelled_stem_pattern


def get_analyzer():
    db = MorphologyDB.builtin_db()
    return Analyzer(db)


def test_katib_stem_pattern():
    """Verify كَاتِب produces 1ا2ِ3 with no clitics."""
    analyzer = get_analyzer()
    analyses = analyzer.analyze("كَاتِب")
    assert analyses, "Analysis failed for كَاتِب"
    root, pattern, proclitics, enclitic = extract_stem_pattern(analyses[0])

    assert root == "ك.ت.ب"
    assert pattern in ("1ا2ِ3", "1َا2ِ3")
    assert proclitics == []
    assert enclitic is None


def test_maktub_stem_pattern():
    """Verify مَكْتُوب produces مَ1ْ2ُو3 with no clitics."""
    analyzer = get_analyzer()
    analyses = analyzer.analyze("مَكْتُوب")
    assert analyses, "Analysis failed for مَكْتُوب"
    root, pattern, proclitics, enclitic = extract_stem_pattern(analyses[0])

    assert root == "ك.ت.ب"
    assert pattern in ("مَ1ْ2ُو3", "مَ12ُو3")
    assert proclitics == []
    assert enclitic is None


def test_istamala_stem_pattern():
    """Verify اِسْتَعْمَلَ produces اِسْتَ1ْ2َ3 (or CAMeL past verb equivalent)."""
    analyzer = get_analyzer()
    analyses = analyzer.analyze("اِسْتَعْمَلَ")
    assert analyses, "Analysis failed for اِسْتَعْمَلَ"
    root, pattern, proclitics, enclitic = extract_stem_pattern(analyses[0])

    assert root == "ع.م.ل"
    assert "1" in pattern and "2" in pattern and "3" in pattern
    assert pattern.startswith("اِسْتَ") or pattern.startswith("ٱِسْتَ")
    assert proclitics == []
    assert enclitic is None


def test_wa_bi_al_kitabi_stem_pattern():
    """Verify وَبِالكِتَابِ produces proclitics ['وَ', 'بِ', 'ال'] and pattern 1ِ2ا3."""
    analyzer = get_analyzer()
    # Choose analysis matching noun book with proclitics
    analyses = [a for a in analyzer.analyze("وَبِالكِتَابِ") if a.get("stemgloss") == "book"]
    assert analyses, "Analysis failed for وَبِالكِتَابِ (book)"
    root, pattern, proclitics, enclitic = extract_stem_pattern(analyses[0])

    assert root == "ك.ت.ب"
    assert proclitics == ["وَ", "بِ", "ال"]
    assert pattern in ("1ِ2ا3", "1ِ2َا3")
    assert enclitic is None


def test_unvowelled_stem_pattern():
    """Verify unvowelled stem pattern stripping."""
    analyzer = get_analyzer()
    analyses = [a for a in analyzer.analyze("وَبِالكِتَابِ") if a.get("stemgloss") == "book"]
    root, unv_pattern, proclitics, enclitic = extract_unvowelled_stem_pattern(analyses[0])

    assert root == "ك.ت.ب"
    assert unv_pattern == "12ا3"
    assert proclitics == ["وَ", "بِ", "ال"]

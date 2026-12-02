"""Unit tests for stem pattern census logic."""

from collections import Counter
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from census_stem_patterns import compute_coverage, classify_analysis


def test_compute_coverage():
    # 100 items: item 'a' count 80, item 'b' count 10, item 'c' count 9, item 'd' count 1
    cnt = Counter({"a": 80, "b": 10, "c": 9, "d": 1})
    assert compute_coverage(cnt, 50.0) == 1   # 'a' has 80% >= 50%
    assert compute_coverage(cnt, 80.0) == 1   # 'a' has 80% >= 80%
    assert compute_coverage(cnt, 90.0) == 2   # 'a'+'b' has 90% >= 90%
    assert compute_coverage(cnt, 99.0) == 3   # 'a'+'b'+'c' has 99% >= 99%
    assert compute_coverage(cnt, 100.0) == 4  # all items


def test_classify_analysis_real_root():
    analysis = {
        "root": "ك.ت.ب",
        "pattern": "1َ2َ3َ",
        "pos": "verb",
        "bwtok": "kataba",
        "enc0": "0",
    }
    cat, r, stem_pat, unv_pat, prc, enc = classify_analysis(analysis)
    assert cat == "real_root"
    assert r == "ك.ت.ب"
    assert stem_pat == "1َ2َ3"
    assert unv_pat == "123"


def test_classify_analysis_ntws():
    analysis = {
        "root": "NTWS",
        "pattern": "NTWS",
        "pos": "noun",
        "bwtok": "kambyuwtir",
    }
    cat, r, stem_pat, unv_pat, prc, enc = classify_analysis(analysis)
    assert cat == "NTWS"
    assert r is None


def test_classify_analysis_particle():
    analysis = {
        "root": "ف.#",
        "pattern": "1ِي",
        "pos": "prep",
        "bwtok": "fiy",
    }
    cat, r, stem_pat, unv_pat, prc, enc = classify_analysis(analysis)
    assert cat == "particle_pseudo_root"


def test_classify_analysis_no_analysis():
    cat, r, stem_pat, unv_pat, prc, enc = classify_analysis(None)
    assert cat == "no_analysis"

"""Tests for linguistic strip transforms."""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from transforms import (
    remove_marks,
    shadda_to_double,
    double_to_shadda,
    dotless,
    merge_dal_ra,
    edge_dots_only,
    evaluate_h1_round_trip,
)


def test_remove_marks():
    text = "كَتَبَ الطَّالِبُ عِلْمًا نَافِعًا"
    stripped = remove_marks(text)
    assert stripped == "كتب الطالب علما نافعا"
    assert "َ" not in stripped
    assert "ّ" not in stripped
    assert "ً" not in stripped


def test_shadda_to_double_and_contract():
    # Word with shadda on lam: السلّة (root s-l-l)
    original = "السلّة"
    doubled = shadda_to_double(original)
    assert doubled == "السللة"

    contracted = double_to_shadda(doubled)
    assert contracted == original

    # Word with shadda on seen: السّلم
    s_original = "السّلم"
    s_doubled = shadda_to_double(s_original)
    assert s_doubled == "السسلم"
    assert double_to_shadda(s_doubled) == s_original


def test_dotless():
    # Test collapse of Baa/Taa/Thaa/Noon/Yaa in medial vs final
    text = "بيت"
    # ب (initial) -> ب, ي (medial) -> ب, ت (final) -> ب
    assert dotless(text) == "ببب"

    # Test Jeem / Haa / Khaa -> Haa
    assert dotless("جحخ") == "ححح"

    # Test Dal / Dhal -> Dal
    assert dotless("دذ") == "دد"

    # Test Raa / Zaay -> Raa
    assert dotless("رز") == "رر"

    # Test Seen / Sheen -> Seen
    assert dotless("سش") == "سس"

    # Test Taa Marbuta -> Haa, and medial yaa/noon -> baa tooth
    # مدينة -> م (initial) + د (medial) + ي (medial tooth -> ب) + ن (medial tooth -> ب) + ة (final -> ه)
    assert dotless("مدينة") == "مدببه"

    # Test final yaa -> ى
    assert dotless("في") == "فى"
    assert dotless("علي") == "على"


def test_merge_dal_ra():
    text = "دار"
    assert merge_dal_ra(text) == "داد"

    text2 = "زرع"
    assert merge_dal_ra(text2) == "ذدع"


def test_edge_dots_only():
    # Short words (<= 2 letters) stay intact
    assert edge_dots_only("في") == "في"
    assert edge_dots_only("من") == "من"

    # 3-letter word: first and last kept, middle transformed to dotless
    # "كتب": ك (edge, kept), ت (middle, dotless -> ب), ب (edge, kept)
    assert edge_dots_only("كتب") == "كبب"

    # 4-letter word: "مدينة"
    # م (first edge kept), ة (last edge kept). Interior: د, ي, ن
    res = edge_dots_only("مدينة")
    assert res.startswith("م")
    assert res.endswith("ة")


def test_h1_round_trip_basic():
    words = ["السلّة", "علّم", "قدّم", "كتّاب"]
    total, passed, pct = evaluate_h1_round_trip(words)
    assert total == 4
    assert passed == 4
    assert pct == 100.0

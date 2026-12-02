"""
Unit tests for Step A3 Item 5:
1. Inna wa akhawatuha (accusative ism inna)
2. Verbal mood tools (subjunctive nasb & jussive jazm on imperfect verbs)
3. Demonstrative badal (هذا الكتاب -> soft link)
"""

import sys
from pathlib import Path
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.segmenter import StructureSegmenter


@pytest.fixture(scope="module")
def segmenter():
    return StructureSegmenter()


def test_inna_wa_akhawatuha_overt_noun(segmenter):
    """Test overt noun following inna is marked accusative (mansub)."""
    # إِنَّ الحَقَّ مُنْتَصِرٌ
    words_data = [
        {"surface": "إن", "analyses": [{"pos": "part", "prc0": "0", "enc0": "0"}]},
        {"surface": "الحق", "analyses": [{"pos": "noun", "prc0": "Al_det", "enc0": "0", "stt": "def"}]},
        {"surface": "منتصر", "analyses": [{"pos": "noun", "prc0": "0", "enc0": "0", "stt": "indef"}]},
    ]
    res = segmenter.segment_sentence(words_data)
    words = res["words"]
    links = res["links"]

    # Word 1 (الحق) should be decided as accusative (acc)
    assert words[1]["decided_case"] == "acc"
    assert "nasikh_inna" in words[1]["rule_ids"]
    assert words[1]["governor"] == 0

    # Link from إن to الحق
    inna_links = [l for l in links if l.get("relation") == "ism_inna"]
    assert len(inna_links) == 1
    assert inna_links[0]["governor"] == 0
    assert inna_links[0]["dependent"] == 1


def test_verbal_mood_subjunctive_and_jussive(segmenter):
    """Test subjunctive (nasb) and jussive (jazm) on imperfect verbs."""
    # أَنْ يَقْرَأَ
    words_data = [
        {"surface": "أن", "analyses": [{"pos": "conj_sub", "prc0": "0", "enc0": "0"}]},
        {"surface": "يقرأ", "analyses": [{"pos": "verb", "asp": "i", "prc0": "0", "enc0": "0"}]},
    ]
    res = segmenter.segment_sentence(words_data)
    words = res["words"]
    assert words[1]["decided_mood"] == "sub"
    assert "nasb_an" in words[1]["rule_ids"]

    # لَمْ يَفْشَلْ
    words_data2 = [
        {"surface": "لم", "analyses": [{"pos": "part", "prc0": "0", "enc0": "0"}]},
        {"surface": "يفشل", "analyses": [{"pos": "verb", "asp": "i", "prc0": "0", "enc0": "0"}]},
    ]
    res2 = segmenter.segment_sentence(words_data2)
    words2 = res2["words"]
    assert words2[1]["decided_mood"] == "jus"
    assert "jazm_lam" in words2[1]["rule_ids"]

    # لَنْ يَنْجَحَ
    words_data3 = [
        {"surface": "لن", "analyses": [{"pos": "part", "prc0": "0", "enc0": "0"}]},
        {"surface": "ينجح", "analyses": [{"pos": "verb", "asp": "i", "prc0": "0", "enc0": "0"}]},
    ]
    res3 = segmenter.segment_sentence(words_data33 := words_data3)
    words3 = res3["words"]
    assert words3[1]["decided_mood"] == "sub"
    assert "nasb_lan" in words3[1]["rule_ids"]


def test_demonstrative_badal_soft_link(segmenter):
    """Test demonstrative badal (هذا الكتاب) emits a soft link."""
    # هَذَا الكِتَابُ
    words_data = [
        {"surface": "هذا", "analyses": [{"pos": "pron", "prc0": "0", "enc0": "0"}]},
        {"surface": "الكتاب", "analyses": [{"pos": "noun", "prc0": "Al_det", "enc0": "0", "stt": "def"}]},
    ]
    res = segmenter.segment_sentence(words_data)
    links = res["links"]
    badal_links = [l for l in links if l.get("relation") == "badal"]
    assert len(badal_links) == 1
    assert badal_links[0]["governor"] == 0
    assert badal_links[0]["dependent"] == 1
    assert badal_links[0]["soft"] is True
    assert badal_links[0]["rule_id"] == "badal_demonstrative"

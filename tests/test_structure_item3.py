"""Unit tests for Task 11 Step A3 Item 3:
- Coordination (عطف) inside decided segment.
- Case copying after و / أو / ثم / ف when definiteness matches.
- Prevention of case copying when followed by verb or mismatched definiteness.
"""

import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import pytest
from structure.segmenter import StructureSegmenter


@pytest.fixture
def segmenter():
    return StructureSegmenter()


def test_coordination_inside_jar_standalone_waw(segmenter):
    # 'في المدرسة و الجامعة' (in the school and the university)
    words = [
        {"surface": "في", "analyses": [{"pos": "prep", "enc0": "0"}]},
        {"surface": "المدرسة", "analyses": [{"pos": "noun", "stt": "def", "prc0": "Al_det", "enc0": "0"}]},
        {"surface": "و", "analyses": [{"pos": "conj"}]},
        {"surface": "الجامعة", "analyses": [{"pos": "noun", "stt": "def", "prc0": "Al_det", "enc0": "0"}]},
    ]
    res = segmenter.segment_sentence(words)
    # Head noun is majrur; conjoined noun receives atf soft link (below 90% accuracy threshold on unvocalized CAMeL)
    assert res["words"][1]["decided_case"] == "gen"
    atf_links = [l for l in res["links"] if l.get("relation") == "atf"]
    assert len(atf_links) == 1
    assert atf_links[0]["governor"] == 1
    assert atf_links[0]["dependent"] == 3
    assert atf_links[0]["soft"] is True
    assert atf_links[0]["rule_id"] == "rabt_waw"


def test_coordination_inside_jar_attached_waw(segmenter):
    # 'في المدرسة والجامعة' (attached conjunction)
    words = [
        {"surface": "في", "analyses": [{"pos": "prep", "enc0": "0"}]},
        {"surface": "المدرسة", "analyses": [{"pos": "noun", "stt": "def", "prc0": "Al_det", "enc0": "0"}]},
        {"surface": "والجامعة", "analyses": [{"pos": "noun", "stt": "def", "prc0": "Al_det", "prc2": "wa_conj", "enc0": "0"}]},
    ]
    res = segmenter.segment_sentence(words)
    assert res["words"][1]["decided_case"] == "gen"
    atf_links = [l for l in res["links"] if l.get("relation") == "atf"]
    assert len(atf_links) == 1
    assert atf_links[0]["governor"] == 1
    assert atf_links[0]["dependent"] == 2
    assert atf_links[0]["soft"] is True


def test_coordination_disjunction_aw(segmenter):
    # 'من كتاب أو مجلة' (from a book or magazine)
    words = [
        {"surface": "من", "analyses": [{"pos": "prep", "enc0": "0"}]},
        {"surface": "كتاب", "analyses": [{"pos": "noun", "stt": "indef", "prc0": "0", "enc0": "0"}]},
        {"surface": "أو", "analyses": [{"pos": "conj"}]},
        {"surface": "مجلة", "analyses": [{"pos": "noun", "stt": "indef", "prc0": "0", "enc0": "0"}]},
    ]
    res = segmenter.segment_sentence(words)
    assert res["words"][1]["decided_case"] == "gen"
    atf_links = [l for l in res["links"] if l.get("relation") == "atf"]
    assert len(atf_links) == 1
    assert atf_links[0]["rule_id"] == "rabt_aw"
    assert atf_links[0]["soft"] is True


def test_coordination_followed_by_verb_does_not_copy_case(segmenter):
    # 'في المدرسة و نجح الطالب' (in the school, and the student succeeded)
    words = [
        {"surface": "في", "analyses": [{"pos": "prep", "enc0": "0"}]},
        {"surface": "المدرسة", "analyses": [{"pos": "noun", "stt": "def", "prc0": "Al_det", "enc0": "0"}]},
        {"surface": "و", "analyses": [{"pos": "conj"}]},
        {"surface": "نجح", "analyses": [{"pos": "verb", "enc0": "0"}]},
        {"surface": "الطالب", "analyses": [{"pos": "noun", "stt": "def", "prc0": "Al_det", "enc0": "0"}]},
    ]
    res = segmenter.segment_sentence(words)
    assert res["words"][1]["decided_case"] == "gen"
    assert res["words"][3]["decided_case"] is None
    assert res["words"][4]["decided_case"] is None

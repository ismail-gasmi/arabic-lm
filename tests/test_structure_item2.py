"""Unit tests for Task 11 Step A3 Item 2:
- Idafa with indefinite second noun (رجل أعمال, طالب علم).
- Distinction between noun (annexation) and adjective (qualification).
- Soft link emission when confidence threshold is not met.
"""

import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import pytest
from structure.segmenter import StructureSegmenter


@pytest.fixture
def segmenter():
    return StructureSegmenter()


def test_indefinite_idafa_construct(segmenter):
    # 'رجل أعمال' (businessman)
    words = [
        {"surface": "رجل", "analyses": [{"pos": "noun", "stt": "cons", "prc0": "0", "enc0": "0"}]},
        {"surface": "أعمال", "analyses": [{"pos": "noun", "stt": "indef", "prc0": "0", "enc0": "0"}]},
    ]
    res = segmenter.segment_sentence(words)
    assert res["words"][1]["decided_case"] == "gen"
    assert "idafa_indef" in res["words"][1]["rule_ids"]
    assert len(res["segments"]) == 1
    assert res["segments"][0]["type"] == "idafa"


def test_indefinite_noun_plus_adjective_not_idafa(segmenter):
    # 'رجل كريم' (generous man) - 'كريم' is adjective, NOT an idafa construct!
    words = [
        {"surface": "رجل", "analyses": [{"pos": "noun", "stt": "cons", "prc0": "0", "enc0": "0"}]},
        {"surface": "كريم", "analyses": [{"pos": "adj", "stt": "indef", "prc0": "0", "enc0": "0"}]},
    ]
    res = segmenter.segment_sentence(words)
    # Must NOT decide case as genitive annexation!
    assert res["words"][1]["decided_case"] is None
    assert "idafa_indef" not in res["words"][1]["rule_ids"]


def test_soft_link_without_explicit_construct(segmenter):
    # Indefinite noun + noun where word 1 lacks explicit construct state analysis
    words = [
        {"surface": "سيارة", "analyses": [{"pos": "noun", "stt": "indef", "prc0": "0", "enc0": "0"}]},
        {"surface": "أجرة", "analyses": [{"pos": "noun", "stt": "indef", "prc0": "0", "enc0": "0"}]},
    ]
    res = segmenter.segment_sentence(words)
    # Lacking stt='cons', it does NOT decide case (keeps as soft candidate)
    assert res["words"][1]["decided_case"] is None
    soft_links = [l for l in res["links"] if l.get("soft")]
    assert len(soft_links) == 1
    assert soft_links[0]["relation"] == "candidate_idafa_indef"

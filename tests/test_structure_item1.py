"""Unit tests for Task 11 Step A3 Item 1:
- Proper nouns and pronouns are not construct heads by default.
- Trust analysis over surface for "starts with ال".
- Tighten clitic fallback.
"""

import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import pytest
from structure.segmenter import StructureSegmenter


@pytest.fixture
def segmenter():
    return StructureSegmenter()


def test_proper_noun_not_construct_head(segmenter):
    # 'جورج بوش' (George Bush) - proper noun in apposition, NOT an idafa construct
    words = [
        {"surface": "جورج", "analyses": [{"pos": "noun_prop", "stt": "def", "prc0": "0", "enc0": "0"}]},
        {"surface": "بوش", "analyses": [{"pos": "noun_prop", "stt": "def", "prc0": "0", "enc0": "0"}]},
    ]
    res = segmenter.segment_sentence(words)
    # Neither should have decided case from an annexation construct
    assert res["words"][1]["decided_case"] is None
    assert len(res["segments"]) == 0


def test_pronoun_not_construct_head(segmenter):
    # 'هو الطالب' (he is the student) - nominal sentence, NOT construct annexation
    words = [
        {"surface": "هو", "analyses": [{"pos": "pron", "stt": "def", "prc0": "0", "enc0": "0"}]},
        {"surface": "الطالب", "analyses": [{"pos": "noun", "stt": "def", "prc0": "Al_det", "enc0": "0"}]},
    ]
    res = segmenter.segment_sentence(words)
    assert res["words"][1]["decided_case"] is None
    assert len(res["segments"]) == 0


def test_trust_analysis_over_surface_for_al(segmenter):
    # 'التزام المريض' (patient adherence)
    # 'التزام' starts with letters 'ال', but morphological analysis indicates it is an un-prefixed masdar (prc0="0", stt="cons")
    words = [
        {"surface": "التزام", "analyses": [{"pos": "noun", "stt": "cons", "prc0": "0", "enc0": "0"}]},
        {"surface": "المريض", "analyses": [{"pos": "noun", "stt": "def", "prc0": "Al_det", "enc0": "0"}]},
    ]
    res = segmenter.segment_sentence(words)
    # Should successfully identify idafa construct despite surface 'التزام' starting with 'ال'!
    assert res["words"][1]["decided_case"] == "gen"
    assert "al_idafa_def" in res["words"][1]["rule_ids"]
    assert len(res["segments"]) == 1
    assert res["segments"][0]["type"] == "idafa"


def test_tightened_clitic_fallback(segmenter):
    # 'بيت كبير' (big house) - starts with 'ب', but is root consonant, not preposition 'بـ'!
    words = [
        {"surface": "بيت", "analyses": [{"pos": "noun", "stt": "indef", "prc0": "0", "prc1": "0", "enc0": "0"}]},
        {"surface": "كبير", "analyses": [{"pos": "adj", "stt": "indef", "prc0": "0", "prc1": "0", "enc0": "0"}]},
    ]
    res = segmenter.segment_sentence(words)
    assert res["words"][0]["decided_case"] is None
    assert "jar_bi" not in res["words"][0]["rule_ids"]

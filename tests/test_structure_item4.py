"""Unit tests for Task 11 Step A3 Item 4:
- Standalone agreement links without case (نعت links emitted everywhere).
- 'same case as X' soft links for structure in Part B.
- Verifying they do not pollute case coverage or case decisions.
"""

import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import pytest
from structure.segmenter import StructureSegmenter


@pytest.fixture
def segmenter():
    return StructureSegmenter()


def test_standalone_definite_naat(segmenter):
    # 'البيت الكبير' (the big house) - outside jar/zarf segments
    words = [
        {"surface": "البيت", "analyses": [{"pos": "noun", "stt": "def", "prc0": "Al_det", "enc0": "0"}]},
        {"surface": "الكبير", "analyses": [{"pos": "adj", "stt": "def", "prc0": "Al_det", "enc0": "0"}]},
    ]
    res = segmenter.segment_sentence(words)
    # Does NOT decide case (case is unknown: could be Nom/Acc)
    assert res["words"][1]["decided_case"] is None
    # Emits naat agreement link with same_case_as
    naat_links = [l for l in res["links"] if l.get("relation") == "naat"]
    assert len(naat_links) == 1
    assert naat_links[0]["governor"] == 0
    assert naat_links[0]["dependent"] == 1
    assert naat_links[0]["rule_id"] == "al_naat_def"
    assert naat_links[0]["same_case_as"] == 0
    assert naat_links[0]["soft"] is True


def test_standalone_indefinite_naat(segmenter):
    # 'كتاب مفيد' (a useful book)
    words = [
        {"surface": "كتاب", "analyses": [{"pos": "noun", "stt": "indef", "prc0": "0", "enc0": "0"}]},
        {"surface": "مفيد", "analyses": [{"pos": "adj", "stt": "indef", "prc0": "0", "enc0": "0"}]},
    ]
    res = segmenter.segment_sentence(words)
    assert res["words"][1]["decided_case"] is None
    naat_links = [l for l in res["links"] if l.get("relation") == "naat"]
    assert len(naat_links) == 1
    assert naat_links[0]["rule_id"] == "al_naat_indef"
    assert naat_links[0]["same_case_as"] == 0
    assert naat_links[0]["soft"] is True


def test_mismatched_definiteness_not_naat(segmenter):
    # 'البيت كبير' (the house is big - nominal sentence: mubtada + khabar)
    words = [
        {"surface": "البيت", "analyses": [{"pos": "noun", "stt": "def", "prc0": "Al_det", "enc0": "0"}]},
        {"surface": "كبير", "analyses": [{"pos": "adj", "stt": "indef", "prc0": "0", "enc0": "0"}]},
    ]
    res = segmenter.segment_sentence(words)
    naat_links = [l for l in res["links"] if l.get("relation") == "naat"]
    assert len(naat_links) == 0

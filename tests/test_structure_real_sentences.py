"""
Real-sentence regression tests for structure rules and segmenter.
Addresses the three issues identified in S2's qualitative output:
  1. Punctuation splitting and isolation (no punctuation in segments or receiving case).
  2. Fixed lexicalized particles (كذلك، كما، لذلك، إلخ) excluded from jar.
  3. Pronominal construct (noun + pronoun suffix) followed by agreeing adjective is na'at, not idafa.
"""

from pathlib import Path
import pytest
import sys

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.analyze import analyze_sentence, tokenize_sentence
from structure.segmenter import StructureSegmenter, LEXICALIZED_PARTICLES


@pytest.fixture(scope="module")
def segmenter():
    return StructureSegmenter()


def test_punctuation_split_and_no_case(segmenter):
    """Bug 1 regression: punctuation split cleanly off words and never assigned case."""
    text = "أنشأ المركز في ، وزارة الصناعة."
    tokens = tokenize_sentence(text)
    # Check that commas and periods are isolated tokens
    assert "،" in tokens
    assert "." in tokens
    assert "الصناعة" in tokens
    assert "الصناعة." not in tokens

    words_data = analyze_sentence(text)
    res = segmenter.segment_sentence(words_data)

    # Check that punctuation never gets a case
    for w in res["words"]:
        if w["surface"] in ("،", "."):
            assert w["decided_case"] is None, f"Punctuation {w['surface']} was assigned case!"
            assert len(w["rule_ids"]) == 0

    # Check that 'في ,' does NOT form a jar segment
    for s in res["segments"]:
        span_surfaces = [words_data[i]["surface"] for i in range(s["span"][0], s["span"][1] + 1)]
        assert "،" not in span_surfaces, f"Punctuation joined segment: {s}"


def test_lexicalized_particles_excluded_from_jar(segmenter):
    """Bug 2 regression: stop-list of lexicalized particles must not trigger jar."""
    test_particles = [
        "كذلك", "وكذلك", "كما", "وكما", "لذلك", "ولذلك", "لذا", "ولذا",
        "بذلك", "وبذلك", "لكن", "ولكن", "لأن", "ولأن", "بل", "كأن",
        "لماذا", "بما", "مما", "عما", "فيما"
    ]

    for p in test_particles:
        assert p in LEXICALIZED_PARTICLES, f"Particle {p} missing from LEXICALIZED_PARTICLES"
        words_data = [
            {
                "surface": p,
                "analyses": [{"pos": "conj", "prc0": "0", "prc1": "0", "enc0": "0", "stt": "na", "gen": "na", "num": "na", "diptote": False, "score": 1.0}],
            },
            {
                "surface": "المساعدة",
                "analyses": [{"pos": "noun", "prc0": "Al_det", "prc1": "0", "enc0": "0", "stt": "def", "gen": "f", "num": "s", "diptote": False, "score": 1.0}],
            }
        ]
        res = segmenter.segment_sentence(words_data)
        # Particle must not be marked as clitic jar or separate jar governor
        assert res["words"][0]["decided_case"] is None, f"Particle {p} was marked as genitive"
        assert "jar_ka" not in res["words"][0]["rule_ids"]
        assert "jar_bi" not in res["words"][0]["rule_ids"]
        assert "jar_li" not in res["words"][0]["rule_ids"]


def test_noun_pronoun_suffix_followed_by_adjective_is_naat(segmenter):
    """Bug 3 regression: noun + pronoun suffix + agreeing definite adjective is na'at, not idafa."""
    # Example: في قدراتها الفنية
    # 'قدراتها' has enc0='3fs_pron' (definite by pronoun annexation).
    # 'الفنية' has prc0='Al_det', pos='adj', agreeing in gender (fem).
    words_data = [
        {
            "surface": "في",
            "analyses": [{"pos": "prep", "prc0": "0", "prc1": "0", "enc0": "0", "stt": "na", "gen": "na", "num": "na", "diptote": False, "score": 1.0}],
        },
        {
            "surface": "قدراتها",
            "analyses": [{"pos": "noun", "prc0": "0", "prc1": "0", "enc0": "3fs_pron", "stt": "cons", "gen": "f", "num": "p", "diptote": False, "score": 1.0}],
        },
        {
            "surface": "الفنية",
            "analyses": [{"pos": "adj", "prc0": "Al_det", "prc1": "0", "enc0": "0", "stt": "def", "gen": "f", "num": "s", "diptote": False, "score": 1.0}],
        },
    ]

    res = segmenter.segment_sentence(words_data)
    words = res["words"]

    # 'قدراتها' is majrur by 'في'
    assert words[1]["decided_case"] == "gen"
    assert "jar_fi" in words[1]["rule_ids"]

    # 'الفنية' must be na'at (al_naat_def), NOT idafa or nun drop!
    assert words[2]["decided_case"] == "gen"
    assert "al_naat_def" in words[2]["rule_ids"] or "naat_after_idafa" in words[2]["rule_ids"]
    assert "idafa_dual_pl_nun_drop" not in words[2]["rule_ids"]
    assert "al_idafa_def" not in words[2]["rule_ids"]


def test_real_sentence_improvements(segmenter):
    """End-to-end test on the exact problematic sentence snippet from dev."""
    # "في تنمية قدراتها الفنية"
    sent = "في تنمية قدراتها الفنية"
    words_data = analyze_sentence(sent)
    res = segmenter.segment_sentence(words_data)

    words = res["words"]
    # تنمية -> gen (jar_fi)
    assert words[1]["decided_case"] == "gen"
    # قدراتها -> gen (idafa_chain or al_idafa_def)
    assert words[2]["decided_case"] == "gen"
    assert "idafa_chain" in words[2]["rule_ids"] or "al_idafa_def" in words[2]["rule_ids"]
    # الفنية -> gen (al_naat_def or naat_after_idafa)
    assert words[3]["decided_case"] == "gen"
    assert "al_naat_def" in words[3]["rule_ids"] or "naat_after_idafa" in words[3]["rule_ids"]
    assert "idafa_dual_pl_nun_drop" not in words[3]["rule_ids"]


def test_prep_with_pronoun_does_not_govern_next(segmenter):
    """S5 fix: preposition with pronominal suffix already fulfilled government, must not govern next word."""
    # Example: 'له القضاء' -> 'له' has enc0, 'القضاء' is not governed by 'ل'
    words_data = [
        {
            "surface": "له",
            "analyses": [{"pos": "prep", "prc0": "0", "prc1": "li_prep", "enc0": "3ms_pron", "stt": "na", "gen": "m", "num": "s", "diptote": False, "score": 1.0}],
        },
        {
            "surface": "القضاء",
            "analyses": [{"pos": "noun", "prc0": "Al_det", "prc1": "0", "enc0": "0", "stt": "def", "gen": "m", "num": "s", "diptote": False, "score": 1.0}],
        },
    ]
    res = segmenter.segment_sentence(words_data)
    words = res["words"]
    # له: pronoun is genitive (مبني في محل جر)
    assert words[0]["decided_case"] == "gen"
    # القضاء: NOT governed by prep, case is undecided
    assert words[1]["decided_case"] is None


def test_idafa_naat_governance_scope(segmenter):
    """S5 fix: adjective following idafa is only genitive when construct is governed by jar/zarf."""
    # Case 1: Standalone construct outside jar (e.g. شبكة التلفزيون الروسية)
    # Head 'شبكة' case is unknown (Nom/Acc); na'at could modify head, so its case is not genitive
    outside_words = [
        {"surface": "شبكة", "analyses": [{"pos": "noun", "prc0": "0", "prc1": "0", "enc0": "0", "stt": "cons", "gen": "f", "num": "s", "diptote": False, "score": 1.0}]},
        {"surface": "التلفزيون", "analyses": [{"pos": "noun", "prc0": "Al_det", "prc1": "0", "enc0": "0", "stt": "def", "gen": "m", "num": "s", "diptote": False, "score": 1.0}]},
        {"surface": "الروسية", "analyses": [{"pos": "adj", "prc0": "Al_det", "prc1": "0", "enc0": "0", "stt": "def", "gen": "f", "num": "s", "diptote": False, "score": 1.0}]},
    ]
    res1 = segmenter.segment_sentence(outside_words)
    assert res1["words"][1]["decided_case"] == "gen"  # mudaf ilayh is always genitive
    assert res1["words"][2]["decided_case"] is None   # na'at outside jar is NOT assumed genitive

    # Case 2: Construct inside jar (e.g. في شبكة التلفزيون الروسية)
    # Both mudaf and mudaf ilayh are genitive -> na'at modifying either is guaranteed genitive
    inside_words = [
        {"surface": "في", "analyses": [{"pos": "prep", "prc0": "0", "prc1": "0", "enc0": "0", "stt": "na", "gen": "na", "num": "na", "diptote": False, "score": 1.0}]},
        {"surface": "شبكة", "analyses": [{"pos": "noun", "prc0": "0", "prc1": "0", "enc0": "0", "stt": "cons", "gen": "f", "num": "s", "diptote": False, "score": 1.0}]},
        {"surface": "التلفزيون", "analyses": [{"pos": "noun", "prc0": "Al_det", "prc1": "0", "enc0": "0", "stt": "def", "gen": "m", "num": "s", "diptote": False, "score": 1.0}]},
        {"surface": "الروسية", "analyses": [{"pos": "adj", "prc0": "Al_det", "prc1": "0", "enc0": "0", "stt": "def", "gen": "f", "num": "s", "diptote": False, "score": 1.0}]},
    ]
    res2 = segmenter.segment_sentence(inside_words)
    assert res2["words"][1]["decided_case"] == "gen"  # شبكة (jar_fi)
    assert res2["words"][2]["decided_case"] == "gen"  # التلفزيون (idafa_chain)
    assert res2["words"][3]["decided_case"] == "gen"  # الروسية (naat_after_idafa)


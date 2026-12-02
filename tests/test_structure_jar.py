"""
Tests for structural segmenter and rules application.
Uses hand-built morphological analyses (independent of CAMeL runtime)
to verify exact grammatical edge-cases, traps, certainty flags, and security invariants.
"""

from pathlib import Path
import pytest
import sys

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.segmenter import StructureSegmenter


@pytest.fixture(scope="module")
def segmenter():
    return StructureSegmenter()


def _make_word(surface, pos, prc0="0", prc1="0", enc0="0", stt="na", gen="m", num="s", diptote=False):
    """Helper to construct clean analysis without any case information."""
    return {
        "surface": surface,
        "analyses": [{
            "pos": pos,
            "prc0": prc0,
            "prc1": prc1,
            "prc2": "0",
            "prc3": "0",
            "enc0": enc0,
            "stt": stt,
            "gen": gen,
            "num": num,
            "diptote": diptote,
            "lex": surface,
            "score": 1.0,
        }],
    }


def test_fi_albayt_alkabir(segmenter):
    """1. في البيتِ الكبيرِ: Prep -> noun (gen) -> definite adjective (gen)."""
    sentence = [
        _make_word("في", "prep"),
        _make_word("البيتِ", "noun", prc0="Al_det", stt="def", gen="m", num="s"),
        _make_word("الكبيرِ", "adj", prc0="Al_det", stt="def", gen="m", num="s"),
    ]
    res = segmenter.segment_sentence(sentence)
    words = res["words"]
    assert words[1]["decided_case"] == "gen"
    assert "jar_fi" in words[1]["rule_ids"]
    assert words[2]["decided_case"] == "gen"
    assert "al_naat_def" in words[2]["rule_ids"]
    assert len(res["segments"]) >= 1
    assert res["segments"][0]["span"] == [0, 2]


def test_min_kitab_al_talib_al_jadid(segmenter):
    """2. من كتابِ الطالبِ الجديدِ: Prep -> construct -> mudaf ilayh (gen) -> na'at after idafa (gen)."""
    sentence = [
        _make_word("من", "prep"),
        _make_word("كتابِ", "noun", stt="cons", gen="m", num="s"),
        _make_word("الطالبِ", "noun", prc0="Al_det", stt="def", gen="m", num="s"),
        _make_word("الجديدِ", "adj", prc0="Al_det", stt="def", gen="m", num="s"),
    ]
    res = segmenter.segment_sentence(sentence)
    words = res["words"]
    assert words[1]["decided_case"] == "gen"
    assert "jar_min" in words[1]["rule_ids"]
    assert words[2]["decided_case"] == "gen"
    assert "idafa_chain" in words[2]["rule_ids"]
    assert words[3]["decided_case"] == "gen"
    assert "naat_after_idafa" in words[3]["rule_ids"]


def test_clitic_preps_bi_li(segmenter):
    """3. بالقلمِ / للطالبِ (ل + ال -> لل): Clitic prepositions bi- and li-."""
    sentence = [
        _make_word("بالقلمِ", "noun", prc1="bi_prep", prc0="Al_det", stt="def", gen="m", num="s"),
        _make_word("للطالبِ", "noun", prc1="li_prep", prc0="Al_det", stt="def", gen="m", num="s"),
    ]
    res = segmenter.segment_sentence(sentence)
    words = res["words"]
    assert words[0]["decided_case"] == "gen"
    assert "jar_bi" in words[0]["rule_ids"]
    assert words[1]["decided_case"] == "gen"
    assert "jar_li" in words[1]["rule_ids"]


def test_man_jaa_trap(segmenter):
    """4. مَن جاءَ (no segment): relative/interrogative pronoun before verb."""
    sentence = [
        _make_word("من", "noun"),
        _make_word("جاءَ", "verb"),
    ]
    res = segmenter.segment_sentence(sentence)
    words = res["words"]
    assert words[0]["decided_case"] is None
    assert words[1]["decided_case"] is None
    assert len(res["segments"]) == 0


def test_li_yadhhaba_verb_trap(segmenter):
    """5. لِيذهبَ (ل + verb -> no جر): lam before verb is subjunctive/imperative, not preposition."""
    sentence = [
        _make_word("ليذهبَ", "verb", prc1="li_prep"),
    ]
    res = segmenter.segment_sentence(sentence)
    words = res["words"]
    assert words[0]["decided_case"] is None
    assert len(res["segments"]) == 0


def test_hatta_subah_vs_hatta_yadhhab(segmenter):
    """6. حتى الصباحِ vs حتى يذهبَ: hatta as jar vs hatta as subjunctive."""
    s_jar = [
        _make_word("حتى", "prep"),
        _make_word("الصباحِ", "noun", prc0="Al_det", stt="def"),
    ]
    res_jar = segmenter.segment_sentence(s_jar)
    assert res_jar["words"][1]["decided_case"] == "gen"
    assert "jar_hatta" in res_jar["words"][1]["rule_ids"]

    s_verb = [
        _make_word("حتى", "prep"),
        _make_word("يذهبَ", "verb"),
    ]
    res_verb = segmenter.segment_sentence(s_verb)
    assert res_verb["words"][1]["decided_case"] is None


def test_ila_madrasa_kabira_agreement(segmenter):
    """7. إلى المدرسةِ الكبيرةِ (agreement): Feminine singular adjective agreement."""
    sentence = [
        _make_word("إلى", "prep"),
        _make_word("المدرسةِ", "noun", prc0="Al_det", stt="def", gen="f", num="s"),
        _make_word("الكبيرةِ", "adj", prc0="Al_det", stt="def", gen="f", num="s"),
    ]
    res = segmenter.segment_sentence(sentence)
    words = res["words"]
    assert words[1]["decided_case"] == "gen"
    assert "jar_ila" in words[1]["rule_ids"]
    assert words[2]["decided_case"] == "gen"
    assert "al_naat_def" in words[2]["rule_ids"]


def test_kitaba_al_talib_dual_construct(segmenter):
    """8. كتابا الطالبِ (dual construct): drops nun in annexation, Word 2 is majrur."""
    sentence = [
        _make_word("كتابا", "noun", stt="cons", gen="m", num="d"),
        _make_word("الطالبِ", "noun", prc0="Al_det", stt="def", gen="m", num="s"),
    ]
    res = segmenter.segment_sentence(sentence)
    words = res["words"]
    assert words[1]["decided_case"] == "gen"
    assert "idafa_dual_pl_nun_drop" in words[1]["rule_ids"]


def test_fawqa_al_tawila_zarf(segmenter):
    """9. فوقَ الطاولةِ (zarf category): locative adverb governs noun as mudaf ilayh."""
    sentence = [
        _make_word("فوقَ", "noun", stt="cons"),
        _make_word("الطاولةِ", "noun", prc0="Al_det", stt="def", gen="f", num="s"),
    ]
    res = segmenter.segment_sentence(sentence)
    words = res["words"]
    assert words[1]["decided_case"] == "gen"
    assert "zarf_fawqa" in words[1]["rule_ids"]
    assert res["segments"][0]["type"] == "zarf_idafa"


def test_ala_vs_ali_ambiguity(segmenter):
    """10. على vs the name علي: flagged as ambiguous, not decided."""
    sentence = [
        {
            "surface": "على",
            "analyses": [
                {"pos": "prep", "prc0": "0", "prc1": "0", "enc0": "0", "stt": "na", "gen": "na", "num": "na", "lex": "عَلَى", "score": 0.5},
                {"pos": "noun_prop", "prc0": "0", "prc1": "0", "enc0": "0", "stt": "def", "gen": "m", "num": "s", "lex": "عَلِيّ", "score": 0.5},
            ],
        },
        _make_word("المسألةِ", "noun", prc0="Al_det", stt="def"),
    ]
    res = segmenter.segment_sentence(sentence)
    words = res["words"]
    assert words[0]["ambiguous"] is True
    assert words[0]["decided_case"] is None
    assert words[1]["decided_case"] is None


def test_gold_case_inaccessible_invariant(segmenter):
    """11. Gold Case cannot reach the rules: segmenter raises AssertionError if case is in input."""
    leak_sentence = [
        {
            "surface": "في",
            "cas": "g", # forbidden key
            "analyses": [{"pos": "prep", "cas": "g"}],
        }
    ]
    with pytest.raises(AssertionError):
        segmenter.segment_sentence(leak_sentence)

    leak_sentence_2 = [
        {
            "surface": "البيت",
            "analyses": [{"pos": "noun", "case": "Genitive"}], # forbidden key
        }
    ]
    with pytest.raises(AssertionError):
        segmenter.segment_sentence(leak_sentence_2)

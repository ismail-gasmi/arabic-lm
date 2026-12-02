"""
Unit tests for Arabic Clause Type Determination and Division (Task 12 Step P3).
"""

from pathlib import Path
import pytest
import sys

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.clause_type import (
    ClauseTypeDetector,
    ClauseTypeResult,
    VerbRecord,
    check_gender_number_agreement,
)
from structure.openers import OpenerDetector
from structure.frame import validate_frame, ClauseFrame


@pytest.fixture(scope="module")
def detector():
    return ClauseTypeDetector()


@pytest.fixture(scope="module")
def opener_detector():
    return OpenerDetector()


def test_agreement_logic():
    # Masculine singular
    assert check_gender_number_agreement("m", "s", "m", "s") is True
    # Feminine singular
    assert check_gender_number_agreement("f", "s", "f", "s") is True
    # Mismatch: feminine subject with masculine singular verb
    assert check_gender_number_agreement("f", "s", "m", "s") is False
    # Non-human plural subject with feminine singular verb (canonical Arabic)
    assert check_gender_number_agreement("f", "p", "f", "s") is True
    assert check_gender_number_agreement("m", "p", "f", "s") is True
    # Dual subject with dual verb
    assert check_gender_number_agreement("m", "d", "m", "d") is True
    assert check_gender_number_agreement("m", "d", "m", "s") is False


def test_pure_verbal_sentence_vso(detector):
    """كتب الطالب الدرس -> فعلية"""
    words = [
        {"surface": "كتب", "upos": "VERB", "lemma": "كتب", "feats": {"Aspect": "Perf", "Gender": "Masc", "Number": "Sing"}},
        {"surface": "الطالب", "upos": "NOUN", "lemma": "طالب", "feats": {"Case": "Nom", "Gender": "Masc", "Number": "Sing"}},
        {"surface": "الدرس", "upos": "NOUN", "lemma": "درس", "feats": {"Case": "Acc", "Gender": "Masc", "Number": "Sing"}},
    ]
    res = detector.decide_type(words, setting="G")
    assert res.clause_type == "فعلية"
    assert res.rule_id == "type_verbal_vso"
    assert res.has_verb is True
    assert res.main_verb is not None
    assert res.main_verb.surface == "كتب"
    assert res.has_embedded_verbal_khabar is False
    assert res.division.verb_span == (0, 1)
    assert res.division.post_verbal_span == (1, 3)


def test_svo_nominal_with_embedded_verbal_khabar(detector):
    """محمد يكتب الدرس -> اسمية ذات خبر جملة فعلية"""
    words = [
        {"surface": "محمد", "upos": "PROPN", "lemma": "محمد", "feats": {"Case": "Nom", "Gender": "Masc", "Number": "Sing"}},
        {"surface": "يكتب", "upos": "VERB", "lemma": "كتب", "feats": {"Aspect": "Imp", "Gender": "Masc", "Number": "Sing"}},
        {"surface": "الدرس", "upos": "NOUN", "lemma": "درس", "feats": {"Case": "Acc", "Gender": "Masc", "Number": "Sing"}},
    ]
    res = detector.decide_type(words, setting="G")
    assert res.clause_type == "اسمية"
    assert res.rule_id == "type_nominal_embedded_verbal"
    assert res.has_verb is True
    assert res.main_verb is not None
    assert res.main_verb.surface == "يكتب"
    assert res.has_embedded_verbal_khabar is True
    assert res.agreement_ok is True
    assert res.division.mubtada_span == (0, 1)
    assert res.division.khabar_span == (1, 3)
    assert res.division.verb_span == (1, 2)


def test_verbless_nominal_sentence(detector):
    """العلم نور -> اسمية (مفرد خبر)"""
    words = [
        {"surface": "العلم", "upos": "NOUN", "lemma": "علم", "feats": {"Case": "Nom", "Gender": "Masc", "Number": "Sing"}},
        {"surface": "نور", "upos": "NOUN", "lemma": "نور", "feats": {"Case": "Nom", "Gender": "Masc", "Number": "Sing"}},
    ]
    res = detector.decide_type(words, setting="G")
    assert res.clause_type == "اسمية"
    assert res.rule_id == "type_nominal_mufrad_khabar"
    assert res.has_verb is False
    assert res.main_verb is None
    assert res.has_embedded_verbal_khabar is False
    assert res.division.mubtada_span == (0, 1)
    assert res.division.khabar_span == (1, 2)


def test_fronted_shibh_jumla_verbal(detector):
    """في الصباح سافر زيد -> فعلية ذات متعلق متقدم"""
    words = [
        {"surface": "في", "upos": "ADP", "lemma": "في", "feats": {}},
        {"surface": "الصباح", "upos": "NOUN", "lemma": "صباح", "feats": {"Case": "Gen"}},
        {"surface": "سافر", "upos": "VERB", "lemma": "سافر", "feats": {"Aspect": "Perf", "Gender": "Masc", "Number": "Sing"}},
        {"surface": "زيد", "upos": "PROPN", "lemma": "زيد", "feats": {"Case": "Nom", "Gender": "Masc", "Number": "Sing"}},
    ]
    res = detector.decide_type(words, setting="G")
    assert res.clause_type == "فعلية"
    assert res.rule_id == "type_fronted_shibh_jumla_verbal"
    assert res.has_verb is True
    assert res.main_verb.surface == "سافر"
    assert res.division.fronted_phrase_span == (0, 2)
    assert res.division.verb_span == (2, 3)


def test_fronted_shibh_jumla_nominal(detector):
    """في الدار رجل -> اسمية ذات خبر مقدم شبه جملة"""
    words = [
        {"surface": "في", "upos": "ADP", "lemma": "في", "feats": {}},
        {"surface": "الدار", "upos": "NOUN", "lemma": "دار", "feats": {"Case": "Gen"}},
        {"surface": "رجل", "upos": "NOUN", "lemma": "رجل", "feats": {"Case": "Nom"}},
    ]
    res = detector.decide_type(words, setting="G")
    assert res.clause_type == "اسمية"
    assert res.rule_id == "type_fronted_shibh_jumla_nominal"
    assert res.has_verb is False
    assert res.division.khabar_span == (0, 2)
    assert res.division.mubtada_span == (2, 3)


def test_kana_with_embedded_verbal_predicate(detector, opener_detector):
    """كان الطالب يجتهد -> اسمية منسوخة بكان مع خبر جملة فعلية"""
    words = [
        {"surface": "كان", "upos": "AUX", "lemma": "كان", "feats": {"Aspect": "Perf", "Gender": "Masc", "Number": "Sing"}},
        {"surface": "الطالب", "upos": "NOUN", "lemma": "طالب", "feats": {"Case": "Nom", "Gender": "Masc", "Number": "Sing"}},
        {"surface": "يجتهد", "upos": "VERB", "lemma": "اجتهد", "feats": {"Aspect": "Imp", "Gender": "Masc", "Number": "Sing"}},
    ]
    conn, opener, next_idx = opener_detector.detect_opener(words)
    assert opener is not None
    assert opener.opener_class == "kana_sister"

    res = detector.decide_type(words, opener=opener, next_idx=next_idx, setting="G")
    assert res.clause_type == "اسمية"
    assert res.rule_id == "type_kana_nominal"
    assert res.has_verb is True
    assert res.main_verb is not None
    assert res.main_verb.surface == "يجتهد"
    assert res.has_embedded_verbal_khabar is True


def test_kana_with_mufrad_predicate(detector, opener_detector):
    """كان زيد مجتهدا -> اسمية منسوخة بكان مع خبر مفرد (كان ليست فعلا تاما)"""
    words = [
        {"surface": "كان", "upos": "AUX", "lemma": "كان", "feats": {"Aspect": "Perf", "Gender": "Masc", "Number": "Sing"}},
        {"surface": "زيد", "upos": "PROPN", "lemma": "زيد", "feats": {"Case": "Nom", "Gender": "Masc", "Number": "Sing"}},
        {"surface": "مجتهدا", "upos": "ADJ", "lemma": "مجتهد", "feats": {"Case": "Acc", "Gender": "Masc", "Number": "Sing"}},
    ]
    conn, opener, next_idx = opener_detector.detect_opener(words)
    res = detector.decide_type(words, opener=opener, next_idx=next_idx, setting="G")
    assert res.clause_type == "اسمية"
    assert res.rule_id == "type_kana_nominal"
    assert res.has_verb is False
    assert res.main_verb is None
    assert res.has_embedded_verbal_khabar is False


def test_build_clause_frame_schema_validation(detector):
    """Verify that build_clause_frame produces valid frames complying with JSON schema."""
    words = [
        {"surface": "محمد", "upos": "PROPN", "lemma": "محمد", "feats": {"Case": "Nom", "Gender": "Masc", "Number": "Sing"}},
        {"surface": "يكتب", "upos": "VERB", "lemma": "كتب", "feats": {"Aspect": "Imp", "Gender": "Masc", "Number": "Sing"}},
        {"surface": "الدرس", "upos": "NOUN", "lemma": "درس", "feats": {"Case": "Acc", "Gender": "Masc", "Number": "Sing"}},
    ]
    res = detector.decide_type(words, setting="G")
    frame = detector.build_clause_frame(res, words, clause_id="c_test_01")
    assert frame.type == "اسمية"
    assert frame.slots["مبتدأ"] == "محمد"
    assert isinstance(frame.slots["خبر"], ClauseFrame)
    assert frame.slots["خبر"].type == "فعلية"
    assert frame.slots["خبر"].slots["فعل"] == "يكتب"

    # Validate against JSON schema
    is_valid = validate_frame(frame)
    assert is_valid is True

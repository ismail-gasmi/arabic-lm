"""
Unit tests for Arabic Syntactic Slot Filling and Role Assignment (Task 12 Step P4).
"""

from pathlib import Path
import pytest
import sys

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.slots import SlotFiller
from structure.frame import ClauseFrame, validate_frame


@pytest.fixture(scope="module")
def slot_filler():
    return SlotFiller()


def test_active_verb_slots(slot_filler):
    """كتب الطالب الدرس -> فاعل: الطالب, مفعول به: الدرس"""
    sent = {
        "tokens": [
            {"id": 1, "form": "كتب", "upos": "VERB", "lemma": "كتب", "head": 0, "deprel": "root", "feats": {"Aspect": "Perf", "Gender": "Masc", "Number": "Sing", "Voice": "Act"}},
            {"id": 2, "form": "الطالب", "upos": "NOUN", "lemma": "طالب", "head": 1, "deprel": "nsubj", "feats": {"Case": "Nom", "Gender": "Masc", "Number": "Sing"}},
            {"id": 3, "form": "الدرس", "upos": "NOUN", "lemma": "درس", "head": 1, "deprel": "obj", "feats": {"Case": "Acc", "Gender": "Masc", "Number": "Sing"}},
        ]
    }
    roles = slot_filler.assign_sentence_roles(sent, setting="G")
    assert roles[1]["role"] == "فعل"
    assert roles[2]["role"] == "فاعل"
    assert roles[3]["role"] == "مفعول به"


def test_passive_verb_slots(slot_filler):
    """كُتِب الدرس -> نائب فاعل: الدرس"""
    sent = {
        "tokens": [
            {"id": 1, "form": "كُتِب", "upos": "VERB", "lemma": "كتب", "head": 0, "deprel": "root", "feats": {"Aspect": "Perf", "Gender": "Masc", "Number": "Sing", "Voice": "Pass"}},
            {"id": 2, "form": "الدرس", "upos": "NOUN", "lemma": "درس", "head": 1, "deprel": "nsubj:pass", "feats": {"Case": "Nom", "Gender": "Masc", "Number": "Sing"}},
        ]
    }
    roles = slot_filler.assign_sentence_roles(sent, setting="G")
    assert roles[1]["role"] == "فعل"
    assert roles[2]["role"] == "نائب فاعل"


def test_nominal_sentence_slots(slot_filler):
    """العلم نور -> مبتدأ: العلم, خبر: نور"""
    sent = {
        "tokens": [
            {"id": 1, "form": "العلم", "upos": "NOUN", "lemma": "علم", "head": 2, "deprel": "nsubj", "feats": {"Case": "Nom", "Gender": "Masc", "Number": "Sing"}},
            {"id": 2, "form": "نور", "upos": "NOUN", "lemma": "نور", "head": 0, "deprel": "root", "feats": {"Case": "Nom", "Gender": "Masc", "Number": "Sing"}},
        ]
    }
    roles = slot_filler.assign_sentence_roles(sent, setting="G")
    assert roles[1]["role"] == "مبتدأ"
    assert roles[2]["role"] == "خبر"


def test_jar_majrur_and_idafa(slot_filler):
    """في مدرسة المدينة -> في: أداة, مدرسة: مجرور بحرف, المدينة: مضاف إليه"""
    sent = {
        "tokens": [
            {"id": 1, "form": "في", "upos": "ADP", "lemma": "في", "head": 2, "deprel": "case", "feats": {}},
            {"id": 2, "form": "مدرسة", "upos": "NOUN", "lemma": "مدرسة", "head": 0, "deprel": "root", "feats": {"Case": "Gen", "Definite": "Cons"}},
            {"id": 3, "form": "المدينة", "upos": "NOUN", "lemma": "مدينة", "head": 2, "deprel": "nmod", "feats": {"Case": "Gen", "Definite": "Def"}},
        ]
    }
    roles = slot_filler.assign_sentence_roles(sent, setting="G")
    assert roles[1]["role"] == "أداة"
    assert roles[2]["role"] == "مجرور بحرف"
    assert roles[3]["role"] == "مضاف إليه"


def test_undecided_order_flagging(slot_filler):
    """ضرب موسى عيسى -> flags undecided due to indeclinable nouns"""
    words = [
        {"surface": "ضرب", "upos": "VERB", "lemma": "ضرب", "feats": {"Aspect": "Perf", "Voice": "Act"}},
        {"surface": "موسى", "upos": "PROPN", "lemma": "موسى", "feats": {"Case": "Nom"}},
        {"surface": "عيسى", "upos": "PROPN", "lemma": "عيسى", "feats": {"Case": "Acc"}},
    ]
    type_res = slot_filler.clause_type_detector.decide_type(words, setting="G")
    frame = slot_filler.clause_type_detector.build_clause_frame(type_res, words, clause_id="c_undecided")
    frame = slot_filler.fill_clause_frame_slots(frame, words, type_res, setting="G")

    assert len(frame.undecided) > 0
    assert frame.undecided[0].reason == "order_form_undecided"
    assert "موسى عيسى" in frame.undecided[0].span
    assert validate_frame(frame) is True

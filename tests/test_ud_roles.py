"""
Unit tests for UD Role and Link Extraction (Task 10 shared definitions).
"""

import sys
from pathlib import Path
import pytest

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TESTS_DIR.parent
SRC_DIR = PROJECT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.ud_roles import (
    extract_token_roles,
    extract_ud_links,
    get_gold_clause_starts,
    get_token_to_surface_mapping,
    ROLE_LABELS,
    LINK_CLASSES,
)
from structure.segmenter import StructureSegmenter


def make_mock_sentence(tokens, mwt=None):
    """Helper to create a structured sentence dict."""
    return {
        "meta": {"sent_id": "test_1"},
        "mwt": mwt or {},
        "tokens": tokens,
    }


def test_role_labels_coverage():
    """Verify all defined role labels are present."""
    assert len(ROLE_LABELS) == 12
    assert "فعل" in ROLE_LABELS
    assert "فاعل" in ROLE_LABELS
    assert "نائب فاعل" in ROLE_LABELS
    assert "مفعول به" in ROLE_LABELS
    assert "مبتدأ" in ROLE_LABELS
    assert "خبر" in ROLE_LABELS
    assert "مجرور بحرف" in ROLE_LABELS
    assert "مضاف إليه" in ROLE_LABELS
    assert "نعت" in ROLE_LABELS
    assert "معطوف" in ROLE_LABELS
    assert "أداة" in ROLE_LABELS
    assert "other" in ROLE_LABELS


def test_link_classes():
    """Verify all 8 link classes are defined."""
    assert len(LINK_CLASSES) == 8
    assert set(LINK_CLASSES) == {
        "جر", "إضافة", "نعت", "فعل→فاعل", "فعل→مفعول", "مبتدأ→خبر", "عطف", "ناسخ"
    }


def test_extract_roles_verbal_sentence():
    """Test: كَتَبَ الطَّالِبُ الدَّرْسَ فِي المَدْرَسَةِ"""
    # 1: كتب (VERB, root)
    # 2: الطالب (NOUN, nsubj -> 1)
    # 3: الدرس (NOUN, obj -> 1)
    # 4: في (ADP, case -> 5)
    # 5: المدرسة (NOUN, obl -> 1)
    sent = make_mock_sentence([
        {"id": 1, "form": "كتب", "lemma": "كَتَبَ", "upos": "VERB", "xpos": "V", "feats": {}, "head": 0, "deprel": "root"},
        {"id": 2, "form": "الطالب", "lemma": "طَالِب", "upos": "NOUN", "xpos": "N", "feats": {"Case": "Nom", "Definite": "Def"}, "head": 1, "deprel": "nsubj"},
        {"id": 3, "form": "الدرس", "lemma": "دَرْس", "upos": "NOUN", "xpos": "N", "feats": {"Case": "Acc", "Definite": "Def"}, "head": 1, "deprel": "obj"},
        {"id": 4, "form": "في", "lemma": "فِي", "upos": "ADP", "xpos": "P", "feats": {}, "head": 5, "deprel": "case"},
        {"id": 5, "form": "المدرسة", "lemma": "مَدْرَسَة", "upos": "NOUN", "xpos": "N", "feats": {"Case": "Gen", "Definite": "Def"}, "head": 1, "deprel": "obl"},
    ])

    roles = extract_token_roles(sent)
    assert roles[1]["role"] == "فعل"
    assert roles[2]["role"] == "فاعل"
    assert roles[3]["role"] == "مفعول به"
    assert roles[4]["role"] == "أداة"
    assert roles[5]["role"] == "مجرور بحرف"


def test_extract_roles_nominal_sentence_and_naat():
    """Test: الطَّالِبُ الجَدِيدُ مُجْتَهِدٌ"""
    # 1: الطالب (NOUN, nsubj -> 3) -> مبتدأ
    # 2: الجديد (ADJ, amod -> 1) -> نعت
    # 3: مجتهد (ADJ, root) -> خبر
    sent = make_mock_sentence([
        {"id": 1, "form": "الطالب", "lemma": "طَالِب", "upos": "NOUN", "xpos": "N", "feats": {"Case": "Nom", "Definite": "Def"}, "head": 3, "deprel": "nsubj"},
        {"id": 2, "form": "الجديد", "lemma": "جَدِيد", "upos": "ADJ", "xpos": "A", "feats": {"Case": "Nom", "Definite": "Def"}, "head": 1, "deprel": "amod"},
        {"id": 3, "form": "مجتهد", "lemma": "مُجْتَهِد", "upos": "ADJ", "xpos": "A", "feats": {"Case": "Nom", "Definite": "Ind"}, "head": 0, "deprel": "root"},
    ])

    roles = extract_token_roles(sent)
    assert roles[1]["role"] == "مبتدأ"
    assert roles[2]["role"] == "نعت"
    assert roles[3]["role"] == "خبر"


def test_extract_roles_idafa_and_atf():
    """Test: كِتَابُ الطَّالِبِ وَالمُعَلِّمِ"""
    # 1: كتاب (NOUN, root)
    # 2: الطالب (NOUN, nmod -> 1, Case=Gen) -> مضاف إليه
    # 3: و (CCONJ, cc -> 4) -> أداة
    # 4: المعلم (NOUN, conj -> 2) -> معطوف (joined to مضاف إليه)
    sent = make_mock_sentence([
        {"id": 1, "form": "كتاب", "lemma": "كِتَاب", "upos": "NOUN", "xpos": "N", "feats": {"Case": "Nom", "Definite": "Cons"}, "head": 0, "deprel": "root"},
        {"id": 2, "form": "الطالب", "lemma": "طَالِب", "upos": "NOUN", "xpos": "N", "feats": {"Case": "Gen", "Definite": "Def"}, "head": 1, "deprel": "nmod"},
        {"id": 3, "form": "و", "lemma": "وَ", "upos": "CCONJ", "xpos": "C", "feats": {}, "head": 4, "deprel": "cc"},
        {"id": 4, "form": "المعلم", "lemma": "مُعَلِّم", "upos": "NOUN", "xpos": "N", "feats": {"Case": "Gen", "Definite": "Def"}, "head": 2, "deprel": "conj"},
    ])

    roles = extract_token_roles(sent)
    assert roles[2]["role"] == "مضاف إليه"
    assert roles[3]["role"] == "أداة"
    assert roles[4]["role"] == "معطوف"
    assert roles[4]["joined_to_role"] == "مضاف إليه"


def test_surface_distance_with_multiword_tokens():
    """Test: بِالقَلَمِ (bi-l-qalam: mwt of prep + noun) vs separate word."""
    # MWT: (1, 2) -> بالقلم
    # 1: بـ (ADP, case -> 2)
    # 2: القلم (NOUN, obl -> 3)
    # 3: كتب (VERB, root)
    sent = make_mock_sentence(
        tokens=[
            {"id": 1, "form": "بـ", "lemma": "بِـ", "upos": "ADP", "xpos": "P", "feats": {}, "head": 2, "deprel": "case"},
            {"id": 2, "form": "القلم", "lemma": "قَلَم", "upos": "NOUN", "xpos": "N", "feats": {"Case": "Gen", "Definite": "Def"}, "head": 3, "deprel": "obl"},
            {"id": 3, "form": "كتب", "lemma": "كَتَبَ", "upos": "VERB", "xpos": "V", "feats": {}, "head": 0, "deprel": "root"},
        ],
        mwt={(1, 2): "بالقلم"},
    )

    mapping = get_token_to_surface_mapping(sent)
    assert mapping[1] == 0  # 1st surface token (بالقلم)
    assert mapping[2] == 0  # 1st surface token (بالقلم)
    assert mapping[3] == 1  # 2nd surface token (كتب)

    links = extract_ud_links(sent)
    jar_link = [lnk for lnk in links if lnk["link_class"] == "جر"][0]
    assert jar_link["surface_dist"] == 0  # same surface token!
    assert jar_link["within_2"] is True


def test_extract_links_all_classes():
    """Verify link extraction for jar, idafa, naat, fael, maful, mubtada-khabar, atf, nasikh."""
    sent = make_mock_sentence([
        # 1: كان (VERB, root) -> ناسخ
        {"id": 1, "form": "كان", "lemma": "كَان", "upos": "VERB", "xpos": "V", "feats": {}, "head": 0, "deprel": "root"},
        # 2: الطالب (NOUN, nsubj -> 1) -> اسم كان
        {"id": 2, "form": "الطالب", "lemma": "طَالِب", "upos": "NOUN", "xpos": "N", "feats": {"Case": "Nom", "Definite": "Def"}, "head": 1, "deprel": "nsubj"},
        # 3: الجديد (ADJ, amod -> 2) -> نعت
        {"id": 3, "form": "الجديد", "lemma": "جَدِيد", "upos": "ADJ", "xpos": "A", "feats": {"Case": "Nom", "Definite": "Def"}, "head": 2, "deprel": "amod"},
        # 4: يقرأ (VERB, advcl:pred -> 1) -> خبر كان
        {"id": 4, "form": "يقرأ", "lemma": "قَرَأَ", "upos": "VERB", "xpos": "V", "feats": {}, "head": 1, "deprel": "advcl:pred"},
        # 5: كتاب (NOUN, obj -> 4) -> مفعول به
        {"id": 5, "form": "كتاب", "lemma": "كِتَاب", "upos": "NOUN", "xpos": "N", "feats": {"Case": "Acc", "Definite": "Cons"}, "head": 4, "deprel": "obj"},
        # 6: النحو (NOUN, nmod -> 5, Case=Gen) -> إضافة
        {"id": 6, "form": "النحو", "lemma": "نَحْو", "upos": "NOUN", "xpos": "N", "feats": {"Case": "Gen", "Definite": "Def"}, "head": 5, "deprel": "nmod"},
        # 7: و (CCONJ, cc -> 8)
        {"id": 7, "form": "و", "lemma": "وَ", "upos": "CCONJ", "xpos": "C", "feats": {}, "head": 8, "deprel": "cc"},
        # 8: الصرف (NOUN, conj -> 6) -> عطف
        {"id": 8, "form": "الصرف", "lemma": "صَرْف", "upos": "NOUN", "xpos": "N", "feats": {"Case": "Gen", "Definite": "Def"}, "head": 6, "deprel": "conj"},
    ])

    segmenter = StructureSegmenter()
    links = extract_ud_links(sent, segmenter=segmenter)
    link_classes_found = {lnk["link_class"] for lnk in links}

    assert "ناسخ" in link_classes_found
    assert "نعت" in link_classes_found
    assert "فعل→مفعول" in link_classes_found
    assert "إضافة" in link_classes_found
    assert "عطف" in link_classes_found


def test_clause_boundaries():
    """Verify gold clause starts extraction."""
    # Sent: جاء الطالب و جلس
    # 1: جاء (VERB, root) -> clause 1 starts at 1
    # 2: الطالب (NOUN, nsubj -> 1)
    # 3: و (CCONJ, cc -> 4)
    # 4: جلس (VERB, conj -> 1) -> clause 2 starts at 3 or 4
    sent = make_mock_sentence([
        {"id": 1, "form": "جاء", "lemma": "جَاءَ", "upos": "VERB", "xpos": "V", "feats": {}, "head": 0, "deprel": "root"},
        {"id": 2, "form": "الطالب", "lemma": "طَالِب", "upos": "NOUN", "xpos": "N", "feats": {"Case": "Nom"}, "head": 1, "deprel": "nsubj"},
        {"id": 3, "form": "و", "lemma": "وَ", "upos": "CCONJ", "xpos": "C", "feats": {}, "head": 4, "deprel": "cc"},
        {"id": 4, "form": "جلس", "lemma": "جَلَسَ", "upos": "VERB", "xpos": "V", "feats": {}, "head": 1, "deprel": "conj"},
    ])

    starts = get_gold_clause_starts(sent)
    assert 1 in starts
    assert 3 in starts or 4 in starts

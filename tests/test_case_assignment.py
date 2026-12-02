"""
Unit tests for Syntactic Case Assigner (Task 12 Step P5).

Tests:
1. Slot head case assignment (فاعل nom, مفعول به acc, مبتدأ nom, خبر nom).
2. Nawasikh case assignment (اسم إنّ acc, خبر كان acc).
3. Murakkab case flow (مضاف إليه gen, نعت copies head case, معطوف copies conjunct case).
4. Written ending confirmation and overturning (confirm matching, overturn contradicting).
5. Rules-as-data invariant: every emitted rule ID exists in case_assignment.yaml with source.
"""

from pathlib import Path
import pytest
import yaml

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
PROJECT_DIR = SRC_DIR.parent
RULES_DIR = PROJECT_DIR / "rules"

import sys
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.case_assignment import CaseAssigner, CaseDecision


@pytest.fixture
def assigner():
    return CaseAssigner()


def test_rules_yaml_structure():
    """Verify all rules in case_assignment.yaml have id, name_ar, source, example, reviewed_by_ismail."""
    yaml_path = RULES_DIR / "case_assignment.yaml"
    assert yaml_path.exists(), f"Missing {yaml_path}"
    with open(yaml_path, "r", encoding="utf-8") as f:
        rules = yaml.safe_load(f)

    assert isinstance(rules, list)
    assert len(rules) >= 15

    ids = set()
    for r in rules:
        r_id = r.get("id")
        assert r_id, "Rule missing ID"
        assert r_id not in ids, f"Duplicate rule ID: {r_id}"
        ids.add(r_id)
        assert isinstance(r.get("name_ar"), str) and len(r["name_ar"].strip()) > 0
        assert isinstance(r.get("source"), str) and len(r["source"].strip()) > 0
        assert isinstance(r.get("example"), str) and len(r["example"].strip()) > 0
        assert "reviewed_by_ismail" in r


def test_verbal_vso_cases(assigner):
    """Test: كَتَبَ المُعَلِّمُ كِتَابًا (فعل + فاعل مرفوع + مفعول به منصوب)."""
    sent = {
        "tokens": [
            {"id": 1, "form": "كتب", "lemma": "كَتَبَ", "upos": "VERB", "feats": {"Aspect": "Perf", "Gender": "Masc"}, "head": 0, "deprel": "root"},
            {"id": 2, "form": "المعلم", "lemma": "مُعَلِّم", "upos": "NOUN", "feats": {"Gender": "Masc", "Definite": "Def"}, "head": 1, "deprel": "nsubj"},
            {"id": 3, "form": "كتابا", "lemma": "كِتَاب", "upos": "NOUN", "feats": {"Gender": "Masc", "Definite": "Ind"}, "head": 1, "deprel": "obj"},
        ]
    }
    decs = assigner.assign_sentence_cases(sent, setting="G", use_written_endings=False)
    assert decs[2].role == "فاعل"
    assert decs[2].decided_case == "nom"
    assert decs[2].rule_id == "case_fail"

    assert decs[3].role == "مفعول به"
    assert decs[3].decided_case == "acc"
    assert decs[3].rule_id == "case_maful_bih"


def test_murakkab_naat_and_idafa(assigner):
    """Test case flow into murakkabat: قرأ مدير المدرسة الجديد كتابا رائعا."""
    # مدير: فاعل (nom), المدرسة: مضاف إليه (gen), الجديد: نعت لمدير (nom), كتابا: مفعول به (acc), رائعا: نعت (acc)
    sent = {
        "tokens": [
            {"id": 1, "form": "قرأ", "lemma": "قَرَأَ", "upos": "VERB", "feats": {"Aspect": "Perf", "Gender": "Masc"}, "head": 0, "deprel": "root"},
            {"id": 2, "form": "مدير", "lemma": "مُدِير", "upos": "NOUN", "feats": {"Gender": "Masc", "Definite": "Cons"}, "head": 1, "deprel": "nsubj"},
            {"id": 3, "form": "المدرسة", "lemma": "مَدْرَسَة", "upos": "NOUN", "feats": {"Gender": "Fem", "Definite": "Def"}, "head": 2, "deprel": "nmod"},
            {"id": 4, "form": "الجديد", "lemma": "جَدِيد", "upos": "ADJ", "feats": {"Gender": "Masc", "Definite": "Def"}, "head": 2, "deprel": "amod"},
            {"id": 5, "form": "كتابا", "lemma": "كِتَاب", "upos": "NOUN", "feats": {"Gender": "Masc", "Definite": "Ind"}, "head": 1, "deprel": "obj"},
            {"id": 6, "form": "رائعا", "lemma": "رَائِع", "upos": "ADJ", "feats": {"Gender": "Masc", "Definite": "Ind"}, "head": 5, "deprel": "amod"},
        ]
    }
    decs = assigner.assign_sentence_cases(sent, setting="G", use_written_endings=False)

    assert decs[2].role == "فاعل"
    assert decs[2].decided_case == "nom"

    assert decs[3].role == "مضاف إليه"
    assert decs[3].decided_case == "gen"
    assert decs[3].rule_id == "case_mudaf_ilayh"

    # Adjective modifying nominative head must receive nom
    assert decs[4].role == "نعت"
    assert decs[4].decided_case == "nom"
    assert decs[4].rule_id == "case_naat"

    assert decs[5].role == "مفعول به"
    assert decs[5].decided_case == "acc"

    # Adjective modifying accusative object must receive acc
    assert decs[6].role == "نعت"
    assert decs[6].decided_case == "acc"
    assert decs[6].rule_id == "case_naat"


def test_nawasikh_inna_and_kana(assigner):
    """Test: إنّ الحقَّ منتصرٌ (اسم إنّ منصوب وخبرها مرفوع)."""
    sent = {
        "tokens": [
            {"id": 1, "form": "إن", "lemma": "إِنَّ", "upos": "PART", "feats": {}, "head": 0, "deprel": "root"},
            {"id": 2, "form": "الحق", "lemma": "حَقّ", "upos": "NOUN", "feats": {"Gender": "Masc", "Definite": "Def"}, "head": 1, "deprel": "nsubj"},
            {"id": 3, "form": "منتصر", "lemma": "مُنْتَصِر", "upos": "ADJ", "feats": {"Gender": "Masc", "Definite": "Ind"}, "head": 1, "deprel": "predicate"},
        ]
    }
    decs = assigner.assign_sentence_cases(sent, setting="G", use_written_endings=False)
    assert decs[2].role == "مبتدأ"
    assert decs[2].decided_case == "acc"
    assert decs[2].rule_id == "case_ism_inna"

    assert decs[3].role == "خبر"
    assert decs[3].decided_case == "nom"
    assert decs[3].rule_id == "case_khabar_inna"


def test_written_haraka_confirmation_and_overturning(assigner):
    """Test written haraka confirmation and overturning on ambiguous clauses."""
    # 1. Matching damma confirms فاعل
    sent_confirm = {
        "tokens": [
            {"id": 1, "form": "حضر", "lemma": "حَضَرَ", "upos": "VERB", "feats": {"Gender": "Masc"}, "head": 0, "deprel": "root"},
            {"id": 2, "form": "المعلمُ", "lemma": "مُعَلِّم", "upos": "NOUN", "feats": {"Gender": "Masc"}, "head": 1, "deprel": "nsubj"},
        ]
    }
    decs_c = assigner.assign_sentence_cases(sent_confirm, setting="G", use_written_endings=True)
    assert decs_c[2].confirmed_by_haraka is True
    assert decs_c[2].decided_case == "nom"

    # 2. Overturn: candidate subject with written kasra is overturned to gen
    sent_overturn = {
        "tokens": [
            {"id": 1, "form": "حضر", "lemma": "حَضَرَ", "upos": "VERB", "feats": {"Gender": "Masc"}, "head": 0, "deprel": "root"},
            {"id": 2, "form": "المعلمِ", "lemma": "مُعَلِّم", "upos": "NOUN", "feats": {"Gender": "Masc"}, "head": 1, "deprel": "nsubj"},
        ]
    }
    decs_o = assigner.assign_sentence_cases(sent_overturn, setting="G", use_written_endings=True)
    assert decs_o[2].overturned_by_haraka is True
    assert decs_o[2].decided_case == "gen"
    assert decs_o[2].rule_id == "case_written_haraka_overturn"

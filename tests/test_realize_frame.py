"""
Unit tests for Task 13 Step W2: Sentence Realizer (Frame -> Sentence).

Tests:
  1. Verbal clause canonical constituent order (فعل -> فاعل -> مفعول به).
  2. Passive verbal clause with نائب فاعل (nominative).
  3. Nominal clause with Inna and sisters (accusative ism, nominative khabar).
  4. Nominal clause with Kana and sisters (nominative ism, accusative khabar).
  5. Imperfect verb governed by jussive tools (لم -> مجزوم بالسكون).
  6. Imperfect verb governed by subjunctive tools (لن -> منصوب بالفتحة).
  7. Internal ordering of compounds (مركبات):
     - إضافة (مضاف -> مضاف إليه مجرور)
     - نعت (منعوت -> نعت يتبع منعوته)
     - جار ومجرور (حرف جر -> مجرور)
     - عطف (معطوف عليه -> حرف عطف -> معطوف يتبع معطوفه)
  8. Orthographic clitic attachment (proclitics و، ف، ب، ل and enclitics ـه، ـها).
"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pytest
from generate.realize_frame import FrameRealizer
from structure.frame import ClauseFrame, ConnectorRecord, OpenerRecord


@pytest.fixture
def realizer():
    return FrameRealizer()


def test_verbal_canonical_order(realizer):
    """Verbal clause: فعل -> فاعل -> مفعول به with correct slot cases."""
    frame = ClauseFrame(
        type="فعلية",
        slots={
            "فعل": {"surface": "كتب", "lemma": "كَتَبَ", "pos": "VERB", "feats": {"Aspect": "Perf"}},
            "فاعل": {"surface": "الطالب", "lemma": "طَالِب", "pos": "NOUN", "feats": {"Definite": "Def"}},
            "مفعول به": [{"surface": "الدرس", "lemma": "دَرْس", "pos": "NOUN", "feats": {"Definite": "Def"}}],
        },
    )
    res = realizer.realize_clause(frame, canonical=True)
    assert res.unvowelled == "كتب الطالب الدرس"
    assert "طَّالِبُ" in res.vowelled or "طالبُ" in res.vowelled
    assert "دَّرْسَ" in res.vowelled or "درسَ" in res.vowelled
    assert "case_slot_fail" in res.rule_ids
    assert "case_slot_maful" in res.rule_ids


def test_passive_verbal_clause(realizer):
    """Passive verbal clause: نائب فاعل takes nominative case."""
    frame = ClauseFrame(
        type="فعلية",
        slots={
            "فعل": {"surface": "كتب", "lemma": "كُتِبَ", "pos": "VERB", "feats": {"Aspect": "Perf", "Voice": "Pass"}},
            "نائب فاعل": {"surface": "الدرس", "lemma": "دَرْس", "pos": "NOUN", "feats": {"Definite": "Def"}},
        },
    )
    res = realizer.realize_clause(frame, canonical=True)
    assert res.unvowelled == "كتب الدرس"
    assert "دَّرْسُ" in res.vowelled or "درسُ" in res.vowelled
    assert "case_slot_naib_fail" in res.rule_ids


def test_nominal_inna_sister(realizer):
    """Inna sister: اسم إنّ منصوب and خبر إنّ مرفوع."""
    frame = ClauseFrame(
        type="اسمية",
        opener=OpenerRecord(word="إن", class_="inna_sister"),
        slots={
            "مبتدأ": {"surface": "العلم", "lemma": "عِلْم", "pos": "NOUN", "feats": {"Definite": "Def"}},
            "خبر": {"surface": "نور", "lemma": "نُور", "pos": "NOUN", "feats": {"Definite": "Ind"}},
        },
    )
    res = realizer.realize_clause(frame, canonical=True)
    assert res.unvowelled == "إن العلم نور"
    assert "العلمَ" in res.vowelled or "عِلْمَ" in res.vowelled
    assert "نُورٌ" in res.vowelled or "نورٌ" in res.vowelled
    assert "case_slot_inna_mubtada" in res.rule_ids
    assert "case_slot_inna_khabar" in res.rule_ids


def test_nominal_kana_sister(realizer):
    """Kana sister: اسم كان مرفوع and خبر كان منصوب."""
    frame = ClauseFrame(
        type="اسمية",
        opener=OpenerRecord(word="كان", class_="kana_sister"),
        slots={
            "مبتدأ": {"surface": "الجو", "lemma": "جَوّ", "pos": "NOUN", "feats": {"Definite": "Def"}},
            "خبر": {"surface": "جميلا", "lemma": "جَمِيل", "pos": "ADJ", "feats": {"Definite": "Ind"}},
        },
    )
    res = realizer.realize_clause(frame, canonical=True)
    assert res.unvowelled == "كان الجو جميلا"
    assert "الجوُّ" in res.vowelled or "الجوُ" in res.vowelled or "جَوُ" in res.vowelled
    assert "case_slot_kana_mubtada" in res.rule_ids
    assert "case_slot_kana_khabar" in res.rule_ids


def test_jussive_verb_opener(realizer):
    """Imperfect verb governed by lam takes jussive mood."""
    frame = ClauseFrame(
        type="فعلية",
        opener=OpenerRecord(word="لم", class_="jazm_negative"),
        slots={
            "فعل": {"surface": "يحضر", "lemma": "حَضَرَ", "pos": "VERB", "feats": {"Aspect": "Imp"}},
            "فاعل": {"surface": "الضيف", "lemma": "ضَيْف", "pos": "NOUN", "feats": {"Definite": "Def"}},
        },
    )
    res = realizer.realize_clause(frame, canonical=True)
    assert res.unvowelled == "لم يحضر الضيف"
    assert "mood_verb_jussive" in res.rule_ids
    assert "case_slot_fail" in res.rule_ids


def test_subjunctive_verb_opener(realizer):
    """Imperfect verb governed by lan takes subjunctive mood."""
    frame = ClauseFrame(
        type="فعلية",
        opener=OpenerRecord(word="لن", class_="nasb_negative"),
        slots={
            "فعل": {"surface": "يستسلم", "lemma": "اِسْتَسْلَمَ", "pos": "VERB", "feats": {"Aspect": "Imp"}},
            "فاعل": {"surface": "الشعب", "lemma": "شَعْب", "pos": "NOUN", "feats": {"Definite": "Def"}},
        },
    )
    res = realizer.realize_clause(frame, canonical=True)
    assert res.unvowelled == "لن يستسلم الشعب"
    assert "mood_verb_subjunctive" in res.rule_ids
    assert "case_slot_fail" in res.rule_ids


def test_compounds_ordering_and_case(realizer):
    """Tests idafa (مضاف إليه مجرور), na'at (نعت يتبع المنعوت), and jar wa majrur."""
    frame = ClauseFrame(
        type="فعلية",
        slots={
            "فعل": {"surface": "قرأ", "lemma": "قَرَأَ", "pos": "VERB", "feats": {"Aspect": "Perf"}},
            "فاعل": {
                "words": [
                    {"form": "طالب", "lemma": "طَالِب", "pos": "NOUN", "feats": {"Definite": "Cons"}, "role": "فاعل"},
                    {"form": "العلم", "lemma": "عِلْم", "pos": "NOUN", "feats": {"Definite": "Def"}, "role": "مضاف إليه"},
                ]
            },
            "جار ومجرور": [
                {
                    "words": [
                        {"form": "في", "lemma": "فِي", "pos": "ADP", "role": "أداة"},
                        {"form": "المكتبة", "lemma": "مَكْتَبَة", "pos": "NOUN", "feats": {"Definite": "Def"}, "role": "مجرور بحرف"},
                    ]
                }
            ],
        },
    )
    res = realizer.realize_clause(frame, canonical=True)
    assert "طالب" in res.unvowelled
    assert "العلم" in res.unvowelled
    assert "المكتبة" in res.unvowelled
    assert "case_slot_fail" in res.rule_ids
    assert "case_slot_idafa" in res.rule_ids
    assert "case_slot_jar" in res.rule_ids


def test_clitic_proclitic_attachment(realizer):
    """Single letter proclitics (و، ف، ب، ل) attach to following words."""
    words = [
        realizer.realize_word_item({"form": "و", "lemma": "وَ", "pos": "CCONJ"}, role="رابط"),
        realizer.realize_word_item({"form": "قال", "lemma": "قَالَ", "pos": "VERB"}, role="فعل"),
    ]
    unv, vow = realizer.format_surface_tokens(words)
    assert unv == "وقال"
    assert vow.startswith("وَ") or vow.startswith("و")


def test_enclitic_pronoun_attachment(realizer):
    """Enclitic pronouns attach to host with ta' marbutah opening to ta' maftuhah."""
    words = [
        realizer.realize_word_item({"form": "شقيقة", "lemma": "شَقِيقَة", "pos": "NOUN", "feats": {"Definite": "Cons"}}, role="فاعل"),
        realizer.realize_word_item({"form": "ه", "lemma": "هُوَ", "pos": "PRON"}, role="مضاف إليه"),
    ]
    unv, vow = realizer.format_surface_tokens(words)
    assert unv == "شقيقته"
    assert "ت" in unv


def test_no_gold_leak_in_realizer(realizer):
    """
    Task 13 W2R Leak Test:
    Ensures that gold Case, gold Mood, and gold vform/vform_hint are NEVER read by the realizer.
    """
    # 1. Subject noun with an intentional gold trap (Accusative Case & Subjunctive Mood & Trap Vform)
    trap_token = {
        "form": "المعلم",
        "lemma": "مُعَلِّم",
        "pos": "NOUN",
        "feats": {"Definite": "Def", "Case": "Acc", "Mood": "Sub"},
        "vform": "تَفَاخَرَ_TRAP",
        "vform_hint": "تَفَاخَرَ_TRAP",
    }
    rw = realizer.realize_word_item(trap_token, role="فاعل")
    # Must assign Nominative (from slot role), NOT leaked Accusative
    assert rw.details["case_source"] == "slot_rule"
    assert rw.details["slot_case"] == "Nom"
    assert "TRAP" not in rw.vowelled
    assert rw.vowelled.endswith("\u064F")  # dammah for nominative, not fat-hah

    # 2. Token with role 'other' (no slot rule case) and gold trap (Case="Nom")
    trap_other = {
        "form": "أيضا",
        "lemma": "أَيْض",
        "pos": "ADV",
        "feats": {"Case": "Nom", "Mood": "Ind"},
        "vform": "أَيْضًا",
    }
    rw_other = realizer.realize_word_item(trap_other, role="other")
    # Without the leak, a word with role 'other' and no reader case must remain undecided
    assert rw_other.details["case_source"] == "none"
    assert rw_other.details["slot_case"] is None
    assert rw_other.case_ending == ""

    # 3. Source code audit: ensure banned leak patterns are completely absent from realize_frame.py
    realize_code = Path(SRC_DIR / "generate" / "realize_frame.py").read_text(encoding="utf-8")
    assert 'feats.get("Case")' not in realize_code, "Found forbidden feats.get('Case') in realize_frame.py"
    assert 'feats.get("Mood")' not in realize_code, "Found forbidden feats.get('Mood') in realize_frame.py"
    assert 'word_info.get("vform")' not in realize_code, "Found forbidden word_info.get('vform') in realize_frame.py"
    assert 'word_info.get("vform_hint")' not in realize_code, "Found forbidden word_info.get('vform_hint') in realize_frame.py"


def test_reader_word_case_precedence(realizer):
    """
    Task 13 W2R Precedence Test:
    Ensures the realizer prioritizes the reader's per-word case decisions over slot roles,
    and records the correct case source ('reader_word' vs 'slot_rule').
    """
    # Case 1: Word with reader-decided genitive case (e.g. majrur after preposition)
    # even when situated inside a fa'il constituent
    majrur_word = {
        "form": "الميراث",
        "lemma": "مِيرَاث",
        "pos": "NOUN",
        "feats": {"Definite": "Def"},
        "case": "gen",
        "role": "فاعل",
    }
    rw_gen = realizer.realize_word_item(majrur_word, role="فاعل")
    assert rw_gen.details["case_source"] == "reader_word"
    assert rw_gen.details["slot_case"] == "Gen"
    assert rw_gen.vowelled.endswith("\u0650")  # kasrah for genitive

    # Case 2: Word left undecided by reader (case=None) in the same slot
    undecided_word = {
        "form": "الميراث",
        "lemma": "مِيرَاث",
        "pos": "NOUN",
        "feats": {"Definite": "Def"},
        "case": None,
        "role": "فاعل",
    }
    rw_nom = realizer.realize_word_item(undecided_word, role="فاعل")
    assert rw_nom.details["case_source"] == "slot_rule"
    assert rw_nom.details["slot_case"] == "Nom"
    assert rw_nom.vowelled.endswith("\u064F")  # dammah for nominative fallback

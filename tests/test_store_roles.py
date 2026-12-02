"""
Unit and Regression Tests for Store Event and Role Construction (Task 19R2 Step 2).

Tests all 25 rows from the Task 19R2 expected outputs table:
R1-R10 compliance:
  - R1: Works from the reader's slots (never guesses from word position).
  - R2: Clause split at verb (SVO pre-verbal mubtada -> Description + Event with khabar_of link).
  - R3: Arguments are whole noun phrases with head and typed parts.
  - R4: Prepositions detected via analysis, not spelling prefixes.
  - R5: Pronouns as arguments (hidden subject, attached object).
  - R6: Voice & verb types (passive, copulas, inna, verbs of saying + content, aspectual verbs).
  - R7: Coordination (nouns joined by و/أو; clauses joined by و/ثم).
  - R8: Non-receivers (حال, ظرف, تمييز, مفعول مطلق, numbers).
  - R9: Relative clauses (الذي/التي linked relative with doer = antecedent).
  - R10: Explicit reasons, ambiguous order flags.
"""

import sys
from pathlib import Path
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camel_tools.utils.dediac import dediac_ar

from store.builder import StoreBuilder
from structure.parse_frames import SentenceParser


@pytest.fixture(scope="module")
def builder():
    parser = SentenceParser()
    return StoreBuilder(parser=parser)


def test_row_1_basic_vso(builder):
    # كتبَ الطالبُ الدرسَ
    store = builder.build_paragraph_store(["كتبَ الطالبُ الدرسَ"], paragraph_id="p1")
    assert len(store.events) == 1
    ev = store.events[0]
    assert dediac_ar(ev.verb.surface) == "كتب"
    assert ev.doer is not None
    assert dediac_ar(ev.doer.head) == "الطالب"
    assert ev.receiver is not None
    assert dediac_ar(ev.receiver.head) == "الدرس"


def test_row_2_vso_with_naat(builder):
    # كتبَ الطالبُ الجميلُ الدرسَ
    store = builder.build_paragraph_store(["كتبَ الطالبُ الجميلُ الدرسَ"], paragraph_id="p2")
    assert len(store.events) == 1
    ev = store.events[0]
    assert dediac_ar(ev.verb.surface) == "كتب"
    assert ev.doer is not None
    assert dediac_ar(ev.doer.head) == "الطالب"
    assert "الجميل" in dediac_ar(ev.doer.span)
    assert any(p.get("type") == "naat" for p in ev.doer.parts)
    assert ev.receiver is not None
    assert dediac_ar(ev.receiver.head) == "الدرس"


def test_row_3_svo_split_at_verb(builder):
    # الطالبُ كتبَ الدرسَ
    store = builder.build_paragraph_store(["الطالبُ كتبَ الدرسَ"], paragraph_id="p3")
    assert len(store.descriptions) == 1
    assert len(store.events) == 1
    desc = store.descriptions[0]
    ev = store.events[0]

    assert dediac_ar(desc.mubtada.head) == "الطالب"
    assert desc.khabar.get("type") == "event_ref"

    assert dediac_ar(ev.verb.surface) == "كتب"
    assert ev.doer is not None
    assert dediac_ar(ev.doer.head) == "الطالب"
    assert "subject_before_verb" in ev.doer.flags
    assert ev.receiver is not None
    assert dediac_ar(ev.receiver.head) == "الدرس"

    # khabar_of link
    assert any(l.type == "khabar_of" and l.from_id == desc.id and l.to_id == ev.id for l in store.links)


def test_row_4_qad_particle(builder):
    # قد كتبَ الطالبُ الدرسَ
    store = builder.build_paragraph_store(["قد كتبَ الطالبُ الدرسَ"], paragraph_id="p4")
    assert len(store.events) == 1
    ev = store.events[0]
    assert dediac_ar(ev.verb.surface) == "كتب"
    assert "قد" in ev.verb.markers or ev.verb.aspect == "qad"
    assert dediac_ar(ev.doer.head) == "الطالب"
    assert dediac_ar(ev.receiver.head) == "الدرس"


def test_row_5_lam_negation(builder):
    # لم يكتبْ الطالبُ الدرسَ
    store = builder.build_paragraph_store(["لم يكتبْ الطالبُ الدرسَ"], paragraph_id="p5")
    assert len(store.events) == 1
    ev = store.events[0]
    assert dediac_ar(ev.verb.surface) == "يكتب"
    assert ev.verb.negation is True
    assert ev.verb.tense == "past"
    assert dediac_ar(ev.doer.head) == "الطالب"
    assert dediac_ar(ev.receiver.head) == "الدرس"


def test_row_6_future_particle(builder):
    # سيكتبُ الطالبُ الدرسَ
    store = builder.build_paragraph_store(["سيكتبُ الطالبُ الدرسَ"], paragraph_id="p6")
    assert len(store.events) == 1
    ev = store.events[0]
    assert "يكتب" in dediac_ar(ev.verb.surface)
    assert ev.verb.tense == "future"
    assert dediac_ar(ev.doer.head) == "الطالب"
    assert dediac_ar(ev.receiver.head) == "الدرس"


def test_row_7_idafa_doer_and_spelling_filter(builder):
    # زارَ رئيسُ الوزراءِ لبنانَ
    store = builder.build_paragraph_store(["زارَ رئيسُ الوزراءِ لبنانَ"], paragraph_id="p7")
    assert len(store.events) == 1
    ev = store.events[0]
    assert dediac_ar(ev.verb.surface) == "زار"
    assert ev.doer is not None
    assert dediac_ar(ev.doer.head) == "رئيس"
    assert "الوزراء" in dediac_ar(ev.doer.span)
    assert any(p.get("type") == "idafa" for p in ev.doer.parts)
    # R4: Lebanon must NOT be dropped by spelling prefix 'ل'
    assert ev.receiver is not None
    assert dediac_ar(ev.receiver.head) == "لبنان"


def test_row_8_idafa_chain_and_naat(builder):
    # زارَ رئيسُ مجلسِ الوزراءِ الجديدُ بيروتَ
    store = builder.build_paragraph_store(["زارَ رئيسُ مجلسِ الوزراءِ الجديدُ بيروتَ"], paragraph_id="p8")
    assert len(store.events) == 1
    ev = store.events[0]
    assert dediac_ar(ev.verb.surface) == "زار"
    assert ev.doer is not None
    assert dediac_ar(ev.doer.head) == "رئيس"
    assert "مجلس" in dediac_ar(ev.doer.span)
    assert "الوزراء" in dediac_ar(ev.doer.span)
    assert "الجديد" in dediac_ar(ev.doer.span)
    assert any(p.get("type") == "naat" for p in ev.doer.parts)
    # R4: Beirut must NOT be dropped by spelling prefix 'ب'
    assert ev.receiver is not None
    assert dediac_ar(ev.receiver.head) == "بيروت"


def test_row_9_bayt_not_dropped(builder):
    # دخلَ الرجلُ البيتَ
    store = builder.build_paragraph_store(["دخلَ الرجلُ البيتَ"], paragraph_id="p9")
    assert len(store.events) == 1
    ev = store.events[0]
    assert dediac_ar(ev.verb.surface) == "دخل"
    assert dediac_ar(ev.doer.head) == "الرجل"
    # R4: al-Bayt must NOT be dropped for starting with 'ب'
    assert ev.receiver is not None
    assert dediac_ar(ev.receiver.head) == "البيت"


def test_row_10_attached_object_pronoun(builder):
    # كتبَهُ الطالبُ
    store = builder.build_paragraph_store(["كتبَهُ الطالبُ"], paragraph_id="p10")
    assert len(store.events) == 1
    ev = store.events[0]
    assert "كتب" in dediac_ar(ev.verb.surface)
    assert dediac_ar(ev.doer.head) == "الطالب"
    # R5: Attached object pronoun
    assert ev.receiver is not None
    assert ev.receiver.pronoun is not None
    assert ev.receiver.pronoun.get("person") == "3"


def test_row_11_hidden_subject(builder):
    # كتبَ الدرسَ
    store = builder.build_paragraph_store(["كتبَ الدرسَ"], paragraph_id="p11")
    assert len(store.events) == 1
    ev = store.events[0]
    assert dediac_ar(ev.verb.surface) == "كتب"
    # R5: Hidden subject (ضمير مستتر)
    assert ev.doer is not None
    assert ev.doer.pronoun is not None
    assert ev.doer.pronoun.get("pronoun") == "hidden"
    assert ev.doer.pronoun.get("person") == "3"
    assert ev.doer.pronoun.get("gender") == "m"
    assert ev.receiver is not None
    assert dediac_ar(ev.receiver.head) == "الدرس"


def test_row_12_passive_voice(builder):
    # كُتِبَ الدرسُ
    store = builder.build_paragraph_store(["كُتِبَ الدرسُ"], paragraph_id="p12")
    assert len(store.events) == 1
    ev = store.events[0]
    assert ev.verb.voice == "passive"
    # R6: Passive doer is None
    assert ev.doer is None
    # نائب فاعل is the receiver
    assert ev.receiver is not None
    assert dediac_ar(ev.receiver.head) == "الدرس"
    assert ev.receiver.grammar_role == "نائب فاعل"
    assert ev.receiver.meaning_role == "receiver"


def test_row_13_kana_description(builder):
    # كان الجوُّ بارداً
    store = builder.build_paragraph_store(["كان الجوُّ بارداً"], paragraph_id="p13")
    # R6: Copula is NOT an event; it's a DescriptionRecord
    assert len(store.events) == 0
    assert len(store.descriptions) == 1
    desc = store.descriptions[0]
    assert dediac_ar(desc.mubtada.head) == "الجو"
    assert desc.opener is not None
    assert "كان" in dediac_ar(desc.opener.get("surface", ""))


def test_row_14_inna_description(builder):
    # إنّ الطالبَ مجتهدٌ
    store = builder.build_paragraph_store(["إنّ الطالبَ مجتهدٌ"], paragraph_id="p14")
    # R6: Inna + nominal khabar is a DescriptionRecord
    assert len(store.events) == 0
    assert len(store.descriptions) == 1
    desc = store.descriptions[0]
    assert dediac_ar(desc.mubtada.head) == "الطالب"
    assert desc.opener is not None


def test_row_15_verbs_of_saying_content_link(builder):
    # قال الوزيرُ إنّ الوضعَ مستقرٌّ
    store = builder.build_paragraph_store(["قال الوزيرُ إنّ الوضعَ مستقرٌّ"], paragraph_id="p15")
    assert len(store.events) == 1
    assert len(store.descriptions) == 1
    ev = store.events[0]
    desc = store.descriptions[0]

    assert dediac_ar(ev.verb.surface) == "قال"
    assert dediac_ar(ev.doer.head) == "الوزير"
    # R6: Receiver is content link, not a word
    assert ev.receiver is None
    assert any(l.type == "content" and l.from_id == ev.id and l.to_id == desc.id for l in store.links)


def test_row_16_two_objects(builder):
    # أعطى المعلمُ الطالبَ كتاباً
    store = builder.build_paragraph_store(["أعطى المعلمُ الطالبَ كتاباً"], paragraph_id="p16")
    assert len(store.events) == 1
    ev = store.events[0]
    assert dediac_ar(ev.verb.surface) == "أعطى"
    assert dediac_ar(ev.doer.head) == "المعلم"
    # First object -> receiver
    assert ev.receiver is not None
    assert dediac_ar(ev.receiver.head) == "الطالب"
    # Second object -> second_object in other_slots (R6)
    assert any(s.meaning_role == "second_object" and "كتاب" in dediac_ar(s.head) for s in ev.other_slots)


def test_row_17_verb_plus_preposition(builder):
    # ذهبَ الطالبُ إلى المدرسةِ
    store = builder.build_paragraph_store(["ذهبَ الطالبُ إلى المدرسةِ"], paragraph_id="p17")
    assert len(store.events) == 1
    ev = store.events[0]
    assert dediac_ar(ev.verb.surface) == "ذهب"
    assert dediac_ar(ev.doer.head) == "الطالب"
    # R6: No direct object; goes to goal in other_slots
    assert ev.receiver is None
    assert any(s.meaning_role == "goal" and "المدرسة" in dediac_ar(s.head) for s in ev.other_slots)


def test_row_18_aspectual_verbs(builder):
    # بدأ الطالبُ يكتبُ الدرسَ
    store = builder.build_paragraph_store(["بدأ الطالبُ يكتبُ الدرسَ"], paragraph_id="p18")
    assert len(store.events) == 1
    ev = store.events[0]
    # R6: Second verb is the main verb; first is aspect
    assert dediac_ar(ev.verb.surface) == "يكتب"
    assert ev.verb.aspect == "begin"
    assert dediac_ar(ev.doer.head) == "الطالب"
    assert dediac_ar(ev.receiver.head) == "الدرس"


def test_row_19_coordinated_doer_atf(builder):
    # جاءَ الطالبُ والمعلمُ
    store = builder.build_paragraph_store(["جاءَ الطالبُ والمعلمُ"], paragraph_id="p19")
    assert len(store.events) == 1
    ev = store.events[0]
    assert dediac_ar(ev.verb.surface) == "جاء"
    assert ev.doer is not None
    assert dediac_ar(ev.doer.head) == "الطالب"
    # R7: Nouns joined by و/أو grouped with atf parts
    assert "المعلم" in dediac_ar(ev.doer.span)
    assert any(p.get("type") == "atf" for p in ev.doer.parts)
    assert ev.receiver is None


def test_row_20_coordinated_clauses_thumma(builder):
    # كتبَ الطالبُ الدرسَ ثم قرأهُ
    store = builder.build_paragraph_store(["كتبَ الطالبُ الدرسَ ثم قرأهُ"], paragraph_id="p20")
    assert len(store.events) == 2
    ev1, ev2 = store.events[0], store.events[1]

    assert dediac_ar(ev1.verb.surface) == "كتب"
    assert dediac_ar(ev1.doer.head) == "الطالب"
    assert dediac_ar(ev1.receiver.head) == "الدرس"

    assert "قرأ" in dediac_ar(ev2.verb.surface)
    assert ev2.doer is not None
    assert ev2.doer.pronoun is not None
    assert ev2.receiver is not None
    assert ev2.receiver.pronoun is not None

    # R7: Link 'then' connecting ev2 -> ev1
    assert any(l.type == "then" for l in store.links)


def test_row_21_hal_not_receiver(builder):
    # جاءَ الطالبُ مسرعاً
    store = builder.build_paragraph_store(["جاءَ الطالبُ مسرعاً"], paragraph_id="p21")
    assert len(store.events) == 1
    ev = store.events[0]
    assert dediac_ar(ev.verb.surface) == "جاء"
    assert dediac_ar(ev.doer.head) == "الطالب"
    # R8: حال is NOT a receiver!
    assert ev.receiver is None
    assert any(s.meaning_role in ("hal", "manner") and "مسرع" in dediac_ar(s.head) for s in ev.other_slots)


def test_row_22_relative_clause(builder):
    # رأيتُ الرجلَ الذي كتبَ الرسالةَ
    store = builder.build_paragraph_store(["رأيتُ الرجلَ الذي كتبَ الرسالةَ"], paragraph_id="p22")
    assert len(store.events) == 2
    ev1, ev2 = store.events[0], store.events[1]

    # Main event
    assert "رأى" in dediac_ar(ev1.verb.surface) or "رأيت" in dediac_ar(ev1.verb.surface)
    assert dediac_ar(ev1.receiver.head) == "الرجل"

    # Relative event
    assert dediac_ar(ev2.verb.surface) == "كتب"
    # R9: Relative clause doer is the antecedent (الرجل)
    assert ev2.doer is not None
    assert dediac_ar(ev2.doer.head) == "الرجل"
    assert "relative" in ev2.doer.flags
    assert dediac_ar(ev2.receiver.head) == "الرسالة"

    # Relative link
    assert any(l.type == "relative" for l in store.links)


def test_row_23_number_counted_noun(builder):
    # اشترى الطالبُ ثلاثةَ كتبٍ
    store = builder.build_paragraph_store(["اشترى الطالبُ ثلاثةَ كتبٍ"], paragraph_id="p23")
    assert len(store.events) == 1
    ev = store.events[0]
    assert dediac_ar(ev.verb.surface) == "اشترى"
    assert dediac_ar(ev.doer.head) == "الطالب"
    # R8: Number modifies counted noun; receiver head is كتب, number is ثلاثة
    assert ev.receiver is not None
    assert dediac_ar(ev.receiver.head) == "كتب"
    assert any(p.get("type") == "number" for p in ev.receiver.parts)


def test_row_24_indeclinable_ambiguous_order(builder):
    # ضربَ موسى عيسى
    store = builder.build_paragraph_store(["ضربَ موسى عيسى"], paragraph_id="p24")
    assert len(store.events) == 1
    ev = store.events[0]
    assert dediac_ar(ev.verb.surface) == "ضرب"
    assert ev.doer is not None
    assert dediac_ar(ev.doer.head) == "موسى"
    # R10: Ambiguous order flag
    assert "ambiguous_order" in ev.doer.flags
    assert ev.receiver is not None
    assert dediac_ar(ev.receiver.head) == "عيسى"


def test_row_25_organization_complex_np(builder):
    # وزارت منظمةُ الصحةِ العالميةُ لبنانَ
    store = builder.build_paragraph_store(["وزارت منظمةُ الصحةِ العالميةُ لبنانَ"], paragraph_id="p25")
    assert len(store.events) == 1
    ev = store.events[0]
    assert "زار" in dediac_ar(ev.verb.surface)
    assert ev.doer is not None
    assert dediac_ar(ev.doer.head) == "منظمة"
    assert "الصحة" in dediac_ar(ev.doer.span)
    assert "العالمية" in dediac_ar(ev.doer.span)
    assert any(p.get("type") == "idafa" for p in ev.doer.parts)
    assert any(p.get("type") == "naat" and p.get("target") == "منظمة" for p in ev.doer.parts)
    assert ev.receiver is not None
    assert dediac_ar(ev.receiver.head) == "لبنان"


# -----------------------------------------------------------------------------
# Task 19R3 Regression Tests (Plain Text / Setting C Failure Types)
# -----------------------------------------------------------------------------

def test_19r3_svo_with_inna_particle(builder):
    # ان المناسبة تستحق العناء -> mubtada is المناسبة, not ان
    store = builder.build_paragraph_store(["ان المناسبة تستحق العناء"], paragraph_id="p_inna")
    assert len(store.events) == 1
    ev = store.events[0]
    assert dediac_ar(ev.verb.surface) == "تستحق"
    assert ev.doer is not None
    assert dediac_ar(ev.doer.head) == "المناسبة"


def test_19r3_fronted_prepositional_phrase(builder):
    # سقط ل هم قتلى -> overt subject is قتلى despite fronted PP
    store = builder.build_paragraph_store(["و سقط لهم قتلى"], paragraph_id="p_fronted_pp")
    assert len(store.events) == 1
    ev = store.events[0]
    assert dediac_ar(ev.verb.surface) == "سقط"
    assert ev.doer is not None
    assert dediac_ar(ev.doer.head) == "قتلى"


def test_19r3_parenthetical_appositive_exclusion(builder):
    # غادر كنت ( 45 عاما ) مساء الاربعاء -> doer is كنت, not parenthetical عاما
    store = builder.build_paragraph_store(["غادر كنت ( 45 عاما ) مساء الاربعاء"], paragraph_id="p_paren")
    assert len(store.events) == 1
    ev = store.events[0]
    assert dediac_ar(ev.verb.surface) == "غادر"
    assert ev.doer is not None
    assert dediac_ar(ev.doer.head) != "عاما"


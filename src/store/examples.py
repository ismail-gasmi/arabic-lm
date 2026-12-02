"""
Ten Hand-Built Example Arabic Paragraph Stores (Task 19 Step S1).

Demonstrates the 4 store lists (events, descriptions, entities, links)
across diverse Arabic syntactic structures:
  1. Transitive action with instruments and destinations.
  2. Nominal descriptions with coordinated attributes.
  3. Passive construction: grammar role is نائب فاعل, meaning role is receiver.
  4. Copular description with كان (stored as description, not event).
  5. Inna particle constructions (إنّ ولكنّ).
  6. Embedded verbal sentence as khabar (محمدٌ يقرأُ الكتابَ) with `khabar_of` link.
  7. Event sequence with sequential conjunctions (فـ and ثم).
  8. Intransitive verb with temporal and locative circumstantials.
  9. Coordination of multiple entities in the receiver slot.
  10. Relative clause construction (الذي) linking event to entity.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import List

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from store.schema import (
    DescriptionRecord,
    EntityMentionRef,
    EntityRecord,
    EventRecord,
    LinkRecord,
    ParagraphStore,
    SlotEntityMention,
    VerbRecord,
)

STORE_EXAMPLES_JSON = Path(__file__).resolve().parent / "example_stores.json"


def build_10_example_stores() -> List[ParagraphStore]:
    stores: List[ParagraphStore] = []

    # -------------------------------------------------------------
    # Example 1: Transitive action with instruments and destinations
    # كتبَ الكاتبُ الرسالةَ بالقلمِ. وأرسلَ الرسالةَ إلى الوزيرِ في الصباحِ.
    # -------------------------------------------------------------
    s1 = ParagraphStore(
        id="store_ex_01",
        text="كتبَ الكاتبُ الرسالةَ بالقلمِ. وأرسلَ الرسالةَ إلى الوزيرِ في الصباحِ.",
        events=[
            EventRecord(
                id="ev_1_1",
                sent_id=1,
                clause_span="كتب الكاتب الرسالة بالقلم",
                verb=VerbRecord(surface="كتبَ", tense="past", negation=False, voice="active", root="ك.ت.ب", pattern="فَعَلَ"),
                doer=SlotEntityMention(surface="الكاتبُ", grammar_role="فاعل", meaning_role="doer", entity_id="ent_1_1", case="nom"),
                receiver=SlotEntityMention(surface="الرسالةَ", grammar_role="مفعول به", meaning_role="receiver", entity_id="ent_1_2", case="acc"),
                other_slots=[SlotEntityMention(surface="بالقلمِ", grammar_role="مجرور بحرف", meaning_role="instrument", entity_id="ent_1_3", case="gen")],
                confidence=1.0,
            ),
            EventRecord(
                id="ev_1_2",
                sent_id=2,
                clause_span="أرسل الرسالة إلى الوزير في الصباح",
                verb=VerbRecord(surface="أرسلَ", tense="past", negation=False, voice="active", root="ر.س.ل", pattern="أَفْعَلَ"),
                doer=SlotEntityMention(surface="الكاتبُ", grammar_role="فاعل", meaning_role="doer", entity_id="ent_1_1", case="nom"),
                receiver=SlotEntityMention(surface="الرسالةَ", grammar_role="مفعول به", meaning_role="receiver", entity_id="ent_1_2", case="acc"),
                other_slots=[
                    SlotEntityMention(surface="إلى الوزيرِ", grammar_role="مجرور بحرف", meaning_role="destination", entity_id="ent_1_4", case="gen"),
                    SlotEntityMention(surface="في الصباحِ", grammar_role="مجرور بحرف", meaning_role="time", entity_id=None, case="gen"),
                ],
                confidence=1.0,
            ),
        ],
        entities=[
            EntityRecord(
                id="ent_1_1", head_word="الكاتب", clean_word="الكاتب", root="ك.ت.ب", lemma="كاتب", definiteness="definite", gender="m", number="s",
                mentions=[
                    EntityMentionRef(sent_id=1, record_id="ev_1_1", grammar_role="فاعل", meaning_role="doer", surface="الكاتبُ"),
                    EntityMentionRef(sent_id=2, record_id="ev_1_2", grammar_role="فاعل", meaning_role="doer", surface="الكاتبُ"),
                ],
            ),
            EntityRecord(
                id="ent_1_2", head_word="الرسالة", clean_word="الرسالة", root="ر.س.ل", lemma="رسالة", definiteness="definite", gender="f", number="s",
                mentions=[
                    EntityMentionRef(sent_id=1, record_id="ev_1_1", grammar_role="مفعول به", meaning_role="receiver", surface="الرسالةَ"),
                    EntityMentionRef(sent_id=2, record_id="ev_1_2", grammar_role="مفعول به", meaning_role="receiver", surface="الرسالةَ"),
                ],
            ),
            EntityRecord(
                id="ent_1_3", head_word="القلم", clean_word="القلم", root="ق.ل.م", lemma="قلم", definiteness="definite", gender="m", number="s",
                mentions=[EntityMentionRef(sent_id=1, record_id="ev_1_1", grammar_role="مجرور بحرف", meaning_role="instrument", surface="بالقلمِ")],
            ),
            EntityRecord(
                id="ent_1_4", head_word="الوزير", clean_word="الوزير", root="و.ز.ر", lemma="وزير", definiteness="definite", gender="m", number="s",
                mentions=[EntityMentionRef(sent_id=2, record_id="ev_1_2", grammar_role="مجرور بحرف", meaning_role="destination", surface="إلى الوزيرِ")],
            ),
        ],
        links=[LinkRecord(id="link_1_1", from_id="ev_1_2", to_id="ev_1_1", type="and", confidence=1.0)],
    )
    stores.append(s1)

    # -------------------------------------------------------------
    # Example 2: Nominal descriptions with coordinated attributes
    # الجامعةُ قديمةٌ. ومكتبتُها واسعةٌ.
    # -------------------------------------------------------------
    s2 = ParagraphStore(
        id="store_ex_02",
        text="الجامعةُ قديمةٌ. ومكتبتُها واسعةٌ.",
        descriptions=[
            DescriptionRecord(
                id="desc_2_1",
                sent_id=1,
                clause_span="الجامعة قديمة",
                mubtada=SlotEntityMention(surface="الجامعةُ", grammar_role="مبتدأ", meaning_role="topic", entity_id="ent_2_1", case="nom"),
                khabar={"type": "slot", "surface": "قديمةٌ", "grammar_role": "خبر", "meaning_role": "attribute", "case": "nom"},
                confidence=1.0,
            ),
            DescriptionRecord(
                id="desc_2_2",
                sent_id=2,
                clause_span="ومكتبتها واسعة",
                mubtada=SlotEntityMention(surface="مكتبتُها", grammar_role="مبتدأ", meaning_role="topic", entity_id="ent_2_2", case="nom"),
                khabar={"type": "slot", "surface": "واسعةٌ", "grammar_role": "خبر", "meaning_role": "attribute", "case": "nom"},
                confidence=1.0,
            ),
        ],
        entities=[
            EntityRecord(id="ent_2_1", head_word="الجامعة", clean_word="الجامعة", root="ج.م.ع", lemma="جامعة", definiteness="definite", gender="f", number="s", mentions=[EntityMentionRef(sent_id=1, record_id="desc_2_1", grammar_role="مبتدأ", meaning_role="topic", surface="الجامعةُ")]),
            EntityRecord(id="ent_2_2", head_word="المكتبة", clean_word="المكتبة", root="ك.ت.ب", lemma="مكتبة", definiteness="construct", gender="f", number="s", mentions=[EntityMentionRef(sent_id=2, record_id="desc_2_2", grammar_role="مبتدأ", meaning_role="topic", surface="مكتبتُها")]),
        ],
        links=[LinkRecord(id="link_2_1", from_id="desc_2_2", to_id="desc_2_1", type="and", confidence=1.0)],
    )
    stores.append(s2)

    # -------------------------------------------------------------
    # Example 3: Passive construction (نائب فاعل = receiver)
    # كُتِبَ الدرسُ بعنايةٍ. وشُرِحَتِ المسألةُ للطلابِ.
    # -------------------------------------------------------------
    s3 = ParagraphStore(
        id="store_ex_03",
        text="كُتِبَ الدرسُ بعنايةٍ. وشُرِحَتِ المسألةُ للطلابِ.",
        events=[
            EventRecord(
                id="ev_3_1",
                sent_id=1,
                clause_span="كتب الدرس بعناية",
                verb=VerbRecord(surface="كُتِبَ", tense="past", negation=False, voice="passive", root="ك.ت.ب", pattern="فُعِلَ"),
                doer=None,
                receiver=SlotEntityMention(surface="الدرسُ", grammar_role="نائب فاعل", meaning_role="receiver", entity_id="ent_3_1", case="nom"),
                other_slots=[SlotEntityMention(surface="بعنايةٍ", grammar_role="مجرور بحرف", meaning_role="manner", entity_id=None, case="gen")],
                confidence=1.0,
            ),
            EventRecord(
                id="ev_3_2",
                sent_id=2,
                clause_span="شرحت المسألة للطلاب",
                verb=VerbRecord(surface="شُرِحَتِ", tense="past", negation=False, voice="passive", root="ش.ر.ح", pattern="فُعِلَتْ"),
                doer=None,
                receiver=SlotEntityMention(surface="المسألةُ", grammar_role="نائب فاعل", meaning_role="receiver", entity_id="ent_3_2", case="nom"),
                other_slots=[SlotEntityMention(surface="للطلابِ", grammar_role="مجرور بحرف", meaning_role="recipient", entity_id="ent_3_3", case="gen")],
                confidence=1.0,
            ),
        ],
        entities=[
            EntityRecord(id="ent_3_1", head_word="الدرس", clean_word="الدرس", root="د.ر.س", lemma="درس", definiteness="definite", gender="m", number="s", mentions=[EntityMentionRef(sent_id=1, record_id="ev_3_1", grammar_role="نائب فاعل", meaning_role="receiver", surface="الدرسُ")]),
            EntityRecord(id="ent_3_2", head_word="المسألة", clean_word="المسألة", root="س.#.ل", lemma="مسألة", definiteness="definite", gender="f", number="s", mentions=[EntityMentionRef(sent_id=2, record_id="ev_3_2", grammar_role="نائب فاعل", meaning_role="receiver", surface="المسألةُ")]),
            EntityRecord(id="ent_3_3", head_word="الطلاب", clean_word="الطلاب", root="ط.ل.ب", lemma="طالب", definiteness="definite", gender="m", number="p", mentions=[EntityMentionRef(sent_id=2, record_id="ev_3_2", grammar_role="مجرور بحرف", meaning_role="recipient", surface="للطلابِ")]),
        ],
        links=[LinkRecord(id="link_3_1", from_id="ev_3_2", to_id="ev_3_1", type="and", confidence=1.0)],
    )
    stores.append(s3)

    # -------------------------------------------------------------
    # Example 4: Copular description with كان (description, not event)
    # كان الجوُّ جميلاً في الربيعِ. وأصبحَ الهواءُ منعشاً.
    # -------------------------------------------------------------
    s4 = ParagraphStore(
        id="store_ex_04",
        text="كان الجوُّ جميلاً في الربيعِ. وأصبحَ الهواءُ منعشاً.",
        descriptions=[
            DescriptionRecord(
                id="desc_4_1",
                sent_id=1,
                clause_span="كان الجو جميلا في الربيع",
                opener={"lemma": "كان", "type": "copula_kana"},
                mubtada=SlotEntityMention(surface="الجوُّ", grammar_role="اسم كان", meaning_role="topic", entity_id="ent_4_1", case="nom"),
                khabar={"type": "slot", "surface": "جميلاً", "grammar_role": "خبر كان", "meaning_role": "attribute", "case": "acc"},
                confidence=1.0,
            ),
            DescriptionRecord(
                id="desc_4_2",
                sent_id=2,
                clause_span="أصبح الهواء منعشا",
                opener={"lemma": "أصبح", "type": "copula_kana"},
                mubtada=SlotEntityMention(surface="الهواءُ", grammar_role="اسم أصبح", meaning_role="topic", entity_id="ent_4_2", case="nom"),
                khabar={"type": "slot", "surface": "منعشاً", "grammar_role": "خبر أصبح", "meaning_role": "attribute", "case": "acc"},
                confidence=1.0,
            ),
        ],
        entities=[
            EntityRecord(id="ent_4_1", head_word="الجو", clean_word="الجو", root="ج.#.#", lemma="جو", definiteness="definite", gender="m", number="s", mentions=[EntityMentionRef(sent_id=1, record_id="desc_4_1", grammar_role="اسم كان", meaning_role="topic", surface="الجوُّ")]),
            EntityRecord(id="ent_4_2", head_word="الهواء", clean_word="الهواء", root="ه.#.#", lemma="هواء", definiteness="definite", gender="m", number="s", mentions=[EntityMentionRef(sent_id=2, record_id="desc_4_2", grammar_role="اسم أصبح", meaning_role="topic", surface="الهواءُ")]),
        ],
        links=[LinkRecord(id="link_4_1", from_id="desc_4_2", to_id="desc_4_1", type="and", confidence=1.0)],
    )
    stores.append(s4)

    # -------------------------------------------------------------
    # Example 5: Inna particle constructions (إنّ ولكنّ)
    # إنَّ الحقَّ منتصرٌ. ولكنَّ الصبرَ مطلوبٌ.
    # -------------------------------------------------------------
    s5 = ParagraphStore(
        id="store_ex_05",
        text="إنَّ الحقَّ منتصرٌ. ولكنَّ الصبرَ مطلوبٌ.",
        descriptions=[
            DescriptionRecord(
                id="desc_5_1",
                sent_id=1,
                clause_span="إن الحق منتصر",
                opener={"surface": "إنَّ", "type": "inna_particle"},
                mubtada=SlotEntityMention(surface="الحقَّ", grammar_role="اسم إنّ", meaning_role="topic", entity_id="ent_5_1", case="acc"),
                khabar={"type": "slot", "surface": "منتصرٌ", "grammar_role": "خبر إنّ", "meaning_role": "attribute", "case": "nom"},
                confidence=1.0,
            ),
            DescriptionRecord(
                id="desc_5_2",
                sent_id=2,
                clause_span="ولكن الصبر مطلوب",
                opener={"surface": "لكنَّ", "type": "inna_particle"},
                mubtada=SlotEntityMention(surface="الصبرَ", grammar_role="اسم لكنّ", meaning_role="topic", entity_id="ent_5_2", case="acc"),
                khabar={"type": "slot", "surface": "مطلوبٌ", "grammar_role": "خبر لكنّ", "meaning_role": "attribute", "case": "nom"},
                confidence=1.0,
            ),
        ],
        entities=[
            EntityRecord(id="ent_5_1", head_word="الحق", clean_word="الحق", root="ح.ق.ق", lemma="حق", definiteness="definite", gender="m", number="s", mentions=[EntityMentionRef(sent_id=1, record_id="desc_5_1", grammar_role="اسم إنّ", meaning_role="topic", surface="الحقَّ")]),
            EntityRecord(id="ent_5_2", head_word="الصبر", clean_word="الصبر", root="ص.ب.ر", lemma="صبر", definiteness="definite", gender="m", number="s", mentions=[EntityMentionRef(sent_id=2, record_id="desc_5_2", grammar_role="اسم لكنّ", meaning_role="topic", surface="الصبرَ")]),
        ],
        links=[LinkRecord(id="link_5_1", from_id="desc_5_2", to_id="desc_5_1", type="and", confidence=1.0)],
    )
    stores.append(s5)

    # -------------------------------------------------------------
    # Example 6: Embedded verbal sentence as khabar (محمدٌ يقرأُ الكتابَ)
    # -------------------------------------------------------------
    s6 = ParagraphStore(
        id="store_ex_06",
        text="محمدٌ يقرأُ الكتابَ كلَّ يومٍ.",
        events=[
            EventRecord(
                id="ev_6_1",
                sent_id=1,
                clause_span="يقرأ الكتاب كل يوم",
                verb=VerbRecord(surface="يقرأُ", tense="present", negation=False, voice="active", root="ق.ر.#", pattern="يَفْعَلُ"),
                doer=SlotEntityMention(surface="محمدٌ", grammar_role="فاعل_مستتر", meaning_role="doer", entity_id="ent_6_1", case="nom"),
                receiver=SlotEntityMention(surface="الكتابَ", grammar_role="مفعول به", meaning_role="receiver", entity_id="ent_6_2", case="acc"),
                other_slots=[SlotEntityMention(surface="كلَّ يومٍ", grammar_role="ظرف", meaning_role="time", entity_id=None, case="acc")],
                confidence=1.0,
            ),
        ],
        descriptions=[
            DescriptionRecord(
                id="desc_6_1",
                sent_id=1,
                clause_span="محمد يقرأ الكتاب كل يوم",
                mubtada=SlotEntityMention(surface="محمدٌ", grammar_role="مبتدأ", meaning_role="topic", entity_id="ent_6_1", case="nom"),
                khabar={"type": "event_ref", "event_id": "ev_6_1", "role": "جملة فعلية في محل رفع خبر"},
                confidence=1.0,
            ),
        ],
        entities=[
            EntityRecord(id="ent_6_1", head_word="محمد", clean_word="محمد", root="ح.م.د", lemma="محمد", definiteness="definite", gender="m", number="s", mentions=[
                EntityMentionRef(sent_id=1, record_id="desc_6_1", grammar_role="مبتدأ", meaning_role="topic", surface="محمدٌ"),
                EntityMentionRef(sent_id=1, record_id="ev_6_1", grammar_role="فاعل", meaning_role="doer", surface="محمدٌ"),
            ]),
            EntityRecord(id="ent_6_2", head_word="الكتاب", clean_word="الكتاب", root="ك.ت.ب", lemma="كتاب", definiteness="definite", gender="m", number="s", mentions=[
                EntityMentionRef(sent_id=1, record_id="ev_6_1", grammar_role="مفعول به", meaning_role="receiver", surface="الكتابَ"),
            ]),
        ],
        links=[LinkRecord(id="link_6_1", from_id="ev_6_1", to_id="desc_6_1", type="khabar_of", confidence=1.0)],
    )
    stores.append(s6)

    # -------------------------------------------------------------
    # Example 7: Event sequence with sequential conjunctions (فـ and ثم)
    # دخلَ المعلمُ الفصلَ، فسلّمَ على الطلابِ، ثم بدأَ الدرسَ.
    # -------------------------------------------------------------
    s7 = ParagraphStore(
        id="store_ex_07",
        text="دخلَ المعلمُ الفصلَ، فسلّمَ على الطلابِ، ثم بدأَ الدرسَ.",
        events=[
            EventRecord(
                id="ev_7_1",
                sent_id=1,
                clause_span="دخل المعلم الفصل",
                verb=VerbRecord(surface="دخلَ", tense="past", negation=False, voice="active", root="د.خ.ل", pattern="فَعَلَ"),
                doer=SlotEntityMention(surface="المعلمُ", grammar_role="فاعل", meaning_role="doer", entity_id="ent_7_1", case="nom"),
                receiver=SlotEntityMention(surface="الفصلَ", grammar_role="مفعول به", meaning_role="location", entity_id="ent_7_2", case="acc"),
                confidence=1.0,
            ),
            EventRecord(
                id="ev_7_2",
                sent_id=1,
                clause_span="فسلم على الطلاب",
                verb=VerbRecord(surface="سلّمَ", tense="past", negation=False, voice="active", root="س.ل.م", pattern="فَعَّلَ"),
                doer=SlotEntityMention(surface="المعلمُ", grammar_role="فاعل", meaning_role="doer", entity_id="ent_7_1", case="nom"),
                other_slots=[SlotEntityMention(surface="على الطلابِ", grammar_role="مجرور بحرف", meaning_role="recipient", entity_id="ent_7_3", case="gen")],
                confidence=1.0,
            ),
            EventRecord(
                id="ev_7_3",
                sent_id=1,
                clause_span="ثم بدأ الدرس",
                verb=VerbRecord(surface="بدأَ", tense="past", negation=False, voice="active", root="ب.د.#", pattern="فَعَلَ"),
                doer=SlotEntityMention(surface="المعلمُ", grammar_role="فاعل", meaning_role="doer", entity_id="ent_7_1", case="nom"),
                receiver=SlotEntityMention(surface="الدرسَ", grammar_role="مفعول به", meaning_role="receiver", entity_id="ent_7_4", case="acc"),
                confidence=1.0,
            ),
        ],
        entities=[
            EntityRecord(id="ent_7_1", head_word="المعلم", clean_word="المعلم", root="ع.ل.م", lemma="معلم", definiteness="definite", gender="m", number="s", mentions=[
                EntityMentionRef(sent_id=1, record_id="ev_7_1", grammar_role="فاعل", meaning_role="doer", surface="المعلمُ"),
                EntityMentionRef(sent_id=1, record_id="ev_7_2", grammar_role="فاعل", meaning_role="doer", surface="المعلمُ"),
                EntityMentionRef(sent_id=1, record_id="ev_7_3", grammar_role="فاعل", meaning_role="doer", surface="المعلمُ"),
            ]),
            EntityRecord(id="ent_7_2", head_word="الفصل", clean_word="الفصل", root="ف.ص.ل", lemma="فصل", definiteness="definite", gender="m", number="s", mentions=[EntityMentionRef(sent_id=1, record_id="ev_7_1", grammar_role="مفعول به", meaning_role="location", surface="الفصلَ")]),
            EntityRecord(id="ent_7_3", head_word="الطلاب", clean_word="الطلاب", root="ط.ل.ب", lemma="طالب", definiteness="definite", gender="m", number="p", mentions=[EntityMentionRef(sent_id=1, record_id="ev_7_2", grammar_role="مجرور بحرف", meaning_role="recipient", surface="على الطلابِ")]),
            EntityRecord(id="ent_7_4", head_word="الدرس", clean_word="الدرس", root="د.ر.س", lemma="درس", definiteness="definite", gender="m", number="s", mentions=[EntityMentionRef(sent_id=1, record_id="ev_7_3", grammar_role="مفعول به", meaning_role="receiver", surface="الدرسَ")]),
        ],
        links=[
            LinkRecord(id="link_7_1", from_id="ev_7_2", to_id="ev_7_1", type="so", confidence=1.0),
            LinkRecord(id="link_7_2", from_id="ev_7_3", to_id="ev_7_2", type="then", confidence=1.0),
        ],
    )
    stores.append(s7)

    # -------------------------------------------------------------
    # Example 8: Intransitive motion event with circumstantial slots
    # سافرَ المهندسُ إلى القاهرةِ يومَ الخميسِ.
    # -------------------------------------------------------------
    s8 = ParagraphStore(
        id="store_ex_08",
        text="سافرَ المهندسُ إلى القاهرةِ يومَ الخميسِ.",
        events=[
            EventRecord(
                id="ev_8_1",
                sent_id=1,
                clause_span="سافر المهندس إلى القاهرة يوم الخميس",
                verb=VerbRecord(surface="سافرَ", tense="past", negation=False, voice="active", root="س.ف.ر", pattern="فَاعَلَ"),
                doer=SlotEntityMention(surface="المهندسُ", grammar_role="فاعل", meaning_role="doer", entity_id="ent_8_1", case="nom"),
                other_slots=[
                    SlotEntityMention(surface="إلى القاهرةِ", grammar_role="مجرور بحرف", meaning_role="destination", entity_id="ent_8_2", case="gen"),
                    SlotEntityMention(surface="يومَ الخميسِ", grammar_role="ظرف", meaning_role="time", entity_id=None, case="acc"),
                ],
                confidence=1.0,
            ),
        ],
        entities=[
            EntityRecord(id="ent_8_1", head_word="المهندس", clean_word="المهندس", root="ه.ن.د.س", lemma="مهندس", definiteness="definite", gender="m", number="s", mentions=[EntityMentionRef(sent_id=1, record_id="ev_8_1", grammar_role="فاعل", meaning_role="doer", surface="المهندسُ")]),
            EntityRecord(id="ent_8_2", head_word="القاهرة", clean_word="القاهرة", root="ق.ه.ر", lemma="قاهرة", definiteness="definite", gender="f", number="s", mentions=[EntityMentionRef(sent_id=1, record_id="ev_8_1", grammar_role="مجرور بحرف", meaning_role="destination", surface="إلى القاهرةِ")]),
        ],
        links=[],
    )
    stores.append(s8)

    # -------------------------------------------------------------
    # Example 9: Multiple entities interacting with coordination in slot
    # استقبلَ المديرُ المعلمينَ والطلابَ في القاعةِ الكبرى.
    # -------------------------------------------------------------
    s9 = ParagraphStore(
        id="store_ex_09",
        text="استقبلَ المديرُ المعلمينَ والطلابَ في القاعةِ الكبرى.",
        events=[
            EventRecord(
                id="ev_9_1",
                sent_id=1,
                clause_span="استقبل المدير المعلمين والطلاب في القاعة الكبرى",
                verb=VerbRecord(surface="استقبلَ", tense="past", negation=False, voice="active", root="ق.ب.ل", pattern="ٱِسْتَفْعَلَ"),
                doer=SlotEntityMention(surface="المديرُ", grammar_role="فاعل", meaning_role="doer", entity_id="ent_9_1", case="nom"),
                receiver=SlotEntityMention(surface="المعلمينَ", grammar_role="مفعول به", meaning_role="receiver", entity_id="ent_9_2", case="acc"),
                other_slots=[
                    SlotEntityMention(surface="والطلابَ", grammar_role="معطوف", meaning_role="receiver", entity_id="ent_9_3", case="acc"),
                    SlotEntityMention(surface="في القاعةِ الكبرى", grammar_role="مجرور بحرف", meaning_role="location", entity_id="ent_9_4", case="gen"),
                ],
                confidence=1.0,
            ),
        ],
        entities=[
            EntityRecord(id="ent_9_1", head_word="المدير", clean_word="المدير", root="د.#.ر", lemma="مدير", definiteness="definite", gender="m", number="s", mentions=[EntityMentionRef(sent_id=1, record_id="ev_9_1", grammar_role="فاعل", meaning_role="doer", surface="المديرُ")]),
            EntityRecord(id="ent_9_2", head_word="المعلمين", clean_word="المعلمين", root="ع.ل.م", lemma="معلم", definiteness="definite", gender="m", number="p", mentions=[EntityMentionRef(sent_id=1, record_id="ev_9_1", grammar_role="مفعول به", meaning_role="receiver", surface="المعلمينَ")]),
            EntityRecord(id="ent_9_3", head_word="الطلاب", clean_word="الطلاب", root="ط.ل.ب", lemma="طالب", definiteness="definite", gender="m", number="p", mentions=[EntityMentionRef(sent_id=1, record_id="ev_9_1", grammar_role="معطوف", meaning_role="receiver", surface="والطلابَ")]),
            EntityRecord(id="ent_9_4", head_word="القاعة", clean_word="القاعة", root="ق.#.ع", lemma="قاعة", definiteness="definite", gender="f", number="s", mentions=[EntityMentionRef(sent_id=1, record_id="ev_9_1", grammar_role="مجرور بحرف", meaning_role="location", surface="في القاعةِ الكبرى")]),
        ],
        links=[],
    )
    stores.append(s9)

    # -------------------------------------------------------------
    # Example 10: Relative clause (الذي) linking event to entity
    # حضرَ الرجلُ الذي فازَ بالجائزةِ.
    # -------------------------------------------------------------
    s10 = ParagraphStore(
        id="store_ex_10",
        text="حضرَ الرجلُ الذي فازَ بالجائزةِ.",
        events=[
            EventRecord(
                id="ev_10_1",
                sent_id=1,
                clause_span="حضر الرجل",
                verb=VerbRecord(surface="حضرَ", tense="past", negation=False, voice="active", root="ح.ض.ر", pattern="فَعَلَ"),
                doer=SlotEntityMention(surface="الرجلُ", grammar_role="فاعل", meaning_role="doer", entity_id="ent_10_1", case="nom"),
                confidence=1.0,
            ),
            EventRecord(
                id="ev_10_2",
                sent_id=1,
                clause_span="فاز بالجائزة",
                verb=VerbRecord(surface="فازَ", tense="past", negation=False, voice="active", root="ف.#.ز", pattern="فَالَ"),
                doer=SlotEntityMention(surface="الرجلُ", grammar_role="فاعل_مستتر", meaning_role="doer", entity_id="ent_10_1", case="nom"),
                other_slots=[SlotEntityMention(surface="بالجائزةِ", grammar_role="مجرور بحرف", meaning_role="theme", entity_id="ent_10_2", case="gen")],
                confidence=1.0,
            ),
        ],
        entities=[
            EntityRecord(id="ent_10_1", head_word="الرجل", clean_word="الرجل", root="ر.ج.ل", lemma="رجل", definiteness="definite", gender="m", number="s", mentions=[
                EntityMentionRef(sent_id=1, record_id="ev_10_1", grammar_role="فاعل", meaning_role="doer", surface="الرجلُ"),
                EntityMentionRef(sent_id=1, record_id="ev_10_2", grammar_role="فاعل", meaning_role="doer", surface="الرجلُ"),
            ]),
            EntityRecord(id="ent_10_2", head_word="الجائزة", clean_word="الجائزة", root="ج.#.ز", lemma="جائزة", definiteness="definite", gender="f", number="s", mentions=[EntityMentionRef(sent_id=1, record_id="ev_10_2", grammar_role="مجرور بحرف", meaning_role="theme", surface="بالجائزةِ")]),
        ],
        links=[LinkRecord(id="link_10_1", from_id="ev_10_2", to_id="ent_10_1", type="relative", confidence=1.0)],
    )
    stores.append(s10)

    return stores


def save_example_stores_json(out_path: Path = STORE_EXAMPLES_JSON) -> None:
    stores = build_10_example_stores()
    data = [s.to_dict() for s in stores]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    save_example_stores_json()
    print(f"Saved 10 example stores to {STORE_EXAMPLES_JSON}")

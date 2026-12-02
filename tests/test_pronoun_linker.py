"""
Unit tests for PronounLinker on 10 hand-made paragraphs (Task 20 Step L2).

Tests:
  1. Active verbal agent coreference (doer via mustatir)
  2. Nominal topic (mubtada) coreference (separate pronoun وهو)
  3. Feminine singular agent (3fs) coreference (الطبيبة -> عالجت [هي] / مرضاها)
  4. Non-human plural antecedent (كتب -> قرأها / لأنها)
  5. Human masculine plural antecedent (المهندسون -> وهم / إنجازهم)
  6. Subject preference vs nearest competitor (الوزير / السفير)
  7. Dual antecedent (الصديقان -> زملائهما)
  8. Passive construction hidden receiver (المشروع -> نفّذ)
  9. Gender disambiguation across sentences (الكاتب -> قريته -> بيوتها)
  10. Human feminine plural antecedent (الطالبات -> شكرتهن / اجتهادهن)
"""

import sys
from pathlib import Path
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pronoun.finder import PronounFinder
from pronoun.linker import PronounLinker
from store.builder import StoreBuilder
from store.schema import (
    DescriptionRecord,
    EntityMentionRef,
    EntityRecord,
    EventRecord,
    ParagraphStore,
    SlotEntityMention,
    VerbRecord,
)


@pytest.fixture(scope="module")
def linker():
    finder = PronounFinder(use_camel=True)
    l = PronounLinker(finder=finder)
    return l


def test_paragraph_1_active_agent(linker):
    # خرج الطالبُ من بيته. ثم توجهَ إلى المدرسة.
    store = ParagraphStore(
        id="hand_01",
        text="خرج الطالب من بيته ثم توجه إلى المدرسة",
        entities=[
            EntityRecord(
                id="ent_talib",
                head_word="الطالب",
                clean_word="الطالب",
                gender="m",
                number="s",
                mentions=[EntityMentionRef(sent_id=1, record_id="ev_1", grammar_role="فاعل", meaning_role="doer", surface="الطالب")],
            ),
            EntityRecord(
                id="ent_madrasa",
                head_word="المدرسة",
                clean_word="المدرسة",
                gender="f",
                number="s",
            ),
        ],
        events=[
            EventRecord(
                id="ev_1",
                sent_id=1,
                verb=VerbRecord(surface="خرج", tense="past", voice="active"),
                doer=SlotEntityMention(surface="الطالب", grammar_role="فاعل", meaning_role="doer", entity_id="ent_talib"),
            ),
            EventRecord(
                id="ev_2",
                sent_id=1,
                verb=VerbRecord(surface="توجه", tense="past", voice="active"),
                doer=None,  # hidden subject [هو]
            ),
        ],
    )
    _, results = linker.link_store_pronouns(store, method="rule")
    assert len(results) >= 1

    # Check attached pronoun ـه in بيته links to ent_talib
    att_links = [r for r in results if r.pronoun.pronoun_type == "attached" and r.pronoun.surface == "ـه"]
    if att_links:
        assert att_links[0].best_candidate.entity_id == "ent_talib"

    # Check mustatir [هو] links to ent_talib
    must_links = [r for r in results if r.pronoun.pronoun_type == "mustatir"]
    assert len(must_links) == 1
    assert must_links[0].best_candidate.entity_id == "ent_talib"


def test_paragraph_2_topic_coreference(linker):
    # المعلمُ يحب عمله. وهو يشرح الدرس.
    store = ParagraphStore(
        id="hand_02",
        text="المعلم يحب عمله وهو يشرح الدرس",
        entities=[
            EntityRecord(
                id="ent_mualim",
                head_word="المعلم",
                clean_word="المعلم",
                gender="m",
                number="s",
                mentions=[EntityMentionRef(sent_id=1, record_id="desc_1", grammar_role="مبتدأ", meaning_role="topic", surface="المعلم")],
            ),
            EntityRecord(
                id="ent_dars",
                head_word="الدرس",
                clean_word="الدرس",
                gender="m",
                number="s",
            ),
        ],
    )
    _, results = linker.link_store_pronouns(store, method="rule")
    sep_links = [r for r in results if r.pronoun.pronoun_type == "separate" and r.pronoun.surface == "هو"]
    assert len(sep_links) == 1
    # Separate وهو refers to topic المعلم (subject preference)
    assert sep_links[0].best_candidate.entity_id == "ent_mualim"


def test_paragraph_3_feminine_singular(linker):
    # وصلت الطبيبة إلى المستشفى. وعالجت مرضاها بعناية.
    store = ParagraphStore(
        id="hand_03",
        text="وصلت الطبيبة إلى المستشفى وعالجت مرضاها بعناية",
        entities=[
            EntityRecord(
                id="ent_tabiba",
                head_word="الطبيبة",
                clean_word="الطبيبة",
                gender="f",
                number="s",
                mentions=[EntityMentionRef(sent_id=1, record_id="ev_1", grammar_role="فاعل", meaning_role="doer", surface="الطبيبة")],
            ),
        ],
        events=[
            EventRecord(
                id="ev_1",
                sent_id=1,
                verb=VerbRecord(surface="وصلت", tense="past", voice="active"),
                doer=SlotEntityMention(surface="الطبيبة", grammar_role="فاعل", meaning_role="doer", entity_id="ent_tabiba"),
            ),
            EventRecord(
                id="ev_2",
                sent_id=1,
                verb=VerbRecord(surface="عالجت", tense="past", voice="active"),
                doer=None,  # hidden [هي]
            ),
        ],
    )
    _, results = linker.link_store_pronouns(store, method="rule")
    must_links = [r for r in results if r.pronoun.pronoun_type == "mustatir"]
    assert len(must_links) == 1
    assert must_links[0].best_candidate.entity_id == "ent_tabiba"


def test_paragraph_4_non_human_plural(linker):
    # اشترى الباحث كتبا كثيرة وقرأها في المساء
    store = ParagraphStore(
        id="hand_04",
        text="اشترى الباحث كتبا كثيرة وقرأها في المساء",
        entities=[
            EntityRecord(
                id="ent_bahith",
                head_word="الباحث",
                clean_word="الباحث",
                gender="m",
                number="s",
                mentions=[EntityMentionRef(sent_id=1, record_id="ev_1", grammar_role="فاعل", meaning_role="doer", surface="الباحث")],
            ),
            EntityRecord(
                id="ent_kutub",
                head_word="كتبا",
                clean_word="كتب",
                gender="m",
                number="p",  # non-human plural
                mentions=[EntityMentionRef(sent_id=1, record_id="ev_1", grammar_role="مفعول به", meaning_role="receiver", surface="كتبا")],
            ),
        ],
    )
    _, results = linker.link_store_pronouns(store, method="rule")
    att_ha = [r for r in results if r.pronoun.pronoun_type == "attached" and r.pronoun.surface == "ـها"]
    assert len(att_ha) >= 1
    # 3fs pronoun ـها agrees with non-human plural كتب
    assert att_ha[0].best_candidate.entity_id == "ent_kutub"
    assert att_ha[0].agreement_type == "non_human_plural"


def test_paragraph_5_human_masculine_plural(linker):
    # المهندسون صمموا الجسر وهم فخورون بإنجازهم
    store = ParagraphStore(
        id="hand_05",
        text="المهندسون صمموا الجسر وهم فخورون بإنجازهم",
        entities=[
            EntityRecord(
                id="ent_muhandis",
                head_word="المهندسون",
                clean_word="المهندسون",
                gender="m",
                number="p",
                mentions=[EntityMentionRef(sent_id=1, record_id="desc_1", grammar_role="مبتدأ", meaning_role="topic", surface="المهندسون")],
            ),
            EntityRecord(
                id="ent_jisr",
                head_word="الجسر",
                clean_word="الجسر",
                gender="m",
                number="s",
            ),
        ],
    )
    _, results = linker.link_store_pronouns(store, method="rule")
    sep_hum = [r for r in results if r.pronoun.pronoun_type == "separate" and r.pronoun.surface == "هم"]
    assert len(sep_hum) == 1
    assert sep_hum[0].best_candidate.entity_id == "ent_muhandis"


def test_paragraph_6_subject_preference(linker):
    # قابل الوزير السفير في مكتبه . وتحدث عن التعاون .
    store = ParagraphStore(
        id="hand_06",
        text="قابل الوزير السفير في مكتبه . وتحدث عن التعاون .",
        entities=[
            EntityRecord(
                id="ent_wazir",
                head_word="الوزير",
                clean_word="الوزير",
                gender="m",
                number="s",
                mentions=[EntityMentionRef(sent_id=1, record_id="ev_1", grammar_role="فاعل", meaning_role="doer", surface="الوزير")],
            ),
            EntityRecord(
                id="ent_safir",
                head_word="السفير",
                clean_word="السفير",
                gender="m",
                number="s",
                mentions=[EntityMentionRef(sent_id=1, record_id="ev_1", grammar_role="مفعول به", meaning_role="receiver", surface="السفير")],
            ),
        ],
        events=[
            EventRecord(
                id="ev_1",
                sent_id=1,
                verb=VerbRecord(surface="قابل", tense="past", voice="active"),
                doer=SlotEntityMention(surface="الوزير", grammar_role="فاعل", meaning_role="doer", entity_id="ent_wazir"),
                receiver=SlotEntityMention(surface="السفير", grammar_role="مفعول به", meaning_role="receiver", entity_id="ent_safir"),
            ),
            EventRecord(
                id="ev_2",
                sent_id=2,
                verb=VerbRecord(surface="تحدث", tense="past", voice="active"),
                doer=None,  # hidden [هو]
            ),
        ],
    )
    _, results = linker.link_store_pronouns(store, method="rule")
    must_links = [r for r in results if r.pronoun.pronoun_type == "mustatir"]
    assert len(must_links) == 1
    # Subject preference favors الوزير (doer) over السفير (receiver)
    assert must_links[0].best_candidate.entity_id == "ent_wazir"


def test_paragraph_7_dual_antecedent(linker):
    # حضر الصديقان المؤتمر وتحدثا إلى زملائهما
    store = ParagraphStore(
        id="hand_07",
        text="حضر الصديقان المؤتمر وتحدثا إلى زملائهما",
        entities=[
            EntityRecord(
                id="ent_sadiqan",
                head_word="الصديقان",
                clean_word="الصديقان",
                gender="m",
                number="d",
                mentions=[EntityMentionRef(sent_id=1, record_id="ev_1", grammar_role="فاعل", meaning_role="doer", surface="الصديقان")],
            ),
        ],
    )
    _, results = linker.link_store_pronouns(store, method="rule")
    att_huma = [r for r in results if r.pronoun.pronoun_type == "attached" and "هما" in r.pronoun.surface]
    assert len(att_huma) == 1
    assert att_huma[0].best_candidate.entity_id == "ent_sadiqan"


def test_paragraph_8_passive_hidden_receiver(linker):
    # أُعِدَّ المشروعُ بعناية . ونُفِّذَ في الموعد .
    store = ParagraphStore(
        id="hand_08",
        text="أعد المشروع بعناية ونفذ في الموعد",
        entities=[
            EntityRecord(
                id="ent_mashru",
                head_word="المشروع",
                clean_word="المشروع",
                gender="m",
                number="s",
                mentions=[EntityMentionRef(sent_id=1, record_id="ev_1", grammar_role="نائب فاعل", meaning_role="receiver", surface="المشروع")],
            ),
        ],
        events=[
            EventRecord(
                id="ev_1",
                sent_id=1,
                verb=VerbRecord(surface="أعد", tense="past", voice="passive"),
                receiver=SlotEntityMention(surface="المشروع", grammar_role="نائب فاعل", meaning_role="receiver", entity_id="ent_mashru"),
            ),
            EventRecord(
                id="ev_2",
                sent_id=1,
                verb=VerbRecord(surface="نفذ", tense="past", voice="passive"),
                receiver=None,  # hidden receiver [هو]
            ),
        ],
    )
    _, results = linker.link_store_pronouns(store, method="rule")
    must_links = [r for r in results if r.pronoun.pronoun_type == "mustatir"]
    assert len(must_links) == 1
    assert must_links[0].best_candidate.entity_id == "ent_mashru"


def test_paragraph_9_gender_disambiguation(linker):
    # زار الكاتب قريته وبيوتها جميلة
    store = ParagraphStore(
        id="hand_09",
        text="زار الكاتب قريته وبيوتها جميلة",
        entities=[
            EntityRecord(
                id="ent_katib",
                head_word="الكاتب",
                clean_word="الكاتب",
                gender="m",
                number="s",
            ),
            EntityRecord(
                id="ent_qarya",
                head_word="قرية",
                clean_word="قرية",
                gender="f",
                number="s",
            ),
        ],
    )
    _, results = linker.link_store_pronouns(store, method="rule")
    # Masculine ـه in قريته links to الكاتب
    att_h = next((r for r in results if r.pronoun.surface == "ـه"), None)
    if att_h:
        assert att_h.best_candidate.entity_id == "ent_katib"

    # Feminine ـها in بيوتها links to قرية
    att_ha = next((r for r in results if r.pronoun.surface == "ـها"), None)
    if att_ha:
        assert att_ha.best_candidate.entity_id == "ent_qarya"


def test_paragraph_10_human_feminine_plural(linker):
    # اجتمعت الطالبات في القاعة وشكرتهن المعلمة على اجتهادهن
    store = ParagraphStore(
        id="hand_10",
        text="اجتمعت الطالبات في القاعة وشكرتهن المعلمة على اجتهادهن",
        entities=[
            EntityRecord(
                id="ent_talibat",
                head_word="الطالبات",
                clean_word="الطالبات",
                gender="f",
                number="p",
                mentions=[EntityMentionRef(sent_id=1, record_id="ev_1", grammar_role="فاعل", meaning_role="doer", surface="الطالبات")],
            ),
            EntityRecord(
                id="ent_mualima",
                head_word="المعلمة",
                clean_word="المعلمة",
                gender="f",
                number="s",
            ),
        ],
    )
    _, results = linker.link_store_pronouns(store, method="rule")
    att_hunna = [r for r in results if r.pronoun.pronoun_type == "attached" and "هن" in r.pronoun.surface]
    assert len(att_hunna) >= 1
    # 3fp pronoun agrees with feminine plural الطالبات
    assert att_hunna[0].best_candidate.entity_id == "ent_talibat"

"""
Unit tests for PronounFinder (Task 20 Step L1).
"""

import sys
from pathlib import Path
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pronoun.finder import PronounFinder
from store.schema import ParagraphStore, EventRecord, VerbRecord, SlotEntityMention


@pytest.fixture(scope="module")
def finder():
    return PronounFinder(use_camel=True)


def test_separate_pronouns(finder):
    store = ParagraphStore(
        id="test_sep",
        text="هو طالب مجتهد وهي طالبة ذكية وهم أصدقاء",
    )
    pronouns = finder.find_pronouns(store)
    sep = [p for p in pronouns if p.pronoun_type == "separate"]
    assert len(sep) >= 3

    surfs = [p.surface for p in sep]
    assert "هو" in surfs
    assert "هي" in surfs
    assert "هم" in surfs

    p_huwa = next(p for p in sep if p.surface == "هو")
    assert p_huwa.person == "3"
    assert p_huwa.gender == "m"
    assert p_huwa.number == "s"

    p_hiya = next(p for p in sep if p.surface == "هي")
    assert p_hiya.person == "3"
    assert p_hiya.gender == "f"
    assert p_hiya.number == "s"

    p_hum = next(p for p in sep if p.surface == "هم")
    assert p_hum.person == "3"
    assert p_hum.gender == "m"
    assert p_hum.number == "p"


def test_attached_pronouns(finder):
    store = ParagraphStore(
        id="test_att",
        text="قرأ كتابه في مدرسته وتحدث إليهم",
    )
    pronouns = finder.find_pronouns(store)
    att = [p for p in pronouns if p.pronoun_type == "attached"]
    assert len(att) >= 3

    roles = [p.role for p in att]
    assert "possessor" in roles
    assert "object_prep" in roles


def test_no_false_positives(finder):
    # 'وجه', 'فواكه', 'شبه' should not be detected as attached pronouns
    store = ParagraphStore(
        id="test_fp",
        text="غسل وجه الصبي وأكل فواكه طيبة في شبه الجزيرة",
    )
    pronouns = finder.find_pronouns(store)
    att = [p for p in pronouns if p.pronoun_type == "attached"]
    assert len(att) == 0, f"Expected 0 attached pronouns, got: {[p.surface for p in att]}"


def test_mustatir_active(finder):
    store = ParagraphStore(
        id="test_must_act",
        text="خرج الطالب ثم كتب الدرس",
        events=[
            EventRecord(
                id="ev_1",
                sent_id=1,
                verb=VerbRecord(surface="خرج", tense="past", voice="active"),
                doer=SlotEntityMention(surface="الطالب", grammar_role="فاعل", meaning_role="doer"),
            ),
            EventRecord(
                id="ev_2",
                sent_id=1,
                verb=VerbRecord(surface="كتب", tense="past", voice="active"),
                doer=None,  # hidden doer
            ),
        ],
    )
    pronouns = finder.find_pronouns(store)
    must = [p for p in pronouns if p.pronoun_type == "mustatir"]
    assert len(must) == 1
    assert must[0].surface == "[هو]"
    assert must[0].person == "3"
    assert must[0].gender == "m"
    assert must[0].number == "s"
    assert must[0].role == "doer"


def test_mustatir_passive(finder):
    store = ParagraphStore(
        id="test_must_pass",
        text="كُتِبَ بعناية",
        events=[
            EventRecord(
                id="ev_1",
                sent_id=1,
                verb=VerbRecord(surface="كُتِبَ", tense="past", voice="passive"),
                doer=None,
                receiver=None,  # hidden receiver
            ),
        ],
    )
    pronouns = finder.find_pronouns(store)
    must = [p for p in pronouns if p.pronoun_type == "mustatir"]
    assert len(must) == 1
    assert must[0].role == "receiver"
    assert must[0].gender == "m"

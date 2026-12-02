"""
Unit tests for Arabic Word Meaning Composer (Task 18 Step M2).

Tests:
1. Root gloss resolution (selection of Form I active lexical gloss via lex_logprob).
2. Pattern meaning resolution (checking pattern_meanings.yaml lookup).
3. Clitic attachment resolution (proclitics and enclitics).
4. End-to-end meaning composition across 10 hand-made sentences representing
   diverse Arabic syntactic and morphological phenomena:
   - Verbal sentence with active participle (فاعل): قرأ الكاتب الكتاب في المكتبة
   - Nominal sentence with mubtada and khabar: العلم نور والجهل ظلام
   - Causative Form IV verb with attached pronoun: أكرم المدير العاملين وأعطاهم مكافأة
   - Kana copular sentence (كان وأخواتها): كان الجو جميلا في الصباح
   - Inna particle sentence (إن وأخواتها): إن الحق منتصر دائما
   - Reflexive Form VII / VIII verbs: انكسر الزجاج واجتمع الناس
   - Reciprocal Form VI verb with masdar: تعاون الطلاب في إعداد الدرس
   - Comparative adjective (أفعل التفضيل): هذا الحل أحسن وأسرع
   - Passive verb with na'ib fa'il: كتب الدرس ونشر المقال
   - Cliticized future particle and possessive pronouns: سيسافر الوزير إلى العاصمة ومعه وثائقه
"""

import sys
from pathlib import Path
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from meaning.compose import (
    MeaningComposer,
    RootGlossResolver,
    PatternMeaningResolver,
    AttachmentResolver,
    WordMeaningRecord,
)


@pytest.fixture(scope="module")
def composer():
    return MeaningComposer()


def test_root_gloss_resolution(composer):
    resolver = composer.root_resolver
    # Form I active verbs
    assert resolver.resolve("ك.ت.ب") == "write"
    assert resolver.resolve("ع.ل.م") == "know"
    assert resolver.resolve("د.ر.س") == "study"
    assert resolver.resolve("ش.ر.ب") == "drink"
    assert resolver.resolve("ض.ر.ب") in ("strike", "hit", "strike / hit")
    # Hamzated / Mahmuz
    assert resolver.resolve("ق.ر.#") == "read"
    assert resolver.resolve("#.ك.ل") == "eat"
    # Geminate / Muda'af
    assert resolver.resolve("ح.ب.ب") == "love"
    assert resolver.resolve("م.د.د") == "extend"
    # Quadriliteral
    assert resolver.resolve("ت.ر.ج.م") == "translate"


def test_pattern_meaning_resolution(composer):
    resolver = composer.pattern_resolver
    # Active participle
    unv, name, fn = resolver.resolve("1ا2ِ3")
    assert "active participle" in fn or "doer" in fn
    # Passive participle
    unv, name, fn = resolver.resolve("مَ1ْ2ُو3")
    assert "passive participle" in fn or "thing done" in fn
    # Place noun
    unv, name, fn = resolver.resolve("مَ1ْ2َ3")
    assert "place" in fn


def test_attachment_resolution(composer):
    resolver = composer.attachment_resolver
    # Proclitics
    res = resolver.resolve(["ال"], None, {"prc0": "Al_det"})
    assert any("definite" in a["meaning"] for a in res)

    res = resolver.resolve(["وَ", "بِ"], None, {"prc2": "wa_conj", "prc1": "bi_prep"})
    assert any("and" in a["meaning"] for a in res)
    assert any("with" in a["meaning"] for a in res)

    # Enclitic
    res = resolver.resolve([], "ـهُ", {"enc0": "3ms_poss"})
    assert any("his" in a["meaning"] for a in res)


def test_10_handmade_sentences(composer):
    sentences = [
        "قرأ الكاتب الكتاب في المكتبة",
        "العلم نور والجهل ظلام",
        "أكرم المدير العاملين وأعطاهم مكافأة",
        "كان الجو جميلا في الصباح",
        "إن الحق منتصر دائما",
        "انكسر الزجاج واجتمع الناس",
        "تعاون الطلاب في إعداد الدرس",
        "هذا الحل أحسن وأسرع",
        "كتب الدرس ونشر المقال",
        "سيسافر الوزير إلى العاصمة ومعه وثائقه",
    ]

    for sent_idx, text in enumerate(sentences, 1):
        records = composer.compose_sentence(text)
        assert len(records) > 0, f"Sentence {sent_idx} produced no records: {text}"
        for r in records:
            assert isinstance(r, WordMeaningRecord)
            assert r.surface is not None
            assert r.one_line != ""
            assert "→" in r.one_line

        # Specific assertions per sentence
        if sent_idx == 1:
            # First sentence: الكاتب should be active participle
            katib = [r for r in records if "الكاتب" in r.surface][0]
            assert katib.root == "ك.ت.ب"
            assert katib.root_meaning == "write"
            assert "doer" in katib.pattern_function.lower() or "active participle" in katib.pattern_function.lower()
            assert any("definite" in a["meaning"] for a in katib.attachments)
        elif sent_idx == 2:
            ilm = [r for r in records if "العلم" in r.surface][0]
            assert ilm.root == "ع.ل.م"
            assert ilm.root_meaning == "know"
        elif sent_idx == 5:
            haqq = [r for r in records if "الحق" in r.surface][0]
            assert haqq.root == "ح.ق.ق"
            assert haqq.root_meaning in ("be correct", "be right", "true", "right")

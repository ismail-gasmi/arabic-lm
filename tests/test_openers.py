"""
Unit tests for Arabic Clause Openers & Nawasikh Detector (Task 12 Step P2).

Tests:
  - Inna and sisters: case effect (اسمها منصوب، خبرها مرفوع)
  - Kana and sisters: case effect (اسمها مرفوع، خبرها منصوب)
  - Disambiguation of unvowelled أن / إن (أنْ vs أنّ vs إنْ vs إنّ)
  - Negative tools: لم (جزم)، لن (نصب)، لا
  - Verbal particles: قد، سوف، السين
  - Interrogative tools: هل
  - Combined connector + opener (و + لم)
"""

import sys
from pathlib import Path
import pytest

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TESTS_DIR.parent
SRC_DIR = PROJECT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.openers import OpenerDetector


def make_words(specs):
    """Helper: specs is list of (surface, pos, prc1, lex)."""
    words = []
    for s in specs:
        surf = s[0]
        pos = s[1]
        prc1 = s[2] if len(s) > 2 else "0"
        lex = s[3] if len(s) > 3 else surf
        words.append({
            "surface": surf,
            "analyses": [{
                "pos": pos,
                "prc1": prc1,
                "lex": lex,
                "stt": "na",
                "gen": "m",
                "num": "s",
                "score": 1.0,
            }],
        })
    return words


def test_inna_sister_nominal():
    detector = OpenerDetector()
    words = make_words([("إن", "part", "0", "إن"), ("العلم", "noun", "0", "علم"), ("نور", "noun", "0", "نور")])
    conn, op, idx = detector.detect_opener(words, is_sent_initial=True)
    assert conn is None
    assert op is not None
    assert op.opener_class == "inna_sister"
    assert op.disambiguated_lemma == "إِنَّ"
    assert op.case_effect == {"اسم": "منصوب", "خبر": "مرفوع"}
    assert idx == 1


def test_anna_sister_embedded():
    detector = OpenerDetector()
    words = make_words([("أن", "sconj", "0", "أن"), ("الحق", "noun", "0", "حق"), ("منتصر", "adj", "0", "منتصر")])
    conn, op, idx = detector.detect_opener(words, is_sent_initial=False)
    assert op is not None
    assert op.opener_class == "inna_sister"
    assert op.disambiguated_lemma == "أَنَّ"
    assert op.case_effect == {"اسم": "منصوب", "خبر": "مرفوع"}


def test_an_nasiba_verbal():
    detector = OpenerDetector()
    words = make_words([("أن", "sconj", "0", "أن"), ("يكتب", "verb", "0", "كتب"), ("الدرس", "noun", "0", "درس")])
    conn, op, idx = detector.detect_opener(words, is_sent_initial=False)
    assert op is not None
    assert op.opener_class == "nasb_tool"
    assert op.disambiguated_lemma == "أَن"
    assert op.case_effect == {"فعل": "منصوب"}


def test_in_shartiyya():
    detector = OpenerDetector()
    words = make_words([("إن", "sconj", "0", "إن"), ("تجتهد", "verb", "0", "اجتهد"), ("تنجح", "verb", "0", "نجح")])
    conn, op, idx = detector.detect_opener(words, is_sent_initial=True)
    assert op is not None
    assert op.opener_class == "conditional_jazim"
    assert op.disambiguated_lemma == "إِن"
    assert op.case_effect == {"فعل": "مجزوم"}


def test_kana_core():
    detector = OpenerDetector()
    words = make_words([("كان", "verb", "0", "كان"), ("المطر", "noun", "0", "مطر"), ("غزيرا", "adj", "0", "غزير")])
    conn, op, idx = detector.detect_opener(words)
    assert op is not None
    assert op.opener_class == "kana_sister"
    assert op.case_effect == {"اسم": "مرفوع", "خبر": "منصوب"}
    assert op.rule_id == "opener_kana_core"


def test_nafy_lam():
    detector = OpenerDetector()
    words = make_words([("لم", "part", "0", "لم"), ("يحضر", "verb", "0", "حضر"), ("الضيف", "noun", "0", "ضيف")])
    conn, op, idx = detector.detect_opener(words)
    assert op is not None
    assert op.opener_class == "jazm_negative"
    assert op.case_effect == {"فعل": "مجزوم"}


def test_nafy_lan():
    detector = OpenerDetector()
    words = make_words([("لن", "part", "0", "لن"), ("يتراجع", "verb", "0", "تراجع")])
    conn, op, idx = detector.detect_opener(words)
    assert op is not None
    assert op.opener_class == "nasb_negative"
    assert op.case_effect == {"فعل": "منصوب"}


def test_qad_verbal():
    detector = OpenerDetector()
    words = make_words([("قد", "part", "0", "قد"), ("وصل", "verb", "0", "وصل")])
    conn, op, idx = detector.detect_opener(words)
    assert op is not None
    assert op.opener_class == "verbal_particle"


def test_connector_plus_opener():
    detector = OpenerDetector()
    words = make_words([
        ("و", "conj", "0", "و"),
        ("لم", "part", "0", "لم"),
        ("يتسن", "verb", "0", "تأتى"),
    ])
    conn, op, idx = detector.detect_opener(words)
    assert conn is not None
    assert conn.connector == "و"
    assert op is not None
    assert op.tool == "لم"
    assert op.opener_class == "jazm_negative"
    assert idx == 2


def test_proclitic_attached_connector_plus_opener():
    detector = OpenerDetector()
    for word_surf, exp_tool, exp_class in [
        ("ولم", "لم", "jazm_negative"),
        ("ولن", "لن", "nasb_negative"),
        ("ولا", "لا", "negative_or_prohibitive"),
        ("فقد", "قد", "verbal_particle"),
        ("وهل", "هل", "interrogative"),
    ]:
        words = make_words([
            (word_surf, "part_neg" if "ل" in word_surf else "part", "0", exp_tool),
            ("يحضر", "verb", "0", "حضر"),
        ])
        conn, op, idx = detector.detect_opener(words)
        assert conn is not None
        assert conn.connector in ("و", "ف")
        assert conn.relation == "proclitic"
        assert op is not None
        assert op.tool == exp_tool
        assert op.opener_class == exp_class

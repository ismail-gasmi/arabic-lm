"""
Unit tests for Arabic Clause Splitter (Task 10 Step E4).

Tests >= 8 hand-built sentences contrasting:
  - Phrase-level coordination (و between nouns, adjectives, or prepositions -> no split)
  - Clause-level coordination (و followed by verb, pronoun, or particle -> split)
  - Connectors (ثم، لكن، فـ)
  - Subordinating compounds (بعد أن)
  - Hard punctuation boundaries (. ؟ !)
"""

import sys
from pathlib import Path
import pytest

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TESTS_DIR.parent
SRC_DIR = PROJECT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.clauses import ClauseSplitter


def make_analyzed_words(token_specs):
    """
    Helper to construct word analysis objects.
    Each spec is (surface, pos, prc1, lex).
    """
    words = []
    for spec in token_specs:
        surface = spec[0]
        pos = spec[1]
        prc1 = spec[2] if len(spec) > 2 else "0"
        lex = spec[3] if len(spec) > 3 else surface
        words.append({
            "surface": surface,
            "analyses": [{
                "pos": pos,
                "prc1": prc1,
                "prc0": "0",
                "enc0": "0",
                "lex": lex,
                "stt": "na",
                "gen": "m",
                "num": "s",
                "score": 1.0,
            }]
        })
    return words


def test_waw_joining_two_nouns():
    """Sentence 1: حضر الطالب و المعلم -> Single clause (phrase-level عطف)."""
    splitter = ClauseSplitter()
    words = make_analyzed_words([
        ("حضر", "verb", "0", "حضر"),
        ("الطالب", "noun", "0", "طالب"),
        ("و", "conj", "0", "و"),
        ("المعلم", "noun", "0", "معلم"),
    ])
    res = splitter.split_sentences_into_clauses(words)
    # Must NOT split at و; exactly 1 clause
    assert res["n_clauses"] == 1
    assert res["boundaries"] == [0]


def test_waw_joining_two_adjectives():
    """Sentence 2: هذا رجل كريم و شجاع -> Single clause (adjectival coordination)."""
    splitter = ClauseSplitter()
    words = make_analyzed_words([
        ("هذا", "pron", "0", "هذا"),
        ("رجل", "noun", "0", "رجل"),
        ("كريم", "adj", "0", "كريم"),
        ("و", "conj", "0", "و"),
        ("شجاع", "adj", "0", "شجاع"),
    ])
    res = splitter.split_sentences_into_clauses(words)
    assert res["n_clauses"] == 1
    assert res["boundaries"] == [0]


def test_waw_starting_new_clause_with_verb():
    """Sentence 3: وصل المعلم و جلس على الكرسي -> 2 clauses (split at و)."""
    splitter = ClauseSplitter()
    words = make_analyzed_words([
        ("وصل", "verb", "0", "وصل"),
        ("المعلم", "noun", "0", "معلم"),
        ("و", "conj", "0", "و"),
        ("جلس", "verb", "0", "جلس"),
        ("على", "prep", "0", "على"),
        ("الكرسي", "noun", "0", "كرسي"),
    ])
    res = splitter.split_sentences_into_clauses(words)
    assert res["n_clauses"] == 2
    assert res["boundaries"] == [0, 2]
    assert res["clauses"][1]["start_reason"].startswith("clausal_conjunction")


def test_proclitic_waw_with_verb():
    """Sentence 4: وصل المعلم وجلس -> 2 clauses (proclitic wa_conj with verb)."""
    splitter = ClauseSplitter()
    words = make_analyzed_words([
        ("وصل", "verb", "0", "وصل"),
        ("المعلم", "noun", "0", "معلم"),
        ("وجلس", "verb", "wa_conj", "جلس"),
    ])
    res = splitter.split_sentences_into_clauses(words)
    assert res["n_clauses"] == 2
    assert res["boundaries"] == [0, 2]


def test_hard_punctuation_boundary():
    """Sentence 5: انتهى الدرس . بدأ الطلاب بالخروج -> Split at terminal period."""
    splitter = ClauseSplitter()
    words = make_analyzed_words([
        ("انتهى", "verb", "0", "انتهى"),
        ("الدرس", "noun", "0", "درس"),
        (".", "punc", "0", "."),
        ("بدأ", "verb", "0", "بدأ"),
        ("الطلاب", "noun", "0", "طالب"),
    ])
    res = splitter.split_sentences_into_clauses(words)
    assert res["n_clauses"] == 2
    assert res["boundaries"] == [0, 3]
    assert res["clauses"][1]["start_reason"] == "after_hard_punctuation"


def test_connector_thumma():
    """Sentence 6: تخرج الطالب ثم التحق بالعمل -> Split at ثم."""
    splitter = ClauseSplitter()
    words = make_analyzed_words([
        ("تخرج", "verb", "0", "تخرج"),
        ("الطالب", "noun", "0", "طالب"),
        ("ثم", "conj", "0", "ثم"),
        ("التحق", "verb", "0", "التحق"),
        ("بالعمل", "noun", "0", "عمل"),
    ])
    res = splitter.split_sentences_into_clauses(words)
    assert res["n_clauses"] == 2
    assert res["boundaries"] == [0, 2]
    assert res["clauses"][1]["start_reason"] == "connector_ثم"


def test_connector_lakin():
    """Sentence 7: حضر الطلاب لكن غاب خالد -> Split at لكن."""
    splitter = ClauseSplitter()
    words = make_analyzed_words([
        ("حضر", "verb", "0", "حضر"),
        ("الطلاب", "noun", "0", "طالب"),
        ("لكن", "conj", "0", "لكن"),
        ("غاب", "verb", "0", "غاب"),
        ("خالد", "noun", "0", "خالد"),
    ])
    res = splitter.split_sentences_into_clauses(words)
    assert res["n_clauses"] == 2
    assert res["boundaries"] == [0, 2]
    assert res["clauses"][1]["start_reason"] == "connector_لكن"


def test_compound_subordinator_bada_anna():
    """Sentence 8: نجح الطالب بعد أن اجتهد -> Split at compound subordinator بعد أن."""
    splitter = ClauseSplitter()
    words = make_analyzed_words([
        ("نجح", "verb", "0", "نجح"),
        ("الطالب", "noun", "0", "طالب"),
        ("بعد", "prep", "0", "بعد"),
        ("أن", "sconj", "0", "أن"),
        ("اجتهد", "verb", "0", "اجتهد"),
    ])
    res = splitter.split_sentences_into_clauses(words)
    assert res["n_clauses"] == 2
    assert res["boundaries"] == [0, 2]
    assert res["clauses"][1]["start_reason"].startswith("compound_subordinator")


def test_comma_with_fa_connector():
    """Sentence 9: انهمر المطر ، ففاض النهر -> Split at comma-preceded ف."""
    splitter = ClauseSplitter()
    words = make_analyzed_words([
        ("انهمر", "verb", "0", "انهمر"),
        ("المطر", "noun", "0", "مطر"),
        ("،", "punc", "0", "،"),
        ("ففاض", "verb", "fa_conj", "فاض"),
        ("النهر", "noun", "0", "نهر"),
    ])
    res = splitter.split_sentences_into_clauses(words)
    assert res["n_clauses"] == 2
    assert res["boundaries"] == [0, 3]


def test_waw_followed_by_pronoun():
    """Sentence 10: استمع للقرآن و هو خاشع -> Split at و followed by pronoun (واو الحال)."""
    splitter = ClauseSplitter()
    words = make_analyzed_words([
        ("استمع", "verb", "0", "استمع"),
        ("للقرآن", "noun", "0", "قرآن"),
        ("و", "conj", "0", "و"),
        ("هو", "pron", "0", "هو"),
        ("خاشع", "adj", "0", "خاشع"),
    ])
    res = splitter.split_sentences_into_clauses(words)
    assert res["n_clauses"] == 2
    assert res["boundaries"] == [0, 2]


def test_relative_pronoun_alladhi():
    """Sentence 11: جاء الطالب الذي فاز في المسابقة -> Split at الذي (جملة صلة الموصول)."""
    splitter = ClauseSplitter()
    words = make_analyzed_words([
        ("جاء", "verb", "0", "جاء"),
        ("الطالب", "noun", "0", "طالب"),
        ("الذي", "pron_rel", "0", "الذي"),
        ("فاز", "verb", "0", "فاز"),
        ("في", "prep", "0", "في"),
        ("المسابقة", "noun", "0", "مسابقة"),
    ])
    res = splitter.split_sentences_into_clauses(words)
    assert res["n_clauses"] == 2
    assert res["boundaries"] == [0, 2]
    assert res["clauses"][1]["rule_id"] == "rabt_mawsool"


def test_subordinator_haythu():
    """Sentence 12: سكن الرجل حيث يطيب المقام -> Split at حيث (جملة تابعة ظرفية)."""
    splitter = ClauseSplitter()
    words = make_analyzed_words([
        ("سكن", "verb", "0", "سكن"),
        ("الرجل", "noun", "0", "رجل"),
        ("حيث", "conj", "0", "حيث"),
        ("يطيب", "verb", "0", "طاب"),
        ("المقام", "noun", "0", "مقام"),
    ])
    res = splitter.split_sentences_into_clauses(words)
    assert res["n_clauses"] == 2
    assert res["boundaries"] == [0, 2]
    assert res["clauses"][1]["rule_id"] == "rabt_haythu"


def test_subordinator_indama():
    """Sentence 13: وصل القطار عندما أشرقت الشمس -> Split at عندما."""
    splitter = ClauseSplitter()
    words = make_analyzed_words([
        ("وصل", "verb", "0", "وصل"),
        ("القطار", "noun", "0", "قطار"),
        ("عندما", "conj", "0", "عندما"),
        ("أشرقت", "verb", "0", "أشرق"),
        ("الشمس", "noun", "0", "شمس"),
    ])
    res = splitter.split_sentences_into_clauses(words)
    assert res["n_clauses"] == 2
    assert res["boundaries"] == [0, 2]
    assert res["clauses"][1]["rule_id"] == "rabt_indama"


def test_subordinator_hatta_verb():
    """Sentence 14: اجتهد حتى تنجح -> Split at حتى followed by verb."""
    splitter = ClauseSplitter()
    words = make_analyzed_words([
        ("اجتهد", "verb", "0", "اجتهد"),
        ("حتى", "prep", "0", "حتى"),
        ("تنجح", "verb", "0", "نجح"),
    ])
    res = splitter.split_sentences_into_clauses(words)
    assert res["n_clauses"] == 2
    assert res["boundaries"] == [0, 1]
    assert res["clauses"][1]["rule_id"] == "rabt_hatta"


def test_aw_phrase_vs_clause():
    """Sentence 15: اشرب ماء أو عصيرا (phrase) vs سافر أو ابق هنا (clause)."""
    splitter = ClauseSplitter()
    # Phrase-level: no split
    phrase_words = make_analyzed_words([
        ("اشرب", "verb", "0", "شرب"),
        ("ماء", "noun", "0", "ماء"),
        ("أو", "conj", "0", "أو"),
        ("عصيرا", "noun", "0", "عصير"),
    ])
    res_phrase = splitter.split_sentences_into_clauses(phrase_words)
    assert res_phrase["n_clauses"] == 1

    # Clause-level: split at أو
    clause_words = make_analyzed_words([
        ("سافر", "verb", "0", "سافر"),
        ("أو", "conj", "0", "أو"),
        ("ابق", "verb", "0", "بقي"),
        ("هنا", "adv", "0", "هنا"),
    ])
    res_clause = splitter.split_sentences_into_clauses(clause_words)
    assert res_clause["n_clauses"] == 2
    assert res_clause["boundaries"] == [0, 1]
    assert res_clause["clauses"][1]["rule_id"] == "rabt_aw"


def test_waw_genitive_noun_no_split():
    """Sentence 16: أحب القراءة و كتابة الشعر -> و before noun with idafa does NOT split."""
    splitter = ClauseSplitter()
    words = make_analyzed_words([
        ("أحب", "verb", "0", "أحب"),
        ("القراءة", "noun", "0", "قراءة"),
        ("و", "conj", "0", "و"),
        ("كتابة", "noun", "0", "كتابة"),
        ("الشعر", "noun", "0", "شعر"),
    ])
    res = splitter.split_sentences_into_clauses(words)
    assert res["n_clauses"] == 1
    assert res["boundaries"] == [0]

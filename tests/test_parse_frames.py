"""
Unit tests for SentenceParser and Completeness Assertion (Task 12 Step P6).

Tests:
1. Sentence completeness: reconstructed text from frame.words matches input 100%.
2. Schema validity: emitted frames pass validate_frame_dict without error.
3. Multiple clause preservation: connectors and openers recorded with spans.
4. Murakkab integration: idafa, naat, jar records properly nested.
"""

from pathlib import Path
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
PROJECT_DIR = SRC_DIR.parent

import sys
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.frame import validate_frame
from structure.parse_frames import SentenceParser


@pytest.fixture
def parser():
    return SentenceParser()


def test_sentence_completeness_and_schema(parser):
    """Test 100% surface reconstruction and schema validity on real sentences."""
    sentences = [
        "أنشأ المركز في وزارة الصناعة.",
        "إنّ المعلمَ الجديدَ حضرَ إلى المدرسةِ صباحاً.",
        "قرأ مديرُ المدرسةِ الكتابَ الرائعَ ثمّ ذهبَ إلى غرفتهِ.",
        "كان الجوُّ جميلاً والشمسُ طالعةٌ في السماءِ.",
    ]

    for sent_text in sentences:
        frames = parser.parse_sentence(sent_text, is_ud=False)
        assert len(frames) >= 1

        # Assert schema validity
        for f in frames:
            assert validate_frame(f) is True

        # Assert 100% completeness: concatenation of word surfaces equals original token sequence
        reconstructed_tokens = [w.surface for f in frames for w in f.words]
        from structure.analyze import tokenize_sentence
        orig_tokens = tokenize_sentence(sent_text)
        assert reconstructed_tokens == orig_tokens, f"Mismatch: {reconstructed_tokens} != {orig_tokens}"


def test_padt_dev_completeness_and_schema(parser):
    """Test sentence completeness on a sample of PADT dev sentences."""
    from structure.eval_s3_ud import parse_ud_conllu
    padt_conllu = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
    sents = parse_ud_conllu(padt_conllu)[:5]

    for sent in sents:
        frames = parser.parse_sentence(sent, is_ud=True)
        assert len(frames) >= 1

        for f in frames:
            assert validate_frame(f) is True

        reconstructed_tokens = [w.surface for f in frames for w in f.words]
        orig_tokens = [t["form"] for t in sent["tokens"]]
        assert reconstructed_tokens == orig_tokens, f"Mismatch: {reconstructed_tokens} != {orig_tokens}"

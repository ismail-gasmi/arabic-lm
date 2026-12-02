"""Unit tests for tokenizers: Plain BPE, MorphBPE, and Root+Pattern.

Tests encode -> decode round-trip on 50 hand-picked Arabic words, including:
- الله (Divine name / irregular)
- وبالكتاب (Multiple proclitics + stem)
- مكتوبة (Feminine noun / taa marbuta)
- استعملوها (Prefixed verb + object pronoun enclitic)
- محمد (Proper name)
- 123 (Numeric digits)
"""

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tok_bpe import create_byte_level_bpe_tokenizer, decode_bpe, encode_bpe
from tok_morphbpe import MorphBPETokenizer, split_word_morphemes
from tok_rp import reconstruct_surface_from_rp


TEST_WORDS_50 = [
    "الله",
    "وبالكتاب",
    "مكتوبة",
    "استعملوها",
    "محمد",
    "123",
    "كتاب",
    "الكاتب",
    "مكتوب",
    "يكتبون",
    "سيكتب",
    "فكتبت",
    "وللكتاب",
    "مكتبة",
    "مكاتب",
    "درست",
    "تدريس",
    "مدرسة",
    "المدرسون",
    "بالجامعة",
    "استعمال",
    "مستعمل",
    "علم",
    "يعلمون",
    "تعليم",
    "معلم",
    "معلومات",
    "قال",
    "يقولون",
    "قلت",
    "قولهم",
    "البيت",
    "بيوتهم",
    "سيارة",
    "بالسيارات",
    "في",
    "من",
    "إلى",
    "عن",
    "على",
    "هذا",
    "هذه",
    "الذي",
    "التي",
    "الذين",
    "كان",
    "يكون",
    "أصبح",
    "أمريكا",
    "كمبيوتر",
]


def test_test_words_count():
    assert len(TEST_WORDS_50) == 50


def test_morphbpe_morpheme_split_preserves_characters():
    """Verify that every word in TEST_WORDS_50 splits into pieces that concatenate to itself."""
    for word in TEST_WORDS_50:
        # Without analysis fallback
        pieces = split_word_morphemes(word, None)
        assert "".join(pieces) == word


def test_rp_reconstruction_on_canonical_words():
    """Verify RP reconstruction reproduces canonical surface words."""
    # وبالكتاب
    rebuilt = reconstruct_surface_from_rp(["و", "ب", "ال"], "ك.ت.ب", "12ا3", None)
    assert rebuilt == "وبالكتاب"

    # مكتوبة
    rebuilt = reconstruct_surface_from_rp([], "ك.ت.ب", "م12و3", "ة")
    assert rebuilt == "مكتوبة"

    # استعملوها
    rebuilt = reconstruct_surface_from_rp([], "ع.م.ل", "است123", "وها")
    assert rebuilt == "استعملوها"


def test_plain_bpe_roundtrip():
    """Verify Plain BPE encodes and decodes all 50 test words exactly."""
    from tokenizers import trainers
    tok = create_byte_level_bpe_tokenizer()
    trainer = trainers.BpeTrainer(vocab_size=1000, special_tokens=["<pad>", "<s>", "</s>", "<unk>"])
    # Train on test words
    tok.train_from_iterator([" ".join(TEST_WORDS_50)], trainer=trainer)

    for word in TEST_WORDS_50:
        encoded = encode_bpe(tok, word)
        decoded = decode_bpe(tok, encoded)
        assert decoded == word, f"Plain BPE round-trip failed on {word}: got {decoded}"


def test_saved_plain_bpe_roundtrip_50_words():
    from tok_bpe import load_bpe
    bpe_path = Path("projects/arabic-lm/data/tokenizers/bpe_8000.json")
    if not bpe_path.exists():
        return
    tok = load_bpe(bpe_path)
    for word in TEST_WORDS_50:
        encoded = encode_bpe(tok, word)
        decoded = decode_bpe(tok, encoded)
        assert decoded == word, f"Saved Plain BPE 8k round-trip failed on {word}: got {decoded}"


def test_saved_morphbpe_roundtrip_50_words():
    mbpe_path = Path("projects/arabic-lm/data/tokenizers/morphbpe_8000.json")
    if not mbpe_path.exists():
        return
    mtok = MorphBPETokenizer.from_file(mbpe_path)
    for word in TEST_WORDS_50:
        encoded = mtok.encode(word)
        decoded = mtok.decode(encoded).strip()
        assert decoded == word, f"Saved MorphBPE 8k round-trip failed on {word}: got {decoded}"


def test_saved_rp_roundtrip_50_words():
    from tok_rp import RootPatternTokenizer
    rp_dir = Path("projects/arabic-lm/data/tokenizers/rp_tokenizer")
    if not (rp_dir / "rp_vocab.json").exists():
        return
    rptok = RootPatternTokenizer.load(rp_dir)
    for word in TEST_WORDS_50:
        encoded = rptok.encode(word)
        decoded = rptok.decode(encoded).strip()
        assert decoded == word, f"Saved RP tokenizer round-trip failed on {word}: got {decoded}"


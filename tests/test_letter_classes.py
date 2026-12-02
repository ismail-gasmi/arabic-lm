"""Unit tests for Arabic letter classes, skeletons, and phonetic weights (Task 07)."""

import pytest
from letter_classes import (
    BACK_LETTERS,
    CHAR_TO_PLACE,
    CHAR_TO_SKELETON,
    EMPHATIC_LETTERS,
    PLACE_CLASSES,
    ROUGH_LETTERS,
    SKELETON_CLASSES,
    compute_phonetic_weight,
    get_root_place_multiset,
    get_root_skeleton_multiset,
)


def test_alphabet_coverage():
    # 28 standard Arabic consonants
    alphabet = [
        "ء", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر",
        "ز", "س", "ش", "ص", "ض", "ط", "ظ", "ع", "غ", "ف",
        "ق", "ك", "ل", "م", "ن", "ه", "و", "ي"
    ]
    for letter in alphabet:
        assert letter in CHAR_TO_PLACE, f"Letter {letter} missing in PLACE_CLASSES"
        assert letter in CHAR_TO_SKELETON, f"Letter {letter} missing in SKELETON_CLASSES"


def test_phonetic_weight():
    # تعب -> ت (0) + ع (back: 1) + ب (0) = 1
    assert compute_phonetic_weight("ت.ع.ب") == 1

    # شقي -> ش (rough: 1) + ق (emphatic: 1, back: 1) + ي (0) = 3
    assert compute_phonetic_weight("ش.ق.ي") == 3

    # قضم -> ق (emphatic: 1, back: 1) + ض (emphatic: 1) + م (0) = 3
    assert compute_phonetic_weight("ق.ض.م") == 3

    # خضم -> خ (back: 1) + ض (emphatic: 1) + م (0) = 2
    assert compute_phonetic_weight("خ.ض.م") == 2

    # قصم -> ق (2) + ص (emphatic: 1, rough: 1 = 2) + م (0) = 4
    assert compute_phonetic_weight("ق.ص.م") == 4


def test_multisets():
    # ك.ت.ب -> uvular_velar, coronal_stops, lips
    place_ktb = get_root_place_multiset("ك.ت.ب")
    assert place_ktb == tuple(sorted(["uvular_velar", "coronal_stops", "lips"]))

    # ب.ت.ك -> same place multiset!
    place_btk = get_root_place_multiset("ب.ت.ك")
    assert place_ktb == place_btk

    # Rasm skeleton
    skel_ktb = get_root_skeleton_multiset("ك.ت.ب")
    assert skel_ktb == tuple(sorted(["isolated", "baa", "baa"]))

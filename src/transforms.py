"""Linguistic strip transforms for Arabic text.

Implements the 5 strip transforms defined in Phase 1 (PLAN.md & 01_arabic_batch1.md):
1. remove_marks: drop all harakat/diacritics.
2. shadda_to_double & double_to_shadda: shadda expansion and contraction (H1).
3. dotless: collapse Arabic letters to their ~18 dotless skeleton shapes (rasm).
4. merge_dal_ra: merge dal (د) and raa (ر) into a single shape.
5. edge_dots_only: retain dots on first and last letters of each word only.
"""

import re
from typing import List, Tuple

# Diacritic Unicode ranges:
# Fathatan, Dammatan, Kasratan, Fatha, Damma, Kasra, Shadda, Sukun, Dagger Alif, Maddah
ALL_HARAKAT_RE = re.compile(r"[\u064B-\u0653\u0670]")
VOWELS_NO_SHADDA_RE = re.compile(r"[\u064B-\u0650\u0652\u0653\u0670]")
SHADDA = "\u0651"

# Arabic letter ranges
ARABIC_LETTERS = set(
    "ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىي"
)

# Non-connecting letters (do not connect to following letter in handwriting)
NON_CONNECTING = set("أإآادذرزوؤى")


def remove_marks(text: str) -> str:
    """Drop all harakat (vowels, shadda, sukun, tanwin, dagger alif)."""
    return ALL_HARAKAT_RE.sub("", text)


def remove_vowels_keep_shadda(text: str) -> str:
    """Drop short vowels and tanwin, but preserve shadda."""
    return VOWELS_NO_SHADDA_RE.sub("", text)


def shadda_to_double(text: str) -> str:
    """Replace consonant + shadda with the consonant written twice.

    Handles both unvocalized text (سّ -> سس) and text with attached vowels.
    """
    # Pattern: a letter, followed optionally by a non-shadda vowel, then shadda, or shadda then vowel
    # e.g. كَتَّبَ -> كَتْتَبَ or كَتّ -> كَتْت
    # In simplified strip form (most common in LM tokenization):
    # Consonant C followed by SHADDA -> C + C
    return re.sub(r"([\u0621-\u064A])" + SHADDA, r"\1\1", text)


def double_to_shadda(text: str) -> str:
    """Contract two consecutive identical Arabic consonants into consonant + shadda."""
    return re.sub(r"([\u0621-\u064A])\1", r"\1" + SHADDA, text)


def _char_dotless_initial_medial(c: str) -> str:
    """Map character to its dotless form in initial/medial positions."""
    if c in ("ب", "ت", "ث", "ن", "ي"):
        return "ب"  # The common initial/medial tooth (ٮ)
    if c in ("ج", "ح", "خ"):
        return "ح"
    if c in ("د", "ذ"):
        return "د"
    if c in ("ر", "ز"):
        return "ر"
    if c in ("س", "ش"):
        return "س"
    if c in ("ص", "ض"):
        return "ص"
    if c in ("ط", "ظ"):
        return "ط"
    if c in ("ع", "غ"):
        return "ع"
    if c in ("ف", "ق"):
        return "ف"
    if c in ("أ", "إ", "آ", "ء"):
        return "ا"
    if c == "ة":
        return "ه"
    if c == "ؤ":
        return "و"
    if c == "ئ":
        return "ب"
    if c == "ى":
        return "ى"
    return c


def _char_dotless_final_isolated(c: str) -> str:
    """Map character to its dotless form in final/isolated positions."""
    if c in ("ب", "ت", "ث"):
        return "ب"  # Wide boat
    if c == "ن":
        return "ن"  # Deep bowl
    if c in ("ي", "ى", "ئ"):
        return "ى"  # Tail underneath
    if c in ("ج", "ح", "خ"):
        return "ح"
    if c in ("د", "ذ"):
        return "د"
    if c in ("ر", "ز"):
        return "ر"
    if c in ("س", "ش"):
        return "س"
    if c in ("ص", "ض"):
        return "ص"
    if c in ("ط", "ظ"):
        return "ط"
    if c in ("ع", "غ"):
        return "ع"
    if c in ("ف", "ق"):
        return "ف"
    if c in ("أ", "إ", "آ", "ء"):
        return "ا"
    if c == "ة":
        return "ه"
    if c == "ؤ":
        return "و"
    return c


def dotless(text: str) -> str:
    """Map Arabic text to its ~18 dotless skeleton shapes (rasm).

    Accounts for positional differentiation:
    - Initial / medial: ب, ت, ث, ن, ي share the single tooth.
    - Final / isolated: ب/ت/ث (boat), ن (bowl), ي/ى (tail) retain their distinct skeletal endings.
    - ج/ح/خ -> ح
    - د/ذ -> د
    - ر/ز -> ر
    - س/ش -> س
    - ص/ض -> ص
    - ط/ظ -> ط
    - ع/غ -> ع
    - ف/ق -> ف
    - Hamza variants -> base seats (ا, و, ى)
    - ة -> ه
    """
    # First strip harakat to operate on skeleton
    text_no_marks = remove_marks(text)
    out: List[str] = []
    n = len(text_no_marks)

    for i, c in enumerate(text_no_marks):
        if c not in ARABIC_LETTERS:
            out.append(c)
            continue

        # Check if next char is an Arabic letter (initial or medial)
        has_next_letter = (i + 1 < n) and (text_no_marks[i + 1] in ARABIC_LETTERS)

        if has_next_letter:
            out.append(_char_dotless_initial_medial(c))
        else:
            out.append(_char_dotless_final_isolated(c))

    return "".join(out)


def merge_dal_ra(text: str) -> str:
    """Merge dal (د) and raa (ر) into a single symbol (د).

    Also merges their dotted counterparts ذ and ز into ذ if present.
    """
    text = text.replace("ر", "د")
    text = text.replace("ز", "ذ")
    return text


def edge_dots_only(text: str) -> str:
    """Retain dots on the first and last Arabic letter of each word only.

    All interior letters between the first and last letter have their dots
    stripped to their dotless rasm.
    """
    words = text.split(" ")
    transformed_words: List[str] = []

    for word in words:
        if not word:
            transformed_words.append("")
            continue

        # Find indices of Arabic letters in the word
        letter_indices = [i for i, ch in enumerate(word) if ch in ARABIC_LETTERS]

        if len(letter_indices) <= 2:
            # Word has 0, 1, or 2 letters; all letters are edges, keep dots
            transformed_words.append(word)
        else:
            first_idx = letter_indices[0]
            last_idx = letter_indices[-1]

            prefix = word[: first_idx + 1]
            middle = word[first_idx + 1 : last_idx]
            suffix = word[last_idx:]

            transformed_middle = dotless(middle)
            transformed_words.append(prefix + transformed_middle + suffix)

    return " ".join(transformed_words)


def evaluate_h1_round_trip(words: List[str]) -> Tuple[int, int, float]:
    """Evaluate Hypothesis H1: double_to_shadda(shadda_to_double(x)) == x.

    Returns:
        (total_words_tested, words_round_tripped, percentage_success)
    """
    total = 0
    passed = 0
    for w in words:
        if not w:
            continue
        total += 1
        doubled = shadda_to_double(w)
        contracted = double_to_shadda(doubled)
        if contracted == w:
            passed += 1

    pct = (passed / total * 100.0) if total > 0 else 0.0
    return total, passed, round(pct, 2)

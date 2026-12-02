"""Taxonomies and Feature Representations for Arabic Consonants (Task 07).

Defines:
  1. Articulatory Place Classes (Makharij)
  2. Rasm Dot Skeleton Archetypes
  3. Phonetic Intensity Features (Emphatic, Back, Rough)
  4. Composite Sound Weight Formula
"""

from typing import Dict, List, Set, Tuple

# 1. Place of Articulation (Makharij)
PLACE_CLASSES: Dict[str, Set[str]] = {
    "throat": {"ء", "ه", "ع", "ح", "غ", "خ"},
    "uvular_velar": {"ق", "ك"},
    "palatal": {"ج", "ش", "ي"},
    "coronal_stops": {"ت", "د", "ط", "ث", "ذ", "ظ", "ض"},
    "sibilants": {"س", "ز", "ص"},
    "lips": {"ب", "م", "و", "ف"},
    "liquids": {"ل", "ر", "ن"},
}

CHAR_TO_PLACE: Dict[str, str] = {}
for p_name, chars in PLACE_CLASSES.items():
    for c in chars:
        CHAR_TO_PLACE[c] = p_name

# 2. Dot Skeleton (Rasm Archetypes)
SKELETON_CLASSES: Dict[str, Set[str]] = {
    "baa": {"ب", "ت", "ث", "ن", "ي"},
    "haa": {"ج", "ح", "خ"},
    "daal": {"د", "ذ"},
    "raa": {"ر", "ز"},
    "seen": {"س", "ش"},
    "saad": {"ص", "ض"},
    "taa": {"ط", "ظ"},
    "ayn": {"ع", "غ"},
    "faa": {"ف", "ق"},
    "isolated": {"ء", "ه", "و", "ك", "ل", "م"},
}

CHAR_TO_SKELETON: Dict[str, str] = {}
for s_name, chars in SKELETON_CLASSES.items():
    for c in chars:
        CHAR_TO_SKELETON[c] = s_name

# 3. Phonetic Intensity Features
EMPHATIC_LETTERS: Set[str] = {"ص", "ض", "ط", "ظ", "ق"}
BACK_LETTERS: Set[str] = {"ق", "خ", "غ", "ح", "ع"}
ROUGH_LETTERS: Set[str] = {"ش", "س", "ص", "ز"}


def get_root_consonants(root: str) -> List[str]:
    """Extract list of radical consonants from a dotted root string (e.g. 'ك.ت.ب')."""
    return [c for c in root.split(".") if c and c != "#"]


def compute_phonetic_weight(root: str) -> int:
    """Compute composite sound intensity weight W(R).

    Each radical adds:
      +1 if emphatic (ص ض ط ظ ق)
      +1 if back/guttural (ق خ غ ح ع)
      +1 if rough/strident (ش س ص ز)
    """
    consonants = get_root_consonants(root)
    weight = 0
    for c in consonants:
        if c in EMPHATIC_LETTERS:
            weight += 1
        if c in BACK_LETTERS:
            weight += 1
        if c in ROUGH_LETTERS:
            weight += 1
    return weight


def get_root_place_multiset(root: str) -> Tuple[str, ...]:
    """Return sorted tuple of place-of-articulation classes for a root."""
    consonants = get_root_consonants(root)
    places = [CHAR_TO_PLACE.get(c, "unknown") for c in consonants]
    return tuple(sorted(places))


def get_root_skeleton_multiset(root: str) -> Tuple[str, ...]:
    """Return sorted tuple of rasm skeleton classes for a root."""
    consonants = get_root_consonants(root)
    skeletons = [CHAR_TO_SKELETON.get(c, "unknown") for c in consonants]
    return tuple(sorted(skeletons))

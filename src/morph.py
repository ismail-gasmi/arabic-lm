"""CAMeL Tools morphology wrapper for Arabic LM project.

Provides utilities for analyzing Arabic words to extract roots, patterns,
lemmas, and grammatical features using CAMeL Tools' builtin morphology database.
"""

from typing import Any, Dict, List, Optional, Set, Tuple
from camel_tools.morphology.analyzer import Analyzer
from camel_tools.morphology.database import MorphologyDB
from camel_tools.utils.normalize import normalize_alef_ar

DIACRITICS: Set[str] = set("\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0670")
FALLBACK_DIACRITIC_COUNT: int = 0

_ANALYZER_INSTANCE: Optional[Analyzer] = None


def parse_letter_diacritics(s: str) -> List[Tuple[str, Set[str]]]:
    """Parse string into list of (base_char, set_of_diacritics)."""
    res: List[Tuple[str, Set[str]]] = []
    curr_base: Optional[str] = None
    curr_diacs: Set[str] = set()
    for ch in s:
        if ch in DIACRITICS:
            if curr_base is not None:
                curr_diacs.add(ch)
        else:
            if curr_base is not None:
                res.append((curr_base, curr_diacs))
            curr_base = ch
            curr_diacs = set()
    if curr_base is not None:
        res.append((curr_base, curr_diacs))
    return res


def is_analysis_compatible(word_parsed: List[Tuple[str, Set[str]]], cand_diac: str) -> bool:
    """Check if candidate's diacritics contain all harakat explicitly written in word."""
    cand_parsed = parse_letter_diacritics(cand_diac)
    if len(word_parsed) != len(cand_parsed):
        return False
    for (w_b, w_d), (c_b, c_d) in zip(word_parsed, cand_parsed):
        if normalize_alef_ar(w_b) != normalize_alef_ar(c_b):
            return False
        # Every mark written in word must be present in candidate diac
        if not w_d.issubset(c_d):
            return False
    return True


def analyses_compatible_with_diacritics(
    word: str,
    analyses: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Filter analyses to keep only those compatible with diacritics written in word.

    If no analysis matches, keeps all analyses and increments FALLBACK_DIACRITIC_COUNT.
    """
    global FALLBACK_DIACRITIC_COUNT
    if not analyses:
        return analyses

    word_parsed = parse_letter_diacritics(word)
    has_diacritics = any(len(d) > 0 for _, d in word_parsed)
    if not has_diacritics:
        return analyses

    compatible = [a for a in analyses if is_analysis_compatible(word_parsed, a.get("diac", ""))]
    if not compatible:
        FALLBACK_DIACRITIC_COUNT += 1
        return analyses

    return compatible


def get_analyzer(flags: str = "a") -> Analyzer:
    """Return a cached Analyzer instance using the builtin MSA database."""
    global _ANALYZER_INSTANCE
    if _ANALYZER_INSTANCE is None:
        db = MorphologyDB.builtin_db(flags=flags)
        _ANALYZER_INSTANCE = Analyzer(db)
    return _ANALYZER_INSTANCE


def analyze_word(word: str) -> List[Dict[str, Any]]:
    """Return all morphological analyses for a given Arabic word."""
    analyzer = get_analyzer()
    return analyzer.analyze(word)


def get_roots_and_patterns(word: str) -> Tuple[Set[str], Set[str]]:
    """Extract sets of possible roots and patterns for a word."""
    analyses = analyze_word(word)
    roots = {a["root"] for a in analyses if a.get("root")}
    patterns = {a["pattern"] for a in analyses if a.get("pattern")}
    return roots, patterns


def summarize_analyses(word: str) -> str:
    """Return a human-readable summary of morphological analyses."""
    analyses = analyze_word(word)
    roots, patterns = get_roots_and_patterns(word)
    lines = [
        f"Analyses for '{word}': {len(analyses)} found",
        f"Roots: {sorted(list(roots))}",
        f"Patterns: {sorted(list(patterns))}",
    ]
    for i, a in enumerate(analyses[:10], start=1):
        lines.append(
            f"  [{i}] pos={a.get('pos')} | root={a.get('root')} | "
            f"pattern={a.get('pattern')} | diac={a.get('diac')} | gloss={a.get('gloss')}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "كتب"
    print(summarize_analyses(target))

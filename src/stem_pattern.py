"""Morphological extraction of roots, stem patterns, and clitics from CAMeL Tools analyses.

Given a CAMeL morphological analysis dictionary, extracts:
- root: Arabic root (e.g. 'ك.ت.ب')
- stem_pattern: diacritized stem with root radicals replaced by 1, 2, 3 (4),
  stripped of proclitics, enclitics, and case/mood inflection endings.
- proclitics: list of attached prefixes (e.g. ['وَ', 'بِ', 'ال'])
- enclitic: attached pronominal suffix (e.g. '3mp_poss') or None
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from camel_tools.utils.dediac import dediac_ar

CASE_MOOD_DIACRITICS = set(["\u064E", "\u064F", "\u0650", "\u064B", "\u064C", "\u064D", "\u0652"])


def extract_stem_pattern(
    analysis: Dict[str, Any],
) -> Tuple[Optional[str], Optional[str], List[str], Optional[str]]:
    """Extract (root, stem_pattern, proclitics, enclitic) from a single CAMeL analysis dict.

    Args:
        analysis: Dictionary produced by CAMeL Tools morphological analyzer/disambiguator.

    Returns:
        Tuple of:
            root: Root string (e.g. 'ك.ت.ب') or None if non-root/particle.
            stem_pattern: Diacritized stem pattern (e.g. '1ا2ِ3', 'مَ1ْ2ُو3') or None.
            proclitics: List of proclitic surface forms (e.g. ['وَ', 'بِ', 'ال']).
            enclitic: Enclitic category tag (e.g. '3mp_poss') or None.
    """
    if not analysis:
        return None, None, [], None

    pattern = analysis.get("pattern")
    bwtok = analysis.get("bwtok", "")
    root = analysis.get("root")
    pos = analysis.get("pos")

    # Filter out non-roots, empty roots, and foreign / NTWS items
    if not pattern or not root or root in ("0", "None", "NOT_IN_LEXICON"):
        return None, None, [], None

    # Parse bwtok tokens for clitics
    tokens = bwtok.split("_")
    proclitics = [t.rstrip("+") for t in tokens if t.endswith("+")]
    enclitic_tokens = [t.lstrip("+") for t in tokens if t.startswith("+")]

    # Normalize initial wasla in pattern
    curr = pattern.replace("ٱ", "ا")

    # Strip proclitics from pattern start
    for prc in proclitics:
        clean_prc = prc.replace("ٱ", "ا")
        if curr.startswith(clean_prc):
            curr = curr[len(clean_prc):]
        else:
            unv_prc = dediac_ar(clean_prc)
            unv_curr = dediac_ar(curr)
            if unv_curr.startswith(unv_prc):
                chars_matched = 0
                idx = 0
                while idx < len(curr) and chars_matched < len(unv_prc):
                    if curr[idx] not in CASE_MOOD_DIACRITICS:
                        chars_matched += 1
                    idx += 1
                curr = curr[idx:]

    # Enclitic info
    enc0 = analysis.get("enc0", "0")
    enclitic = None if enc0 == "0" else enc0

    # Strip enclitics and inflectional endings from pattern end
    for enc in reversed(enclitic_tokens):
        clean_enc = enc.replace("ٱ", "ا")
        if curr.endswith(clean_enc):
            curr = curr[:-len(clean_enc)]
        else:
            unv_enc = dediac_ar(clean_enc)
            if unv_enc and dediac_ar(curr).endswith(unv_enc):
                chars_matched = 0
                idx = len(curr)
                while idx > 0 and chars_matched < len(unv_enc):
                    idx -= 1
                    if curr[idx] not in CASE_MOOD_DIACRITICS:
                        chars_matched += 1
                curr = curr[:idx]

    # Strip trailing case or mood diacritics
    while curr and curr[-1] in CASE_MOOD_DIACRITICS:
        curr = curr[:-1]

    # Normalize final trailing hamza or wasla artifacts
    curr = curr.strip()

    return root, curr, proclitics, enclitic


def extract_unvowelled_stem_pattern(
    analysis: Dict[str, Any],
) -> Tuple[Optional[str], Optional[str], List[str], Optional[str]]:
    """Extract (root, unvowelled_stem_pattern, proclitics, enclitic) from CAMeL analysis."""
    root, stem_pat, proclitics, enclitic = extract_stem_pattern(analysis)
    if stem_pat is not None:
        unv_pat = dediac_ar(stem_pat)
    else:
        unv_pat = None
    return root, unv_pat, proclitics, enclitic

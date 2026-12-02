"""
Morphological Analyzer for Grammatical Structure Rules.

Extracts top-k (<= 4) CAMeL analyses per word with the linguistic features
needed by structural rules:
  - pos (part-of-speech)
  - prc0, prc1, prc2, prc3 (proclitics)
  - enc0 (enclitic / pronominal suffix)
  - stt (definite, indefinite, construct, or na)
  - gen (masculine, feminine, or na)
  - num (singular, dual, plural, or na)
  - diptote (boolean flag)
  - lex (lexical stem / lemma)

CRITICAL INVARIANT:
  Gold case is NEVER an input.
  The analysis object contains NO 'case' or 'cas' key under any circumstances.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import re

_MLE_DISAMBIGUATOR = None
_ANALYSIS_CACHE: Dict[str, List[Dict[str, Any]]] = {}
_CACHE_HITS: int = 0
_CACHE_MISSES: int = 0


def get_disambiguator():
    """Lazily load CAMeL MLE disambiguator."""
    global _MLE_DISAMBIGUATOR
    if _MLE_DISAMBIGUATOR is None:
        from camel_tools.disambig.mle import MLEDisambiguator
        _MLE_DISAMBIGUATOR = MLEDisambiguator.pretrained("calima-msa-r13", top=4)
    return _MLE_DISAMBIGUATOR


def get_cache_stats() -> Dict[str, int]:
    """Return cache performance statistics."""
    return {
        "hits": _CACHE_HITS,
        "misses": _CACHE_MISSES,
        "size": len(_ANALYSIS_CACHE),
    }


def reset_cache():
    """Reset the word analysis cache."""
    global _ANALYSIS_CACHE, _CACHE_HITS, _CACHE_MISSES
    _ANALYSIS_CACHE.clear()
    _CACHE_HITS = 0
    _CACHE_MISSES = 0


def _normalize_stt(stt_raw: str, prc0: str, enc0: str) -> str:
    """Normalize state feature into standard values: def, indef, cons, na."""
    if stt_raw in ("d", "def") or prc0 == "Al_det":
        return "def"
    if enc0 not in ("0", "na", None, ""):
        return "cons"
    if stt_raw in ("c", "cons"):
        return "cons"
    if stt_raw in ("i", "indef"):
        return "indef"
    return "na"


def _clean_analysis_dict(raw: Dict[str, Any], score: float) -> Dict[str, Any]:
    """Extract required features while strictly stripping any case information."""
    prc0 = str(raw.get("prc0", "0"))
    prc1 = str(raw.get("prc1", "0"))
    prc2 = str(raw.get("prc2", "0"))
    prc3 = str(raw.get("prc3", "0"))
    enc0 = str(raw.get("enc0", "0"))
    stt_raw = str(raw.get("stt", "na"))
    stt = _normalize_stt(stt_raw, prc0, enc0)

    # Diptote detection
    diptote = False
    if raw.get("diptote") in (True, "y", "1"):
        diptote = True
    elif "diptote" in str(raw.get("pattern", "")) or raw.get("pos") == "noun_prop":
        diptote = True

    # Build clean analysis dict WITHOUT case/cas or mod/mood
    clean = {
        "pos": str(raw.get("pos", "unk")),
        "asp": str(raw.get("asp", "na")),
        "prc0": prc0,
        "prc1": prc1,
        "prc2": prc2,
        "prc3": prc3,
        "enc0": enc0,
        "stt": stt,
        "gen": str(raw.get("gen", "na")),
        "num": str(raw.get("num", "na")),
        "vox": str(raw.get("vox", "na")),
        "diptote": diptote,
        "lex": str(raw.get("lex", "")),
        "score": float(score),
    }

    # Explicit safeguard: ensure case and mood keys cannot exist in inputs
    assert "cas" not in clean, "Violation: 'cas' must never be in clean analysis"
    assert "case" not in clean, "Violation: 'case' must never be in clean analysis"
    assert "mod" not in clean, "Violation: 'mod' must never be in clean analysis"
    assert "mood" not in clean, "Violation: 'mood' must never be in clean analysis"

    return clean


# Arabic and universal punctuation regex
PUNCTUATION_PATTERN = re.compile(
    r"([\s]+)|"  # whitespace
    r"([،؛؟!؟\.\,\:\;\(\)\[\]\{\}\<\>«»\"\'\-\/\\\—\–\…])"  # punctuation marks
)


def tokenize_sentence(sentence: str) -> List[str]:
    """Tokenize a sentence into words and isolated punctuation tokens."""
    tokens = []
    # Split on punctuation while capturing delimiters
    for part in re.split(r"([،؛؟!؟\.\,\:\;\(\)\[\]\{\}\<\>«»\"\'\-\/\\\—\–\…\s])", sentence):
        if part and not part.isspace():
            tokens.append(part.strip())
    return tokens


def analyze_words(words: List[str], top_k: int = 4) -> List[Dict[str, Any]]:
    """
    Analyze a list of surface words.
    Punctuation tokens are directly assigned pos='punc' without calling CAMeL.
    Returns a list of dicts:
      [{"surface": word, "analyses": [clean_analysis_dict, ...]}, ...]
    """
    global _CACHE_HITS, _CACHE_MISSES

    results: List[Dict[str, Any]] = []
    uncached_words: List[Tuple[int, str]] = []

    for idx, word in enumerate(words):
        cleaned_word = word.strip()
        if not cleaned_word:
            continue

        # Check if pure punctuation
        if re.match(r"^[،؛؟!؟\.\,\:\;\(\)\[\]\{\}\<\>«»\"\'\-\/\\\—\–\…]+$", cleaned_word):
            punc_analysis = {
                "pos": "punc",
                "asp": "na",
                "prc0": "0",
                "prc1": "0",
                "prc2": "0",
                "prc3": "0",
                "enc0": "0",
                "stt": "na",
                "gen": "na",
                "num": "na",
                "diptote": False,
                "lex": cleaned_word,
                "score": 1.0,
            }
            results.append({
                "surface": cleaned_word,
                "analyses": [punc_analysis],
            })
            continue

        if cleaned_word in _ANALYSIS_CACHE:
            _CACHE_HITS += 1
            results.append({
                "surface": cleaned_word,
                "analyses": [dict(a) for a in _ANALYSIS_CACHE[cleaned_word][:top_k]],
            })
        else:
            _CACHE_MISSES += 1
            results.append({"surface": cleaned_word, "analyses": []})
            uncached_words.append((len(results) - 1, cleaned_word))

    # Second pass: disambiguate uncached words
    if uncached_words:
        mle = get_disambiguator()
        batch_words = [w for _, w in uncached_words]
        disambiguations = mle.disambiguate(batch_words)

        for (res_idx, word), dis in zip(uncached_words, disambiguations):
            cand_analyses = []
            for pred in dis.analyses[:top_k]:
                clean = _clean_analysis_dict(pred.analysis, pred.score)
                cand_analyses.append(clean)

            if not cand_analyses:
                cand_analyses.append({
                    "pos": "unk",
                    "asp": "na",
                    "prc0": "0",
                    "prc1": "0",
                    "prc2": "0",
                    "prc3": "0",
                    "enc0": "0",
                    "stt": "na",
                    "gen": "na",
                    "num": "na",
                    "diptote": False,
                    "lex": word,
                    "score": 0.0,
                })

            _ANALYSIS_CACHE[word] = cand_analyses
            results[res_idx]["analyses"] = [dict(a) for a in cand_analyses[:top_k]]

    return results


def analyze_sentence(sentence: str, top_k: int = 4) -> List[Dict[str, Any]]:
    """Tokenize by words and punctuation, and analyze tokens in sentence."""
    tokens = tokenize_sentence(sentence)
    return analyze_words(tokens, top_k=top_k)


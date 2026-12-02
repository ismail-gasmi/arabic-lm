"""
Measurement script for Task 10 E0: Setup check - punctuation glued to words.

Measures:
  1. On dev_wiki (all 1.41M words) and train_wiki (first 5M words):
     - Share of whitespace words with punctuation glued on (start or end).
     - Share of whitespace words that are punctuation only.
  2. For RP v2 tokenizer:
     - Fallback rate on glued words vs punctuation-removed words.
  3. For BPE 8k tokenizer:
     - Tokens per word on glued words vs punctuation-removed words.
  4. Entries of results/unseen_words_dev.json occurring in dev_wiki only in glued form.
Saves results to projects/arabic-lm/results/e0_punctuation_check.json.
"""

import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tokenizers import Tokenizer
from tok_rp import RootPatternTokenizer
from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("measure_e0")

# Character set for punctuation
PUNCT_CHARS = set("،؛؟!؟.,:;()[]{}<>«»\"'-/\\—–…ـ")
PUNCT_ONLY_RE = re.compile(r"^[،؛؟!؟\.\,\:\;\(\)\[\]\{\}\<\>«»\"\'\-\/\\\—\–\…\ـ]+$")
PUNCT_GLUED_RE = re.compile(r"^[،؛؟!؟\.\,\:\;\(\)\[\]\{\}\<\>«»\"\'\-\/\\\—\–\…\ـ]+|[،؛؟!؟\.\,\:\;\(\)\[\]\{\}\<\>«»\"\'\-\/\\\—\–\…\ـ]+$")
PUNCT_STRIP_RE = re.compile(r"^[\s\.,;:!?\"'()\[\]{}«»\-_/\\،؛؟—–…ـ]+|[\s\.,;:!?\"'()\[\]{}«»\-_/\\،؛؟—–…ـ]+$")


def analyze_corpus_punctuation(corpus_path: Path, max_words: int = None) -> Dict[str, Any]:
    """Analyze punctuation statistics on raw whitespace-split words."""
    total_words = 0
    punct_only_count = 0
    glued_punct_count = 0  # has glued punctuation on start or end, but not punct only
    pure_lexical_count = 0

    glued_samples = []

    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            clean = remove_marks(line).replace("ٱ", "ا").strip()
            if not clean:
                continue
            words = clean.split()
            for w in words:
                total_words += 1
                if PUNCT_ONLY_RE.match(w):
                    punct_only_count += 1
                elif PUNCT_GLUED_RE.search(w):
                    glued_punct_count += 1
                    if len(glued_samples) < 10:
                        glued_samples.append(w)
                else:
                    pure_lexical_count += 1

                if max_words and total_words >= max_words:
                    break
            if max_words and total_words >= max_words:
                break

    return {
        "corpus": corpus_path.name,
        "total_words": total_words,
        "punct_only_count": punct_only_count,
        "punct_only_share_pct": round(punct_only_count / total_words * 100.0, 2) if total_words else 0.0,
        "glued_punct_count": glued_punct_count,
        "glued_punct_share_pct": round(glued_punct_count / total_words * 100.0, 2) if total_words else 0.0,
        "pure_lexical_count": pure_lexical_count,
        "pure_lexical_share_pct": round(pure_lexical_count / total_words * 100.0, 2) if total_words else 0.0,
        "glued_samples": glued_samples,
    }


def compare_tokenizers_on_glued(
    sample_glued_words: List[str],
    rp_tok: RootPatternTokenizer,
    bpe_tok: Any,
) -> Dict[str, Any]:
    """Compare tokenizer metrics on glued words vs punctuation-stripped equivalents."""
    glued_words = []
    stripped_words = []

    for w in sample_glued_words:
        stripped = PUNCT_STRIP_RE.sub("", w)
        if stripped and stripped != w:
            glued_words.append(w)
            stripped_words.append(stripped)

    n = len(glued_words)
    logger.info("Evaluating tokenizers on %d glued vs stripped word pairs...", n)

    # 1. RP Tokenizer fallback rate
    # A word uses fallback if any token ID in its encoding is [FB:...] or [UNK]
    fb_prefix = "[FB:"
    rp_fb_glued = 0
    rp_fb_stripped = 0

    for w_g, w_s in zip(glued_words, stripped_words):
        ids_g = rp_tok.encode(w_g)
        ids_s = rp_tok.encode(w_s)

        has_fb_g = any(rp_tok.id_to_token.get(i, "").startswith(fb_prefix) or rp_tok.id_to_token.get(i, "") == "[UNK]" for i in ids_g)
        has_fb_s = any(rp_tok.id_to_token.get(i, "").startswith(fb_prefix) or rp_tok.id_to_token.get(i, "") == "[UNK]" for i in ids_s)

        if has_fb_g:
            rp_fb_glued += 1
        if has_fb_s:
            rp_fb_stripped += 1

    rp_fallback_rate_glued = (rp_fb_glued / n * 100.0) if n else 0.0
    rp_fallback_rate_stripped = (rp_fb_stripped / n * 100.0) if n else 0.0

    # 2. BPE 8k tokens per word
    bpe_tokens_glued = sum(len(bpe_tok.encode(w_g).ids) for w_g in glued_words)
    bpe_tokens_stripped = sum(len(bpe_tok.encode(w_s).ids) for w_s in stripped_words)

    bpe_tpw_glued = round(bpe_tokens_glued / n, 3) if n else 0.0
    bpe_tpw_stripped = round(bpe_tokens_stripped / n, 3) if n else 0.0

    return {
        "num_pairs_evaluated": n,
        "rp_tokenizer": {
            "fallback_rate_glued_pct": round(rp_fallback_rate_glued, 2),
            "fallback_rate_stripped_pct": round(rp_fallback_rate_stripped, 2),
            "glued_fallback_count": rp_fb_glued,
            "stripped_fallback_count": rp_fb_stripped,
        },
        "bpe8k_tokenizer": {
            "tokens_per_word_glued": bpe_tpw_glued,
            "tokens_per_word_stripped": bpe_tpw_stripped,
            "inflation_from_glued_pct": round((bpe_tpw_glued - bpe_tpw_stripped) / bpe_tpw_stripped * 100.0, 2) if bpe_tpw_stripped else 0.0,
        },
    }


def check_unseen_glued_coverage(
    unseen_words_path: Path,
    dev_wiki_path: Path,
) -> Dict[str, Any]:
    """Check how many entries of unseen_words_dev.json occur in dev_wiki ONLY in glued form."""
    with open(unseen_words_path, "r", encoding="utf-8") as f:
        unseen_dict = json.load(f)

    unseen_set = set(unseen_dict.keys())
    logger.info("Loaded %d unseen dev words from %s", len(unseen_set), unseen_words_path.name)

    # Count occurrences in dev_wiki as:
    # 1. exact whitespace token match: clean.split()
    # 2. glued inside whitespace token: e.g. "الصناعة." has "الصناعة"
    exact_seen: Set[str] = set()
    glued_only: Set[str] = set()
    found_any: Set[str] = set()

    with open(dev_wiki_path, "r", encoding="utf-8") as f:
        for line in f:
            clean = remove_marks(line).replace("ٱ", "ا").strip()
            if not clean:
                continue
            words = clean.split()
            for w in words:
                if w in unseen_set:
                    exact_seen.add(w)
                    found_any.add(w)
                else:
                    stripped = PUNCT_STRIP_RE.sub("", w)
                    if stripped in unseen_set:
                        found_any.add(stripped)

    glued_only = found_any - exact_seen

    logger.info(
        "Unseen words dev: %d total entries; %d seen as exact whitespace tokens, %d seen ONLY in glued form",
        len(unseen_set),
        len(exact_seen),
        len(glued_only),
    )

    return {
        "total_unseen_entries": len(unseen_set),
        "exact_whitespace_occurrences_count": len(exact_seen),
        "glued_only_count": len(glued_only),
        "glued_only_share_pct": round(len(glued_only) / len(unseen_set) * 100.0, 2) if unseen_set else 0.0,
        "sample_glued_only": sorted(list(glued_only))[:20],
    }


def main():
    splits_dir = PROJECT_DIR / "data" / "splits"
    dev_wiki = splits_dir / "dev_wiki.txt"
    train_wiki = splits_dir / "train_wiki.txt"
    unseen_json = PROJECT_DIR / "results" / "unseen_words_dev.json"
    rp_dir = PROJECT_DIR / "data" / "tokenizers" / "rp_tokenizer"
    bpe_path = PROJECT_DIR / "data" / "tokenizers" / "bpe_8000.json"
    out_json = PROJECT_DIR / "results" / "e0_punctuation_check.json"

    # 1. Corpus punctuation stats
    logger.info("--- Part 1: Analyzing dev_wiki punctuation ---")
    dev_stats = analyze_corpus_punctuation(dev_wiki, max_words=None)
    logger.info("Dev stats: %s", dev_stats)

    logger.info("--- Part 1: Analyzing train_wiki (first 5M words) punctuation ---")
    train_stats = analyze_corpus_punctuation(train_wiki, max_words=5000000)
    logger.info("Train stats: %s", train_stats)

    # 2. Collect sample glued words for tokenizer evaluation
    sample_glued = []
    with open(dev_wiki, "r", encoding="utf-8") as f:
        for line in f:
            clean = remove_marks(line).replace("ٱ", "ا").strip()
            if not clean:
                continue
            for w in clean.split():
                if not PUNCT_ONLY_RE.match(w) and PUNCT_GLUED_RE.search(w):
                    sample_glued.append(w)
                    if len(sample_glued) >= 5000:
                        break
            if len(sample_glued) >= 5000:
                break

    # 3. Tokenizer comparison
    logger.info("--- Part 2: Comparing RP and BPE on glued words ---")
    rp_tok = RootPatternTokenizer.load(rp_dir)
    bpe_tok = Tokenizer.from_file(str(bpe_path))
    tok_comparison = compare_tokenizers_on_glued(sample_glued, rp_tok, bpe_tok)
    logger.info("Tokenizer comparison: %s", tok_comparison)

    # 4. Unseen words glued coverage
    logger.info("--- Part 3: Checking unseen words dev glued-only coverage ---")
    unseen_glued = check_unseen_glued_coverage(unseen_json, dev_wiki)
    logger.info("Unseen glued check: %s", unseen_glued)

    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dev_wiki_punctuation": dev_stats,
        "train_wiki_5M_punctuation": train_stats,
        "tokenizer_impact": tok_comparison,
        "unseen_dev_glued_coverage": unseen_glued,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    logger.info("Saved E0 punctuation check to %s", out_json)

    print("\n=================== E0 MEASUREMENT SUMMARY ===================")
    print(f"dev_wiki: {dev_stats['total_words']} words")
    print(f"  Glued punctuation:  {dev_stats['glued_punct_count']} ({dev_stats['glued_punct_share_pct']}%)")
    print(f"  Punctuation only:   {dev_stats['punct_only_count']} ({dev_stats['punct_only_share_pct']}%)")
    print(f"train_wiki (5M words): {train_stats['total_words']} words")
    print(f"  Glued punctuation:  {train_stats['glued_punct_count']} ({train_stats['glued_punct_share_pct']}%)")
    print(f"  Punctuation only:   {train_stats['punct_only_count']} ({train_stats['punct_only_share_pct']}%)")
    print("\nTokenizer impact on glued words vs stripped:")
    print(f"  RP fallback rate:   {tok_comparison['rp_tokenizer']['fallback_rate_glued_pct']}% glued -> {tok_comparison['rp_tokenizer']['fallback_rate_stripped_pct']}% stripped")
    print(f"  BPE 8k tokens/word: {tok_comparison['bpe8k_tokenizer']['tokens_per_word_glued']} glued -> {tok_comparison['bpe8k_tokenizer']['tokens_per_word_stripped']} stripped (+{tok_comparison['bpe8k_tokenizer']['inflation_from_glued_pct']}% inflation)")
    print("\nUnseen dev words occurring ONLY in glued form:")
    print(f"  {unseen_glued['glued_only_count']} out of {unseen_glued['total_unseen_entries']} entries ({unseen_glued['glued_only_share_pct']}%)")
    print("==============================================================")


if __name__ == "__main__":
    main()

"""
Extract Morphology-Focused Unseen-Word Test Sets for Task 09 S6 (and Task 10).

Builds:
  - projects/arabic-lm/results/unseen_morph_dev.json (from all 1.41M words of dev_wiki.txt)
  - projects/arabic-lm/results/unseen_morph_test.json (from test_wiki.txt, NOT scored)

Groups:
  (i)   word form never seen in train, root and pattern both in RP vocabulary, NOT proper noun (CAMeL pos != noun_prop).
  (ii)  pattern in vocabulary, root seen fewer than 5 times in train (including novel roots).
  (iii) fallback (all other unseen words, kept for reference).

Windowing:
  128-word windows over the full text from word 0 (create_128_word_windows).
  Occurrences at word_idx >= 1 within each window.
"""

import json
import logging
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.data import create_128_word_windows, load_corpus_words
from tok_rp import (
    RootPatternTokenizer,
    derive_unvowelled_pattern,
    get_mle,
    peel_clitics_and_stem,
    reconstruct_surface_from_rp,
)
from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("unseen_morph_s6")

DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670\u0640]")
PUNCT_STRIP_RE = re.compile(r"^[\s\.,;:!?\"'()\[\]{}«»\-_/\\،؛؟]+|[\s\.,;:!?\"'()\[\]{}«»\-_/\\،؛؟]+$")
ARABIC_LETTERS_ONLY_RE = re.compile(r"^[\u0621-\u064A]+$")


def get_train_vocabulary(splits_dir: Path, cache_path: Path) -> Set[str]:
    """Load or compute set of all unvowelled words seen in train splits."""
    if cache_path.exists():
        logger.info("Loading cached train vocabulary from %s...", cache_path)
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    logger.info("Building train vocabulary from train_*.txt splits...")
    t0 = time.time()
    train_vocab: Set[str] = set()

    for train_file in sorted(splits_dir.glob("train_*.txt")):
        if train_file.stat().st_size == 0:
            continue
        logger.info("Reading %s...", train_file.name)
        with open(train_file, "r", encoding="utf-8") as f:
            for line in f:
                clean_line = DIACRITICS_RE.sub("", line).replace("ٱ", "ا")
                for raw_w in clean_line.split():
                    clean_w = PUNCT_STRIP_RE.sub("", raw_w)
                    if clean_w and ARABIC_LETTERS_ONLY_RE.match(clean_w):
                        train_vocab.add(clean_w)

    logger.info("Built train vocab with %d distinct words in %.2fs", len(train_vocab), time.time() - t0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(train_vocab, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Saved train vocab cache to %s", cache_path)
    return train_vocab


def classify_unseen_word(
    word: str,
    analysis: Optional[Dict[str, Any]],
    rp_tok: RootPatternTokenizer,
    root_counts: Dict[str, int],
) -> Tuple[str, Dict[str, Any]]:
    """Classify an unseen word into group_i, group_ii, or group_iii."""
    meta = {
        "word": word,
        "group": "group_iii",
        "root": None,
        "pattern": None,
        "pos": None,
        "root_freq_train": 0,
    }

    # Whole-word token in RP vocabulary is treated as fallback group_iii
    if word in rp_tok.whole_words:
        return "group_iii", meta

    if not analysis:
        return "group_iii", meta

    pos = analysis.get("pos", "unk")
    meta["pos"] = pos
    root = analysis.get("root")

    # NTWS (non-terminal word string), digits, foreign, or missing root
    if not root or root in ("NTWS", "DIGIT", "FOREIGN", "O"):
        return "group_iii", meta

    prc, stem, enc = peel_clitics_and_stem(word, analysis)
    unv_pat = derive_unvowelled_pattern(stem, root)

    if not unv_pat:
        return "group_iii", meta

    meta["root"] = root
    meta["pattern"] = unv_pat
    meta["root_freq_train"] = root_counts.get(root, 0)

    clitics_ok = all(p in rp_tok.proclitics for p in prc) and all(e in rp_tok.enclitics for e in enc)
    rebuilt = reconstruct_surface_from_rp(prc, root, unv_pat, enc)

    if not (clitics_ok and rebuilt == word):
        return "group_iii", meta

    # Group (i): root & pattern in RP vocab, NOT proper noun (CAMeL pos != noun_prop)
    if root in rp_tok.roots and unv_pat in rp_tok.patterns and pos != "noun_prop":
        meta["group"] = "group_i"
        return "group_i", meta

    # Group (ii): pattern in vocabulary, root seen < 5 times in train
    if unv_pat in rp_tok.patterns and root_counts.get(root, 0) < 5:
        meta["group"] = "group_ii"
        return "group_ii", meta

    # Group (iii): fallback
    meta["group"] = "group_iii"
    return "group_iii", meta


def process_corpus_unseen(
    corpus_path: Path,
    out_json_path: Path,
    train_vocab: Set[str],
    rp_tok: RootPatternTokenizer,
    root_counts: Dict[str, int],
) -> Dict[str, Any]:
    """Process corpus into 128-word windows, identify and categorize unseen words."""
    logger.info("Processing corpus %s...", corpus_path.name)
    words = load_corpus_words(str(corpus_path))
    windows = create_128_word_windows(words, window_size=128)
    num_windows = len(windows)
    total_words_windowed = num_windows * 128

    logger.info(
        "Corpus %s: %d total words, %d windows of 128 words (%d words covered)",
        corpus_path.name,
        len(words),
        num_windows,
        total_words_windowed,
    )

    # 1. Collect all unseen candidate words across windows (at position >= 1)
    unseen_candidates: Set[str] = set()
    for wi, win in enumerate(windows):
        for i in range(1, len(win)):
            w = win[i]
            # Strip punctuation for cleaner check
            clean_w = PUNCT_STRIP_RE.sub("", w)
            if len(clean_w) >= 1 and ARABIC_LETTERS_ONLY_RE.match(clean_w):
                if clean_w not in train_vocab:
                    unseen_candidates.add(clean_w)

    logger.info("Found %d distinct unseen word forms in %s", len(unseen_candidates), corpus_path.name)

    # 2. Batch disambiguate unseen candidate words with CAMeL MLE
    mle = get_mle()
    word_list = sorted(unseen_candidates)
    batch_size = 500
    disambiguated: Dict[str, Optional[Dict[str, Any]]] = {}

    t0 = time.time()
    for b_start in range(0, len(word_list), batch_size):
        batch = word_list[b_start : b_start + batch_size]
        res = mle.disambiguate(batch)
        for w, r in zip(batch, res):
            best = r.analyses[0].analysis if (r and r.analyses) else None
            disambiguated[w] = best

    logger.info("Disambiguated %d unique unseen words in %.2fs", len(word_list), time.time() - t0)

    # 3. Classify unique unseen words
    classified_types: Dict[str, Dict[str, Any]] = {}
    type_counts = {"group_i": 0, "group_ii": 0, "group_iii": 0}

    for w in word_list:
        analysis = disambiguated.get(w)
        grp, meta = classify_unseen_word(w, analysis, rp_tok, root_counts)
        classified_types[w] = meta
        type_counts[grp] += 1

    logger.info("Unique unseen word types by group: %s", type_counts)

    # 4. Extract occurrences across windows
    occurrences: List[Dict[str, Any]] = []
    occurrence_to_group: Dict[str, str] = {}
    group_occ_counts = {"group_i": 0, "group_ii": 0, "group_iii": 0}

    for wi, win in enumerate(windows):
        for i in range(1, len(win)):
            w = win[i]
            clean_w = PUNCT_STRIP_RE.sub("", w)
            if clean_w in classified_types:
                meta = classified_types[clean_w]
                grp = meta["group"]
                occ_id = f"{wi}:{i}"
                occ_rec = {
                    "id": occ_id,
                    "window_idx": wi,
                    "word_idx": i,
                    "word": clean_w,
                    "group": grp,
                    "root": meta["root"],
                    "pattern": meta["pattern"],
                    "pos": meta["pos"],
                }
                occurrences.append(occ_rec)
                occurrence_to_group[occ_id] = grp
                group_occ_counts[grp] += 1

    logger.info("Total unseen word occurrences by group: %s", group_occ_counts)

    results = {
        "metadata": {
            "corpus": corpus_path.name,
            "total_corpus_words": len(words),
            "total_windowed_words": total_words_windowed,
            "num_windows": num_windows,
            "window_size": 128,
            "occurrence_counts": group_occ_counts,
            "unique_type_counts": type_counts,
            "total_unseen_occurrences": len(occurrences),
            "total_unseen_types": len(classified_types),
        },
        "unique_types_sample": {
            grp: [w for w, m in classified_types.items() if m["group"] == grp][:20]
            for grp in ("group_i", "group_ii", "group_iii")
        },
        "occurrence_to_group": occurrence_to_group,
        "occurrences": occurrences,
    }

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info("Saved %d occurrences to %s", len(occurrences), out_json_path)
    return results


def main():
    splits_dir = PROJECT_DIR / "data" / "splits"
    census_path = PROJECT_DIR / "data" / "census_full.json"
    rp_tok_dir = PROJECT_DIR / "data" / "tokenizers" / "rp_tokenizer"
    cache_path = PROJECT_DIR / "data" / "cache" / "train_vocab.pkl"

    dev_wiki = splits_dir / "dev_wiki.txt"
    test_wiki = splits_dir / "test_wiki.txt"

    out_dev_json = PROJECT_DIR / "results" / "unseen_morph_dev.json"
    out_test_json = PROJECT_DIR / "results" / "unseen_morph_test.json"

    # 1. Load census root counts
    logger.info("Loading census from %s...", census_path)
    with open(census_path, "r", encoding="utf-8") as f:
        census = json.load(f)
    root_counts = census.get("root_counts", {})

    # 2. Load RP Tokenizer
    logger.info("Loading RP Tokenizer from %s...", rp_tok_dir)
    rp_tok = RootPatternTokenizer.load(rp_tok_dir)
    logger.info("RP Tokenizer: %d roots, %d patterns", len(rp_tok.roots), len(rp_tok.patterns))

    # 3. Load or compute train vocabulary
    train_vocab = get_train_vocabulary(splits_dir, cache_path)

    # 4. Process dev_wiki
    dev_results = process_corpus_unseen(dev_wiki, out_dev_json, train_vocab, rp_tok, root_counts)

    # 5. Process test_wiki (unscored)
    test_results = process_corpus_unseen(test_wiki, out_test_json, train_vocab, rp_tok, root_counts)

    print("\n=================== S6 FINAL SUMMARY ===================")
    print("DEV WIKI:")
    print(f"  Total words: {dev_results['metadata']['total_corpus_words']}")
    print(f"  Windows: {dev_results['metadata']['num_windows']}")
    print(f"  Total unseen occurrences: {dev_results['metadata']['total_unseen_occurrences']}")
    print(f"  Group (i)   Root & Pattern known (non-prop): {dev_results['metadata']['occurrence_counts']['group_i']} occurrences ({dev_results['metadata']['unique_type_counts']['group_i']} types)")
    print(f"  Group (ii)  Pattern known, Root < 5:        {dev_results['metadata']['occurrence_counts']['group_ii']} occurrences ({dev_results['metadata']['unique_type_counts']['group_ii']} types)")
    print(f"  Group (iii) Fallback:                       {dev_results['metadata']['occurrence_counts']['group_iii']} occurrences ({dev_results['metadata']['unique_type_counts']['group_iii']} types)")

    print("\nTEST WIKI (UNSCORED):")
    print(f"  Total words: {test_results['metadata']['total_corpus_words']}")
    print(f"  Windows: {test_results['metadata']['num_windows']}")
    print(f"  Total unseen occurrences: {test_results['metadata']['total_unseen_occurrences']}")
    print(f"  Group (i)   Root & Pattern known (non-prop): {test_results['metadata']['occurrence_counts']['group_i']} occurrences ({test_results['metadata']['unique_type_counts']['group_i']} types)")
    print(f"  Group (ii)  Pattern known, Root < 5:        {test_results['metadata']['occurrence_counts']['group_ii']} occurrences ({test_results['metadata']['unique_type_counts']['group_ii']} types)")
    print(f"  Group (iii) Fallback:                       {test_results['metadata']['occurrence_counts']['group_iii']} occurrences ({test_results['metadata']['unique_type_counts']['group_iii']} types)")
    print("=========================================================")


if __name__ == "__main__":
    main()

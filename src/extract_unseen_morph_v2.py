"""Extract Morphology-Focused Unseen-Word Test Sets for Task 11 B0 (v2).

Uses:
- Sentence-aware windows from build_sentence_aware_windows(..., window_size=128)
- Rebuilt RootPatternTokenizer v2 (from data/tokenizers/rp_tokenizer_v2)
- v2 word tokens with punctuation isolated

Builds:
- projects/arabic-lm/results/unseen_morph_dev_v2.json
- projects/arabic-lm/results/unseen_morph_test_v2.json (unscored)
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

from lm.data import build_sentence_aware_windows
from tok_rp import (
    RootPatternTokenizer,
    derive_unvowelled_pattern,
    get_mle,
    peel_clitics_and_stem,
    reconstruct_surface_from_rp,
)
from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("unseen_morph_v2")

ARABIC_LETTERS_ONLY_RE = re.compile(r"^[\u0621-\u064A]+$")


def get_train_vocabulary_v2(splits_dir: Path, cache_path: Path) -> Set[str]:
    """Load or compute set of all unvowelled words seen in train splits."""
    if cache_path.exists():
        logger.info("Loading cached train vocabulary from %s...", cache_path)
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    logger.info("Building train vocabulary from train_*.txt splits...")
    t0 = time.time()
    train_vocab: Set[str] = set()

    for train_file in sorted(splits_dir.glob("train_*.txt")):
        if train_file.stat().st_size == 0 or "v2" in train_file.name:
            continue
        logger.info("Reading %s...", train_file.name)
        with open(train_file, "r", encoding="utf-8") as f:
            for line in f:
                clean_line = remove_marks(line).replace("ٱ", "ا")
                for w in clean_line.split():
                    w = w.strip(".,;:!?\"'()[]{}«»-_/\\،؛؟")
                    if w and ARABIC_LETTERS_ONLY_RE.match(w):
                        train_vocab.add(w)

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

    if word in rp_tok.whole_words:
        return "group_iii", meta

    if not analysis:
        return "group_iii", meta

    pos = analysis.get("pos", "unk")
    meta["pos"] = pos
    root = analysis.get("root")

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

    meta["group"] = "group_iii"
    return "group_iii", meta


def process_corpus_unseen_v2(
    corpus_path: Path,
    out_json_path: Path,
    train_vocab: Set[str],
    rp_tok: RootPatternTokenizer,
    root_counts: Dict[str, int],
) -> Dict[str, Any]:
    """Process corpus with sentence-aware windows and extract unseen word occurrences."""
    logger.info("Processing corpus %s with sentence-aware windows...", corpus_path.name)
    windows, total_words = build_sentence_aware_windows(str(corpus_path), window_size=128)
    num_windows = len(windows)

    logger.info("Corpus %s: %d total words, %d sentence-aware windows", corpus_path.name, total_words, num_windows)

    # Collect unseen candidate words (at word_idx >= 1 in each window)
    unseen_candidates: Set[str] = set()
    for wi, win in enumerate(windows):
        for i in range(1, len(win)):
            w = win[i]
            if len(w) >= 2 and ARABIC_LETTERS_ONLY_RE.match(w):
                if w not in train_vocab:
                    unseen_candidates.add(w)

    logger.info("Found %d distinct unseen candidate words in %s", len(unseen_candidates), corpus_path.name)

    # Disambiguate unique unseen words with CAMeL MLE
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
    logger.info("Disambiguated in %.2fs", time.time() - t0)

    # Classify unique words
    classified_types: Dict[str, Dict[str, Any]] = {}
    type_counts = {"group_i": 0, "group_ii": 0, "group_iii": 0}

    for w in word_list:
        analysis = disambiguated.get(w)
        grp, meta = classify_unseen_word(w, analysis, rp_tok, root_counts)
        classified_types[w] = meta
        type_counts[grp] += 1

    logger.info("Unique types by group: %s", type_counts)

    # Collect occurrences across sentence-aware windows
    occurrences: List[Dict[str, Any]] = []
    group_occ_counts = {"group_i": 0, "group_ii": 0, "group_iii": 0}

    for wi, win in enumerate(windows):
        for i in range(1, len(win)):
            w = win[i]
            if w in classified_types:
                meta = classified_types[w]
                grp = meta["group"]
                occ_id = f"{wi}:{i}"
                occ_rec = {
                    "id": occ_id,
                    "window_idx": wi,
                    "word_idx": i,
                    "word": w,
                    "group": grp,
                    "root": meta["root"],
                    "pattern": meta["pattern"],
                    "pos": meta["pos"],
                }
                occurrences.append(occ_rec)
                group_occ_counts[grp] += 1

    logger.info("Occurrences by group: %s", group_occ_counts)

    results = {
        "metadata": {
            "corpus": corpus_path.name,
            "total_corpus_words": total_words,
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
        "occurrences": occurrences,
    }

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info("Saved %s (%.2f MB)", out_json_path, out_json_path.stat().st_size / (1024 * 1024))
    return results

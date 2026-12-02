"""Rebuild RootPatternTokenizer on v2 text (Task 11 B0).

Builds:
- Census over train_wiki_5m_v2.txt (first 5M words under v2).
- Roots seen >= 5 times ([R:...]).
- Patterns seen >= 5 times ([P:...]).
- Proclitics ([PRO:...]) and enclitics ([ENC:...]).
- Top 500 whole-word tokens ([W:...]) from particles, pronouns, NTWS, and frequent non-root words.
- Fallback BPE of 2000 tokens on remaining words.
- Saves to projects/arabic-lm/data/tokenizers/rp_tokenizer_v2/
"""

import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from camel_tools.disambig.mle import MLEDisambiguator
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stem_pattern import extract_stem_pattern
from tok_rp import (
    RootPatternTokenizer,
    derive_unvowelled_pattern,
    get_mle,
    peel_clitics_and_stem,
    reconstruct_surface_from_rp,
)
from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("rebuild_rp_v2")


def run_census_and_build_rp(
    train_v2_path: Path,
    out_dir: Path,
    census_out_path: Optional[Path] = None,
    fallback_vocab_size: int = 2000,
) -> RootPatternTokenizer:
    t0 = time.time()
    logger.info("Reading words from %s...", train_v2_path)
    word_counter: Counter = Counter()
    total_tokens = 0

    with open(train_v2_path, "r", encoding="utf-8") as f:
        for line in f:
            tokens = line.strip().split()
            word_counter.update(tokens)
            total_tokens += len(tokens)

    logger.info("Total tokens: %d, Unique word types: %d", total_tokens, len(word_counter))

    # Disambiguate unique words with CAMeL MLE in batches
    mle = get_mle()
    unique_words = sorted(list(word_counter.keys()))
    batch_size = 1000
    analyses_map: Dict[str, Optional[Dict[str, Any]]] = {}

    logger.info("Disambiguating %d unique words...", len(unique_words))
    t_mle = time.time()
    for i in range(0, len(unique_words), batch_size):
        batch = unique_words[i : i + batch_size]
        res = mle.disambiguate(batch)
        for w, d in zip(batch, res):
            best = d.analyses[0].analysis if (d and d.analyses) else None
            analyses_map[w] = best
        if (i // batch_size) % 50 == 0:
            logger.info("Disambiguated %d / %d words (%.1f%%)", i, len(unique_words), i / len(unique_words) * 100)
    logger.info("Disambiguation complete in %.2fs", time.time() - t_mle)

    # Accumulate census counts weighted by token frequency
    root_counts: Counter = Counter()
    pattern_counts: Counter = Counter()
    proclitic_counts: Counter = Counter()
    enclitic_counts: Counter = Counter()
    whole_word_cands: Counter = Counter()

    # Pre-defined whole word categories
    whole_word_pos = {
        "prep", "conj", "conj_sub", "pron", "pron_dem", "pron_rel", "part",
        "part_verb", "part_focus", "part_neg", "part_interrog", "adv", "adv_rel"
    }

    decomp_cache: Dict[str, Tuple[bool, List[str], Optional[str], Optional[str], List[str]]] = {}

    for w, count in word_counter.items():
        analysis = analyses_map.get(w)
        if not analysis:
            whole_word_cands[w] += count
            continue

        pos = analysis.get("pos", "")
        root = analysis.get("root")

        # Whole-word candidates
        if pos in whole_word_pos or not root or root in ("NTWS", "DIGIT", "FOREIGN", "O"):
            whole_word_cands[w] += count
            continue

        prc, stem, enc = peel_clitics_and_stem(w, analysis)
        unv_pat = derive_unvowelled_pattern(stem, root)

        if not unv_pat or reconstruct_surface_from_rp(prc, root, unv_pat, enc) != w:
            whole_word_cands[w] += count
            continue

        # Valid decomposition
        decomp_cache[w] = (True, prc, root, unv_pat, enc)
        root_counts[root] += count
        pattern_counts[unv_pat] += count
        for p in prc:
            proclitic_counts[p] += count
        for e in enc:
            enclitic_counts[e] += count

    # Filter components
    roots_gte_5 = {r for r, cnt in root_counts.items() if cnt >= 5}
    patterns_gte_5 = {p for p, cnt in pattern_counts.items() if cnt >= 5}

    proclitics_set = set(proclitic_counts.keys())
    enclitics_set = set(enclitic_counts.keys())
    proclitics_set.update(["و", "ف", "ب", "ل", "ك", "ال", "س", "أ", "ي", "ت", "ن"])
    enclitics_set.update(["ه", "ها", "هم", "هن", "هما", "ك", "كم", "كن", "كما", "ي", "نا", "ة", "ون", "ين", "ان", "ات"])
    proclitics_set.discard("")
    enclitics_set.discard("")

    # Top 500 whole-word tokens
    top_500_whole_words = [w for w, _ in whole_word_cands.most_common(500)]
    whole_words_set = set(top_500_whole_words)

    # Collect fallback words
    fallback_words: Set[str] = set()
    for w in unique_words:
        if w in whole_words_set:
            continue
        cached = decomp_cache.get(w)
        if not cached:
            fallback_words.add(w)
            continue
        _, prc, root, unv_pat, enc = cached
        if not (
            root in roots_gte_5
            and unv_pat in patterns_gte_5
            and all(p in proclitics_set for p in prc)
            and all(e in enclitics_set for e in enc)
        ):
            fallback_words.add(w)

    logger.info("RP Components:")
    logger.info("  Roots seen >= 5: %d", len(roots_gte_5))
    logger.info("  Patterns seen >= 5: %d", len(patterns_gte_5))
    logger.info("  Proclitics: %d", len(proclitics_set))
    logger.info("  Enclitics: %d", len(enclitics_set))
    logger.info("  Whole words: %d", len(whole_words_set))
    logger.info("  Fallback unique words: %d", len(fallback_words))

    # Train Fallback BPE
    logger.info("Training Fallback BPE (vocab_size=%d)...", fallback_vocab_size)
    fb_tok = Tokenizer(models.BPE(unk_token="<unk>"))
    fb_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    fb_tok.decoder = decoders.ByteLevel()
    fb_trainer = trainers.BpeTrainer(
        vocab_size=fallback_vocab_size,
        special_tokens=["<pad>", "<s>", "</s>", "<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    fb_tok.train_from_iterator([" ".join(fallback_words)], trainer=fb_trainer)

    # Build token_to_id
    special_tokens = ["[PAD]", "[UNK]", "[WORD_SEP]"]
    token_to_id: Dict[str, int] = {}
    current_id = 0

    for st in special_tokens:
        token_to_id[st] = current_id
        current_id += 1

    for p in sorted(proclitics_set):
        token_to_id[f"[PRO:{p}]"] = current_id
        current_id += 1

    for r in sorted(roots_gte_5):
        token_to_id[f"[R:{r}]"] = current_id
        current_id += 1

    for pat in sorted(patterns_gte_5):
        token_to_id[f"[P:{pat}]"] = current_id
        current_id += 1

    for enc in sorted(enclitics_set):
        token_to_id[f"[ENC:{enc}]"] = current_id
        current_id += 1

    for w in sorted(whole_words_set):
        token_to_id[f"[W:{w}]"] = current_id
        current_id += 1

    fb_size = fb_tok.get_vocab_size()
    for fid in range(fb_size):
        token_to_id[f"[FB:{fid}]"] = current_id
        current_id += 1

    counts_dict = {
        "special_tokens": len(special_tokens),
        "proclitics": len(proclitics_set),
        "roots_seen_gte_5": len(roots_gte_5),
        "patterns_seen_gte_5": len(patterns_gte_5),
        "enclitics": len(enclitics_set),
        "whole_word_tokens": len(whole_words_set),
        "fallback_bpe_tokens": fb_size,
        "total_vocab_size": len(token_to_id),
    }

    logger.info("RP Final Vocabulary: %s", counts_dict)

    out_dir.mkdir(parents=True, exist_ok=True)
    rp_tok = RootPatternTokenizer(token_to_id, fb_tok)
    rp_tok.save(out_dir)

    with open(out_dir / "vocab_counts.json", "w", encoding="utf-8") as f:
        json.dump(counts_dict, f, ensure_ascii=False, indent=2)

    if census_out_path:
        census_data = {
            "root_counts": dict(root_counts),
            "unvowelled_pattern_counts": dict(pattern_counts),
            "proclitic_counts": dict(proclitic_counts),
            "enclitic_counts": dict(enclitic_counts),
            "top_500_whole_words": top_500_whole_words,
            "counts": counts_dict,
        }
        with open(census_out_path, "w", encoding="utf-8") as f:
            json.dump(census_data, f, ensure_ascii=False)

    logger.info("Saved RP v2 tokenizer to %s in %.2fs", out_dir, time.time() - t0)
    return rp_tok

"""
Rebuild RootPatternTokenizer v3 on full unified v2 train split (Task 11 R2).

Builds:
- Morphological census over the full train split (train_wiki + equal words from train_tashkeela under v2 tokenization).
- Roots seen >= 5 times ([R:...]).
- Patterns seen >= 5 times ([P:...]).
- Proclitics ([PRO:...]) and enclitics ([ENC:...]).
- Top 500 whole-word tokens ([W:...]) including high-frequency particles, pronouns, NTWS, and punctuation marks.
- Fallback BPE of 2,000 tokens on remaining words.
- Saves to projects/arabic-lm/data/tokenizers/rp_tokenizer_v3/
"""

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camel_tools.utils.dediac import dediac_ar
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
logger = logging.getLogger("rebuild_rp_v3")

PUNCT_MARKS = [".", "،", ":", "(", ")", "-", "؟", "!", "؛", "«", "»", "[", "]", "/", "\\", "—", "–", "…", '"', "'"]


def run_census_and_build_rp(
    train_v2_path: Path,
    out_dir: Path,
    census_out_path: Optional[Path] = None,
    summary_out_path: Optional[Path] = None,
    threshold: int = 5,
    fallback_vocab_size: int = 2000,
    max_words: Optional[int] = None,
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
            if max_words and total_tokens >= max_words:
                break

    logger.info("Total tokens: %d, Unique word types: %d (in %.2fs)", total_tokens, len(word_counter), time.time() - t0)

    # Disambiguate unique words with CAMeL MLE in batches (with caching)
    unique_words = sorted(list(word_counter.keys()))
    cache_path = out_dir / "camel_mle_cache.pkl"
    analyses_map: Dict[str, Optional[Dict[str, Any]]] = {}

    if cache_path.exists():
        logger.info("Loading CAMeL disambiguation cache from %s...", cache_path)
        import pickle
        with open(cache_path, "rb") as f:
            analyses_map = pickle.load(f)
        logger.info("Loaded %d cached analyses.", len(analyses_map))
    else:
        mle = get_mle()
        batch_size = 2000
        logger.info("Disambiguating %d unique words...", len(unique_words))
        t_mle = time.time()
        for i in range(0, len(unique_words), batch_size):
            batch = unique_words[i : i + batch_size]
            res = mle.disambiguate(batch)
            for w, d in zip(batch, res):
                best = d.analyses[0].analysis if (d and d.analyses) else None
                analyses_map[w] = best
            if (i // batch_size) % 25 == 0 or (i + batch_size >= len(unique_words)):
                logger.info("Disambiguated %d / %d words (%.1f%%)", min(i + batch_size, len(unique_words)), len(unique_words), min(100.0, (i + batch_size) / len(unique_words) * 100.0))
        logger.info("Disambiguation complete in %.2fs", time.time() - t_mle)
        out_dir.mkdir(parents=True, exist_ok=True)
        import pickle
        with open(cache_path, "wb") as f:
            pickle.dump(analyses_map, f)
        logger.info("Saved disambiguation cache to %s", cache_path)

    # Accumulate census counts weighted by token frequency
    root_counts: Counter = Counter()
    pattern_counts: Counter = Counter()
    proclitic_counts: Counter = Counter()
    enclitic_counts: Counter = Counter()
    whole_word_cands: Counter = Counter()

    whole_word_pos = {
        "prep", "conj", "conj_sub", "pron", "pron_dem", "pron_rel", "part",
        "part_verb", "part_focus", "part_neg", "part_interrog", "adv", "adv_rel",
        "punc", "digit"
    }

    decomp_cache: Dict[str, Tuple[bool, List[str], Optional[str], Optional[str], List[str]]] = {}

    for w, count in word_counter.items():
        if w in PUNCT_MARKS:
            whole_word_cands[w] += count
            continue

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
        if not unv_pat:
            _, vow_pat, _, _ = extract_stem_pattern(analysis)
            if vow_pat:
                cand_unv = dediac_ar(vow_pat)
                cand_stem = cand_unv
                radicals = root.split(".")
                for i, rad in enumerate(radicals, 1):
                    cand_stem = cand_stem.replace(str(i), rad)
                if cand_stem == stem:
                    unv_pat = cand_unv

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

    # Filter components using the standard threshold >= 5
    roots_gte_thresh = {r for r, cnt in root_counts.items() if cnt >= threshold}
    patterns_gte_thresh = {p for p, cnt in pattern_counts.items() if cnt >= threshold}

    proclitics_set = set(proclitic_counts.keys())
    enclitics_set = set(enclitic_counts.keys())
    proclitics_set.update(["و", "ف", "ب", "ل", "ك", "ال", "س", "أ", "ي", "ت", "ن"])
    enclitics_set.update(["ه", "ها", "هم", "هن", "هما", "ك", "كم", "كن", "كما", "ي", "نا", "ة", "ون", "ين", "ان", "ات"])
    proclitics_set.discard("")
    enclitics_set.discard("")

    # Top 500 whole-word tokens (always include punctuation marks)
    top_500_whole_words = [w for w, _ in whole_word_cands.most_common(500)]
    for p in PUNCT_MARKS:
        if p in word_counter and p not in top_500_whole_words:
            top_500_whole_words.append(p)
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
            root in roots_gte_thresh
            and unv_pat in patterns_gte_thresh
            and all(p in proclitics_set for p in prc)
            and all(e in enclitics_set for e in enc)
        ):
            fallback_words.add(w)

    logger.info("RP Components:")
    logger.info("  Roots seen >= %d: %d", threshold, len(roots_gte_thresh))
    logger.info("  Patterns seen >= %d: %d", threshold, len(patterns_gte_thresh))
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

    for tok in special_tokens:
        token_to_id[tok] = current_id
        current_id += 1

    for r in sorted(roots_gte_thresh):
        token_to_id[f"[R:{r}]"] = current_id
        current_id += 1

    for p in sorted(patterns_gte_thresh):
        token_to_id[f"[P:{p}]"] = current_id
        current_id += 1

    for prc in sorted(proclitics_set):
        token_to_id[f"[PRO:{prc}]"] = current_id
        current_id += 1

    for enc in sorted(enclitics_set):
        token_to_id[f"[ENC:{enc}]"] = current_id
        current_id += 1

    for w in sorted(whole_words_set):
        token_to_id[f"[W:{w}]"] = current_id
        current_id += 1

    # Add fallback BPE tokens as [FB:fid]
    fb_size = fb_tok.get_vocab_size()
    for fid in range(fb_size):
        token_to_id[f"[FB:{fid}]"] = current_id
        current_id += 1

    id_to_token = {i: t for t, i in token_to_id.items()}
    total_vocab = len(token_to_id)
    logger.info("Assembled RootPatternTokenizer v3: total vocab size = %d", total_vocab)

    out_dir.mkdir(parents=True, exist_ok=True)
    rp_tokenizer = RootPatternTokenizer(token_to_id, fb_tok)
    rp_tokenizer.save(out_dir)
    logger.info("Saved RP v3 tokenizer to %s", out_dir)

    # Save census full data and summary
    if census_out_path:
        census_data = {
            "metadata": {
                "version": "v3",
                "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                "total_tokens": total_tokens,
                "unique_words": len(word_counter),
                "threshold": threshold,
            },
            "root_counts": dict(root_counts.most_common()),
            "pattern_counts": dict(pattern_counts.most_common()),
            "proclitic_counts": dict(proclitic_counts.most_common()),
            "enclitic_counts": dict(enclitic_counts.most_common()),
            "top_500_whole_words": top_500_whole_words,
        }
        census_out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(census_out_path, "w", encoding="utf-8") as f:
            json.dump(census_data, f, ensure_ascii=False)
        logger.info("Saved census data to %s (size: %.2f MB)", census_out_path, census_out_path.stat().st_size / (1024 * 1024))

    if summary_out_path:
        summary_data = {
            "metadata": {
                "version": "v3",
                "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                "total_tokens": total_tokens,
                "unique_words": len(word_counter),
                "threshold": threshold,
            },
            "vocab_components": {
                "roots_gte_thresh": len(roots_gte_thresh),
                "patterns_gte_thresh": len(patterns_gte_thresh),
                "proclitics": len(proclitics_set),
                "enclitics": len(enclitics_set),
                "whole_words": len(whole_words_set),
                "fallback_bpe": fb_tok.get_vocab_size(),
                "special_tokens": len(special_tokens),
                "total_vocab": total_vocab,
            },
            "elapsed_sec": round(time.time() - t0, 2),
        }
        summary_out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_out_path, "w", encoding="utf-8") as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)
        logger.info("Saved census summary to %s", summary_out_path)

    return rp_tokenizer


def main():
    parser = argparse.ArgumentParser(description="Rebuild RootPatternTokenizer v3 on full v2 text.")
    parser.add_argument("--train-text", type=Path, default=Path("projects/arabic-lm/data/splits/train_v2_full.txt"))
    parser.add_argument("--out-dir", type=Path, default=Path("projects/arabic-lm/data/tokenizers/rp_tokenizer_v3"))
    parser.add_argument("--census-out", type=Path, default=Path("projects/arabic-lm/data/census_train_v3.json"))
    parser.add_argument("--summary-out", type=Path, default=Path("projects/arabic-lm/results/census_v3_summary.json"))
    parser.add_argument("--threshold", type=int, default=5)
    parser.add_argument("--fallback-vocab-size", type=int, default=2000)
    parser.add_argument("--max-words", type=int, default=None)
    args = parser.parse_args()

    run_census_and_build_rp(
        train_v2_path=args.train_text,
        out_dir=args.out_dir,
        census_out_path=args.census_out,
        summary_out_path=args.summary_out,
        threshold=args.threshold,
        fallback_vocab_size=args.fallback_vocab_size,
        max_words=args.max_words,
    )


if __name__ == "__main__":
    main()

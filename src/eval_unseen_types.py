"""Split Unseen Dev Words by Type and Evaluate In-Context LM Bits/Word (Task 03 - T9).

Groups:
  (i) root and pattern both seen in train (as RP v2 tokens)
  (ii) root unseen in train
  (iii) fallback words (no root)
"""

import argparse
import json
import logging
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.data import create_128_word_windows, load_corpus_words
from lm.model import GPTDecoder, LMConfig
from lm.pooled import PooledLMConfig, WordPooledLM
from lm.train import load_tokenizer_and_encode_fn
from lm.unseen_scoring import compare_arms, score_unseen_in_context
from tok_rp import (
    RootPatternTokenizer,
    derive_unvowelled_pattern,
    peel_clitics_and_stem,
    reconstruct_surface_from_rp,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def split_unseen_words_by_type(
    unseen_words_path: Path,
    rp_tok_dir: Path,
    out_types_path: Path,
) -> Dict[str, List[str]]:
    """Split unseen words into groups (i), (ii), (iii)."""
    with open(unseen_words_path, "r", encoding="utf-8") as f:
        unseen_dict = json.load(f)

    rp_tok = RootPatternTokenizer.load(rp_tok_dir)
    logging.info("RP Tokenizer loaded. Roots: %d, Patterns: %d", len(rp_tok.roots), len(rp_tok.patterns))

    groups: Dict[str, List[str]] = {
        "group_i_root_and_pattern_seen": [],
        "group_ii_root_unseen": [],
        "group_iii_fallback": [],
    }

    for word in sorted(unseen_dict.keys()):
        if word in rp_tok.whole_words:
            groups["group_iii_fallback"].append(word)
            continue

        res = rp_tok.mle.disambiguate([word])
        best = res[0].analyses[0].analysis if (res and res[0].analyses) else None

        if best and best.get("root") not in ("NTWS", "DIGIT", "FOREIGN", "O", None):
            root = best.get("root")
            prc, stem, enc = peel_clitics_and_stem(word, best)
            unv_pat = derive_unvowelled_pattern(stem, root)
            if root and unv_pat:
                clitics_ok = all(p in rp_tok.proclitics for p in prc) and all(e in rp_tok.enclitics for e in enc)
                rebuilt = reconstruct_surface_from_rp(prc, root, unv_pat, enc)
                if clitics_ok and rebuilt == word:
                    if root in rp_tok.roots and unv_pat in rp_tok.patterns:
                        groups["group_i_root_and_pattern_seen"].append(word)
                        continue
                    elif root not in rp_tok.roots and unv_pat in rp_tok.patterns:
                        groups["group_ii_root_unseen"].append(word)
                        continue

        groups["group_iii_fallback"].append(word)

    counts = {k: len(v) for k, v in groups.items()}
    logging.info("Unseen words by type counts: %s", counts)

    with open(out_types_path, "w", encoding="utf-8") as f:
        json.dump(groups, f, ensure_ascii=False, indent=2)

    return groups


# Audit fix (Nov 2026): the old score_window_unseen_words_flat() concatenated
# per-word encodings (deleting every space, so flat models were scored on text
# they never saw), and score_window_unseen_words_pooled() scored words longer than
# 8 tokens on their first 8 only. Both are replaced by
# lm.unseen_scoring.score_unseen_in_context(), shared with train.py.


def evaluate_checkpoint_unseen_types(
    ckpt_path: Path,
    config_path: Path,
    dev_windows: List[List[str]],
    word_to_group: Dict[str, str],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate a single checkpoint on unseen word groups in context."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    arm_name = cfg.get("arm", config_path.stem)
    model_type = cfg.get("model_type", "flat")
    tokenizer_type = cfg.get("tokenizer_type", "bpe")
    tokenizer_path = Path(cfg.get("tokenizer_path"))

    _, encode_fn, vocab_size = load_tokenizer_and_encode_fn(tokenizer_type, tokenizer_path)

    if model_type == "flat":
        lm_cfg = LMConfig(
            d_model=cfg.get("d_model", 128),
            n_layers=cfg.get("n_layers", 4),
            n_heads=cfg.get("n_heads", 4),
            vocab_size=vocab_size,
            max_seq_len=cfg.get("max_seq_len", 512),
        )
        model = GPTDecoder(lm_cfg).to(device)
    else:
        p_cfg = PooledLMConfig(
            d_model=cfg.get("d_model", 128),
            n_layers=cfg.get("n_layers", 4),
            n_heads=cfg.get("n_heads", 4),
            vocab_size=vocab_size,
            max_tokens_per_word=cfg.get("max_tokens_per_word", 8),
            n_local_layers=cfg.get("n_local_layers", 1),
            pattern_mode=cfg.get("pattern_mode", "free"),
            pattern_features_path=cfg.get("pattern_features_path", "projects/arabic-lm/data/pattern_features.json"),
            operator_rank=cfg.get("operator_rank", 8),
            residual_scale=cfg.get("residual_scale", 0.1),
            root_mode=cfg.get("root_mode", "free"),
            root_features_path=cfg.get("root_features_path", "projects/arabic-lm/data/meaning/root_char_features.json"),
            root_residual_scale=cfg.get("root_residual_scale", 0.1),
        )
        model = WordPooledLM(p_cfg).to(device)

    logging.info("Loading checkpoint from %s...", ckpt_path)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    occ = score_unseen_in_context(
        model=model,
        model_type=model_type,
        encode_fn=encode_fn,
        windows=dev_windows,
        unseen_set=set(word_to_group.keys()),
        device=device,
        eow_token_id=vocab_size if model_type == "pooled" else None,
        max_seq_len=cfg.get("max_seq_len", 512),
        max_tokens_per_word=cfg.get("max_tokens_per_word", 8),
    )
    total_bits = defaultdict(float)
    total_counts = defaultdict(int)
    for oid, b in occ["bits"].items():
        grp = word_to_group[occ["words"][oid]]
        total_bits[grp] += b
        total_counts[grp] += 1

    results = {}
    for grp in ["group_i_root_and_pattern_seen", "group_ii_root_unseen", "group_iii_fallback"]:
        cnt = total_counts[grp]
        bpw = total_bits[grp] / cnt if cnt > 0 else 0.0
        results[grp] = {"bpw": round(bpw, 4), "count": cnt}

    logging.info("Evaluated %s: %s", arm_name, results)
    return {
        "arm": arm_name,
        "checkpoint": str(ckpt_path),
        "method": occ["method"],
        "skipped": occ["skipped"],
        "results": results,
        # Per-occurrence bits so arms can be compared on the same occurrences
        # (lm.unseen_scoring.compare_arms takes the intersection).
        "occurrence_bits": occ["bits"],
        "occurrence_words": occ["words"],
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate unseen words by type in context.")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--unseen-words", type=Path, default=Path("projects/arabic-lm/results/unseen_words_dev.json"))
    parser.add_argument("--rp-tok-dir", type=Path, default=Path("projects/arabic-lm/data/tokenizers/rp_tokenizer"))
    parser.add_argument("--dev-corpus", type=Path, default=Path("projects/arabic-lm/data/splits/dev_wiki.txt"))
    parser.add_argument("--max-dev-words", type=int, default=300000)
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("projects/arabic-lm/results/checkpoints"))
    parser.add_argument("--arms", nargs="+", default=None, help="Specific arms to evaluate under checkpoints-dir")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Direct path to single checkpoint")
    parser.add_argument("--config", type=Path, default=None, help="Direct path to config for single checkpoint")
    parser.add_argument("--out-summary", type=Path, default=Path("projects/arabic-lm/results/unseen_types_summary.json"))
    args = parser.parse_args()

    device = torch.device(args.device)

    # 1. Split unseen words into groups
    out_types = Path("projects/arabic-lm/results/unseen_words_by_type.json")
    groups = split_unseen_words_by_type(args.unseen_words, args.rp_tok_dir, out_types)

    word_to_group = {}
    for grp, words in groups.items():
        for w in words:
            word_to_group[w] = grp

    # 2. Load dev windows
    dev_words = load_corpus_words(str(args.dev_corpus), max_words=args.max_dev_words)
    dev_windows = create_128_word_windows(dev_words, window_size=128)
    logging.info("Loaded %d dev words -> %d windows for in-context eval", len(dev_words), len(dev_windows))

    # 3. Find checkpoints to evaluate
    all_summaries = []
    configs_dir = Path("projects/arabic-lm/src/lm/configs")

    if args.checkpoint and args.config:
        summary = evaluate_checkpoint_unseen_types(
            ckpt_path=args.checkpoint,
            config_path=args.config,
            dev_windows=dev_windows,
            word_to_group=word_to_group,
            device=device,
        )
        all_summaries.append(summary)
    else:
        arms = args.arms if args.arms is not None else ["bpe8k_flat", "morphbpe8k_flat", "rp_flat", "rp_pooled", "bpe8k_pooled"]
        for arm in arms:
            ckpt_path = args.checkpoints_dir / arm / "checkpoint_latest.pt"
            cfg_path = configs_dir / f"{arm}.json"
            if ckpt_path.exists() and cfg_path.exists():
                summary = evaluate_checkpoint_unseen_types(
                    ckpt_path=ckpt_path,
                    config_path=cfg_path,
                    dev_windows=dev_windows,
                    word_to_group=word_to_group,
                    device=device,
                )
                all_summaries.append(summary)

    # Fair comparison: every arm averaged over the occurrences all arms scored.
    if len(all_summaries) > 1:
        for grp in ["group_i_root_and_pattern_seen", "group_ii_root_unseen", "group_iii_fallback"]:
            per_arm = {
                sm["arm"]: {
                    o: b for o, b in sm["occurrence_bits"].items()
                    if word_to_group.get(sm["occurrence_words"][o]) == grp
                }
                for sm in all_summaries
            }
            cmp = compare_arms(per_arm)
            for sm in all_summaries:
                sm["results"][grp]["bpw_common"] = cmp["arms"][sm["arm"]]["bpw_common"]
                sm["results"][grp]["n_common"] = cmp["n_common"]

    with open(args.out_summary, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, ensure_ascii=False, indent=2)

    print("\n=== UNSEEN WORDS BY TYPE SUMMARY ===")
    print(f"Group (i) Root & Pattern Seen: {len(groups['group_i_root_and_pattern_seen'])}")
    print(f"Group (ii) Root Unseen:        {len(groups['group_ii_root_unseen'])}")
    print(f"Group (iii) Fallback Words:    {len(groups['group_iii_fallback'])}")
    print("\nIn-Context Bits Per Word (BPW):")
    print(f"{'Arm':<18} | {'Group (i) BPW':<14} | {'Group (ii) BPW':<14} | {'Group (iii) BPW':<14}")
    print("-" * 68)
    for s in all_summaries:
        r = s["results"]
        g1 = r.get("group_i_root_and_pattern_seen", {}).get("bpw", 0.0)
        g2 = r.get("group_ii_root_unseen", {}).get("bpw", 0.0)
        g3 = r.get("group_iii_fallback", {}).get("bpw", 0.0)
        print(f"{s['arm']:<18} | {g1:<14.4f} | {g2:<14.4f} | {g3:<14.4f}")


if __name__ == "__main__":
    main()

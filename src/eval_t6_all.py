"""Comprehensive Evaluation Pipeline for Task 04 - T6 Structured Pattern Arms.

Evaluates each arm checkpoint on:
1. Dev BPC on dev_wiki.txt
2. Unseen Words BPW on Group (i) novel root+pattern combinations (from unseen_words_by_type.json)
3. Minimal Pair Accuracy on rp_pairs_dev.jsonl (overall and by distractor type)
4. Morphological Analogy Accuracy on analogies_test.json (Top-1, Top-5, MRR, Cosine Sim)

Outputs structured comparison table and JSON summary.
"""

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eval_analogies import evaluate_analogies
from eval_rp_pairs import evaluate_rp_pairs
from lm.data import PooledLMDataset, load_corpus_words, pooled_collate_fn
from lm.eval_lm import evaluate_bpc_pooled
from lm.pooled import PooledLMConfig, WordPooledLM
from tok_rp import RootPatternTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def evaluate_unseen_group_i(
    model: WordPooledLM,
    tok: RootPatternTokenizer,
    unseen_types_path: Path,
    device: torch.device,
) -> Dict[str, float]:
    """Score isolated words in Group (i) novel root+pattern combinations."""
    with open(unseen_types_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    words = data.get("group_i_root_and_pattern_seen", [])
    if not words:
        return {"group_i_bpw": 0.0, "count": 0}

    model.eval()
    total_bits = 0.0
    total_words = 0
    max_toks = 8
    eow_token_id = len(tok.token_to_id)

    with torch.no_grad():
        for w in words:
            ids = tok.encode(w)
            if not ids:
                continue

            k = min(len(ids), max_toks)
            w_ids = torch.zeros((1, 1, max_toks), dtype=torch.long, device=device)
            w_ids[0, 0, :k] = torch.tensor(ids[:k], dtype=torch.long, device=device)
            w_mask = torch.zeros((1, 1, max_toks), dtype=torch.float32, device=device)
            w_mask[0, 0, :k] = 1.0

            targets = torch.full((1, 1, 1 + max_toks), -100, dtype=torch.long, device=device)
            t_mask = torch.zeros((1, 1, 1 + max_toks), dtype=torch.float32, device=device)
            for j in range(k):
                targets[0, 0, j] = ids[j]
                t_mask[0, 0, j] = 1.0
            targets[0, 0, k] = eow_token_id
            t_mask[0, 0, k] = 1.0

            logits, _ = model(w_ids, w_mask)
            flat_log = logits.view(-1, logits.size(-1))
            flat_tar = targets.view(-1)
            v_mask = t_mask.view(-1).bool()
            loss = F.cross_entropy(flat_log[v_mask], flat_tar[v_mask], reduction="sum")
            total_bits += loss.item() / math.log(2.0)
            total_words += 1

    bpw = total_bits / total_words if total_words > 0 else 0.0
    return {"group_i_bpw": round(bpw, 4), "count": total_words}


def evaluate_single_arm(
    arm_name: str,
    cfg_path: Path,
    ckpt_path: Path,
    device: torch.device,
    dev_words_limit: int = 200000,
) -> Dict[str, Any]:
    """Run full evaluation suite on a single arm checkpoint."""
    logging.info("========================================")
    logging.info("Evaluating arm %s (%s)...", arm_name, ckpt_path)
    logging.info("========================================")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    tok_path = Path(cfg.get("tokenizer_path", "projects/arabic-lm/data/tokenizers/rp_tokenizer"))
    tok = RootPatternTokenizer.load(tok_path)
    vocab_size = len(tok.token_to_id)

    p_cfg = PooledLMConfig(
        d_model=cfg.get("d_model", 128),
        n_layers=cfg.get("n_layers", 4),
        n_heads=cfg.get("n_heads", 4),
        vocab_size=vocab_size,
        max_tokens_per_word=cfg.get("max_tokens_per_word", 8),
        n_local_layers=cfg.get("n_local_layers", 1),
        dropout=cfg.get("dropout", 0.0),
        pattern_mode=cfg.get("pattern_mode", "free"),
        pattern_features_path=cfg.get("pattern_features_path", "projects/arabic-lm/data/pattern_features.json"),
        operator_rank=cfg.get("operator_rank", 8),
        residual_scale=cfg.get("residual_scale", 0.1),
        root_mode=cfg.get("root_mode", "free"),
        root_features_path=cfg.get("root_features_path", "projects/arabic-lm/data/meaning/root_char_features.json"),
        root_residual_scale=cfg.get("root_residual_scale", 0.1),
    )

    model = WordPooledLM(p_cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    total_params, non_emb_params = model.count_params()

    # 1. Dev BPC
    dev_path = Path("projects/arabic-lm/data/splits/dev_wiki.txt")
    dev_words = load_corpus_words(dev_path, max_words=dev_words_limit)
    from lm.data import create_128_word_windows
    dev_windows = create_128_word_windows(dev_words)
    dev_ds = PooledLMDataset(
        dev_windows,
        encode_word_fn=lambda t: tok.encode(t),
        eow_token_id=vocab_size,
        max_tokens_per_word=8,
        num_words=128,
    )
    from torch.utils.data import DataLoader
    dev_loader = DataLoader(dev_ds, batch_size=16, shuffle=False, collate_fn=pooled_collate_fn)
    bpc_res = evaluate_bpc_pooled(model, dev_loader, device)

    # 2. Unseen Group (i) novel root+pattern combinations
    unseen_types_path = Path("projects/arabic-lm/results/unseen_words_by_type.json")
    group_i_res = evaluate_unseen_group_i(model, tok, unseen_types_path, device)

    # 3. Minimal pair accuracy
    pairs_path = Path("projects/arabic-lm/data/gold/rp_pairs_dev.jsonl")
    pairs_res = evaluate_rp_pairs(ckpt_path, cfg_path, pairs_path, str(device))

    # 4. Analogies
    analogies_path = Path("projects/arabic-lm/data/gold/analogies_test.json")
    analogies_res = evaluate_analogies(model, tok, analogies_path, device)

    summary = {
        "arm": arm_name,
        "pattern_mode": cfg.get("pattern_mode", "free"),
        "total_params": total_params,
        "non_embedding_params": non_emb_params,
        "dev_bpc": bpc_res["bpc"],
        "unseen_group_i_bpw": group_i_res["group_i_bpw"],
        "minimal_pairs_overall_acc": pairs_res.get("acc_overall", 0.0),
        "minimal_pairs_by_type": {
            "same_root": pairs_res.get("acc_a_same_root", 0.0),
            "same_pattern": pairs_res.get("acc_b_same_pattern", 0.0),
            "fake_root": pairs_res.get("acc_c_fake_root", 0.0),
        },
        "analogy_top1_acc": analogies_res["top1_acc"],
        "analogy_top5_acc": analogies_res["top5_acc"],
        "analogy_mrr": analogies_res["mrr"],
        "analogy_mean_cos": analogies_res["mean_cos"],
        "analogy_by_relation": analogies_res.get("by_relation", {}),
    }

    logging.info("Arm %s Full Eval Results: %s", arm_name, json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate All T6 Arms.")
    parser.add_argument("--arms", nargs="+", required=True, help="arm_name:config:ckpt")
    parser.add_argument("--out-json", type=Path, default=Path("projects/arabic-lm/results/t6/eval_summary.json"))
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    all_results = {}

    for item in args.arms:
        arm_name, cfg_p, ckpt_p = item.split(":")
        res = evaluate_single_arm(arm_name, Path(cfg_p), Path(ckpt_p), device)
        all_results[arm_name] = res

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    logging.info("Saved consolidated evaluation summary to %s", args.out_json)


if __name__ == "__main__":
    main()

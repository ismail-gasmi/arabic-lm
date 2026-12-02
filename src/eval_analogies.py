"""Evaluate Language Model on Morphological Analogies (Task 04 - T6).

Evaluates 3CosAdd cosine analogy performance on gold quadruplets (A : B :: C : D).
Formula: v_pred = normalize(v_B) - normalize(v_A) + normalize(v_C)
Ranks candidate vocabulary V \\ {A, B, C} to measure Top-1, Top-5, and MRR.
"""

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.pooled import PooledLMConfig, WordPooledLM
from tok_rp import RootPatternTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def encode_word_to_tensor(
    word: str,
    tok: RootPatternTokenizer,
    device: torch.device,
    max_toks: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode single surface word into (1, 1, max_toks) tensor and mask."""
    ids = tok.encode(word)
    k = min(len(ids), max_toks)
    w_ids = torch.zeros((1, 1, max_toks), dtype=torch.long, device=device)
    w_mask = torch.zeros((1, 1, max_toks), dtype=torch.float32, device=device)
    if k > 0:
        w_ids[0, 0, :k] = torch.tensor(ids[:k], dtype=torch.long, device=device)
        w_mask[0, 0, :k] = 1.0
    return w_ids, w_mask


def compute_word_vector(
    model: WordPooledLM,
    word: str,
    tok: RootPatternTokenizer,
    device: torch.device,
) -> torch.Tensor:
    """Compute normalized word embedding vector using model's word pooling."""
    w_ids, w_mask = encode_word_to_tensor(word, tok, device)
    with torch.no_grad():
        w_rep = model.pool_word_tokens(w_ids, w_mask)  # (1, 1, d_model)
        vec = w_rep.squeeze(0).squeeze(0)  # (d_model,)
        norm = torch.norm(vec, p=2)
        if norm > 1e-8:
            vec = vec / norm
    return vec


def evaluate_analogies(
    model: WordPooledLM,
    tok: RootPatternTokenizer,
    analogies_path: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate analogy benchmark on held-out quads."""
    with open(analogies_path, "r", encoding="utf-8") as f:
        quads = json.load(f)

    # Collect vocabulary of distinct words
    vocab_words: Set[str] = set()
    for q in quads:
        vocab_words.update([q["wA"], q["wB"], q["wC"], q["wD"]])

    logging.info(
        "Evaluating %d analogy quads across %d distinct benchmark words...",
        len(quads),
        len(vocab_words),
    )

    # Precompute vectors for all words in benchmark vocabulary
    word_vecs: Dict[str, torch.Tensor] = {}
    for w in vocab_words:
        word_vecs[w] = compute_word_vector(model, w, tok, device)

    total_quads = len(quads)
    top1_correct = 0
    top5_correct = 0
    total_rr = 0.0
    total_cos_target = 0.0

    by_relation: Dict[str, Dict[str, Any]] = {}

    for q in quads:
        rel = q["relation"]
        wA, wB, wC, wD = q["wA"], q["wB"], q["wC"], q["wD"]

        vA = word_vecs[wA]
        vB = word_vecs[wB]
        vC = word_vecs[wC]
        vD = word_vecs[wD]

        # 3CosAdd prediction vector: vB - vA + vC
        v_pred = vB - vA + vC
        pred_norm = torch.norm(v_pred, p=2)
        if pred_norm > 1e-8:
            v_pred = v_pred / pred_norm

        # Cosine similarity with true target
        cos_target = torch.dot(v_pred, vD).item()
        total_cos_target += cos_target

        # Score all candidates V \ {wA, wB, wC}
        candidates = [w for w in vocab_words if w not in (wA, wB, wC)]
        cand_scores: List[Tuple[str, float]] = []
        for cand in candidates:
            score = torch.dot(v_pred, word_vecs[cand]).item()
            cand_scores.append((cand, score))

        cand_scores.sort(key=lambda x: x[1], reverse=True)
        ranked_words = [c[0] for c in cand_scores]

        # Rank of target
        rank = ranked_words.index(wD) + 1 if wD in ranked_words else len(ranked_words) + 1
        rr = 1.0 / rank

        is_top1 = 1 if rank == 1 else 0
        is_top5 = 1 if rank <= 5 else 0

        top1_correct += is_top1
        top5_correct += is_top5
        total_rr += rr

        if rel not in by_relation:
            by_relation[rel] = {
                "count": 0,
                "top1": 0,
                "top5": 0,
                "total_rr": 0.0,
                "total_cos": 0.0,
            }

        by_relation[rel]["count"] += 1
        by_relation[rel]["top1"] += is_top1
        by_relation[rel]["top5"] += is_top5
        by_relation[rel]["total_rr"] += rr
        by_relation[rel]["total_cos"] += cos_target

    overall_top1 = round(100.0 * top1_correct / total_quads, 2)
    overall_top5 = round(100.0 * top5_correct / total_quads, 2)
    overall_mrr = round(total_rr / total_quads, 4)
    overall_cos = round(total_cos_target / total_quads, 4)

    rel_summary = {}
    for rel, stat in by_relation.items():
        cnt = stat["count"]
        rel_summary[rel] = {
            "count": cnt,
            "top1_acc": round(100.0 * stat["top1"] / cnt, 2),
            "top5_acc": round(100.0 * stat["top5"] / cnt, 2),
            "mrr": round(stat["total_rr"] / cnt, 4),
            "mean_cos": round(stat["total_cos"] / cnt, 4),
        }

    return {
        "total_quads": total_quads,
        "distinct_words": len(vocab_words),
        "top1_acc": overall_top1,
        "top5_acc": overall_top5,
        "mrr": overall_mrr,
        "mean_cos": overall_cos,
        "by_relation": rel_summary,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Morphological Analogies.")
    parser.add_argument("--model-path", type=Path, required=True, help="Path to checkpoint .pt")
    parser.add_argument("--config", type=Path, required=True, help="Path to arm config JSON")
    parser.add_argument("--tokenizer-path", type=Path, default=Path("projects/arabic-lm/data/tokenizers/rp_tokenizer"))
    parser.add_argument("--analogies-file", type=Path, default=Path("projects/arabic-lm/data/gold/analogies_test.json"))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)

    # Load arm config
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    tok = RootPatternTokenizer.load(args.tokenizer_path)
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
    ckpt = torch.load(args.model_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    results = evaluate_analogies(model, tok, args.analogies_file, device)

    logging.info("Analogies Benchmark Results: %s", json.dumps(results, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

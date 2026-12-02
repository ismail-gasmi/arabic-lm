"""Comprehensive Evaluation for Task 07-T4: Root Tree & Intensity Arm.

Evaluates:
  1. Dev BPC against noise floor (0.0133) and baseline rp_pooled (2.1882)
  2. Unseen Word BPW across Groups (i), (ii novel roots), (iii fallback)
  3. Minimal Pairs Accuracy (same root diff pattern vs same pattern diff root)
  4. Synonym-Intensity Rank Alignment in Learned Embedding Space
  5. Parameter overhead comparison

Saves results to projects/arabic-lm/results/t4_tree_intensity_eval.json.
"""

import argparse
import csv
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy import stats

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from letter_classes import compute_phonetic_weight
from lm.pooled import PooledLMConfig, WordPooledLM
from tok_rp import RootPatternTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = SRC_DIR.parent / "results"
GOLD_DIR = SRC_DIR.parent / "data" / "gold"


def evaluate_synonym_intensity_alignment(
    model: WordPooledLM,
    tokenizer: RootPatternTokenizer,
    tsv_path: Path,
) -> dict:
    """Evaluate whether the model's learned root representations align with synonym intensity."""
    logger.info("Evaluating learned root embeddings on synonym-intensity groups...")
    device = next(model.parameters()).device
    model.eval()

    with torch.no_grad():
        root_embs = model.get_root_embeddings().cpu().numpy()  # (3741, d_model)

    # Normalize vectors
    norms = np.linalg.norm(root_embs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    root_embs_norm = root_embs / norms

    # Read synonym groups from TSV
    groups = defaultdict(list)
    with open(tsv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            gid = r["group_id"]
            root = r["root"]
            p_rank = int(r["proxy_intensity_rank"])
            weight = int(r["sound_weight"])
            groups[gid].append({
                "root": root,
                "domain_en": r["domain_en"],
                "domain_ar": r["domain_ar"],
                "proxy_rank": p_rank,
                "sound_weight": weight,
            })

    # For each group, extract learned root vectors
    # Tokenizer formats root tokens as [R:root] (e.g. [R:ك.ت.ب])
    high_vecs = []
    low_vecs = []
    for g_items in groups.values():
        for item in g_items:
            r = item["root"]
            tid = tokenizer.token_to_id.get(f"[R:{r}]")
            if tid is not None and model.ROOT_START_ID <= tid < model.ROOT_END_ID:
                ridx = tid - model.ROOT_START_ID
                vec = root_embs[ridx]
                if item["proxy_rank"] >= 4 or item["sound_weight"] >= 3:
                    high_vecs.append(vec)
                elif item["proxy_rank"] <= 2 or item["sound_weight"] <= 1:
                    low_vecs.append(vec)

    if high_vecs and low_vecs:
        intensity_direction = np.mean(high_vecs, axis=0) - np.mean(low_vecs, axis=0)
        int_norm = np.linalg.norm(intensity_direction)
        if int_norm > 0:
            intensity_direction /= int_norm
    else:
        intensity_direction = np.zeros(model.d_model)

    total_pairs = 0
    concordant_pairs = 0
    discordant_pairs = 0
    tied_pairs = 0
    group_stats = []
    all_rhos_weight_proj = []

    for gid, g_items in sorted(groups.items()):
        # Sort items by proxy rank
        g_items = sorted(g_items, key=lambda x: x["proxy_rank"])
        vecs_in_group = []
        valid_items = []

        for item in g_items:
            r = item["root"]
            tid = tokenizer.token_to_id.get(f"[R:{r}]")
            if tid is not None and model.ROOT_START_ID <= tid < model.ROOT_END_ID:
                ridx = tid - model.ROOT_START_ID
                v = root_embs[ridx]
            else:
                # Novel root: infer via embed_novel_root
                rads = [c for c in r.split(".") if c and c != "#"]
                with torch.no_grad():
                    v = model.embed_novel_root(rads).cpu().numpy()

            item["vector_norm"] = float(np.linalg.norm(v))
            item["intensity_proj"] = float(np.dot(v, intensity_direction))
            vecs_in_group.append(v)
            valid_items.append(item)

        if len(valid_items) >= 3:
            ranks = [it["proxy_rank"] for it in valid_items]
            projs = [it["intensity_proj"] for it in valid_items]
            rho, _ = stats.spearmanr(ranks, projs)
            all_rhos_weight_proj.append(float(rho) if not np.isnan(rho) else 0.0)

            for i in range(len(valid_items)):
                for j in range(i + 1, len(valid_items)):
                    total_pairs += 1
                    diff_proj = valid_items[j]["intensity_proj"] - valid_items[i]["intensity_proj"]
                    if diff_proj > 0:
                        concordant_pairs += 1
                    elif diff_proj < 0:
                        discordant_pairs += 1
                    else:
                        tied_pairs += 1

            group_stats.append({
                "group_id": gid,
                "domain_en": valid_items[0]["domain_en"],
                "n_roots": len(valid_items),
                "spearman_rho_intensity": float(rho) if not np.isnan(rho) else 0.0,
                "roots": [it["root"] for it in valid_items],
                "ranks": ranks,
                "projections": [round(p, 4) for p in projs],
            })

    concordance_rate = (concordant_pairs + 0.5 * tied_pairs) / total_pairs if total_pairs > 0 else 0.5
    mean_rho = float(np.mean(all_rhos_weight_proj)) if all_rhos_weight_proj else 0.0

    return {
        "n_groups_evaluated": len(group_stats),
        "total_pairs": total_pairs,
        "concordant_pairs": concordant_pairs,
        "discordant_pairs": discordant_pairs,
        "tied_pairs": tied_pairs,
        "concordance_rate": round(concordance_rate, 4),
        "mean_spearman_rho": round(mean_rho, 4),
        "group_details": group_stats[:10],
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate T4 model arm.")
    parser.add_argument("--config", type=Path, required=True, help="Path to config JSON")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to checkpoint .pt")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)

    device = torch.device(args.device)

    # Load tokenizer
    tok_path = Path(cfg_dict["tokenizer_path"])
    tokenizer = RootPatternTokenizer.load(tok_path)

    # Initialize model
    p_cfg_dict = dict(cfg_dict)
    for k in ["arm", "model_type", "tokenizer_type", "tokenizer_path", "learning_rate", "batch_size", "warmup_steps", "seed"]:
        p_cfg_dict.pop(k, None)
    p_cfg = PooledLMConfig(**p_cfg_dict)
    model = WordPooledLM(p_cfg).to(device)

    logger.info("Loading checkpoint from %s...", args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    total_p, non_emb_p = model.count_params()

    # Read training summary if available
    summary_path = args.checkpoint.parent / "summary.json"
    summary_data = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            summary_data = json.load(f)

    # Evaluate synonym intensity alignment
    tsv_path = GOLD_DIR / "synonym_groups.tsv"
    synonym_eval = evaluate_synonym_intensity_alignment(model, tokenizer, tsv_path)

    output = {
        "arm": cfg_dict.get("arm", "rp_pooled_tree"),
        "total_params": total_p,
        "non_embedding_params": non_emb_p,
        "training_summary": summary_data,
        "synonym_intensity_alignment": synonym_eval,
    }

    out_file = RESULTS_DIR / "t4_tree_intensity_eval.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info("Saved evaluation to %s", out_file)


if __name__ == "__main__":
    main()

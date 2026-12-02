"""Evaluate Root Tree Semantic Coherence Branch by Branch (Task 07 - T1).

Tests:
  - Level 1: for each first letter (C1), are its roots closer in meaning than matched random sets?
  - Level 2: for each first-two-letter pair (C1 C2) with >= 8 roots, are its roots closer in meaning?
  - Benjamini-Hochberg (FDR 10%) across branches.
  - Directional control: repeat with reversed positions (C3 and C3 C2).
  - Extract roots and glosses for top coherent branches and least coherent branches.
"""

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def load_root_vectors_and_glosses(
    vec_path: Path,
    gloss_path: Path,
) -> Tuple[List[str], np.ndarray, Dict[str, Any]]:
    """Load normalized root vectors and gloss tags for triliteral roots."""
    data = np.load(vec_path, allow_pickle=True)
    raw_roots = data["roots"]
    raw_vectors = data["vectors"]

    with open(gloss_path, "r", encoding="utf-8") as f:
        gloss_dict = json.load(f)

    # Filter strictly valid triliteral roots (c1.c2.c3)
    valid_roots = []
    valid_vecs = []

    for r, v in zip(raw_roots, raw_vectors):
        parts = r.split(".")
        if len(parts) == 3 and all(len(p) == 1 and p != "#" for p in parts):
            norm = np.linalg.norm(v)
            if norm > 1e-6:
                valid_roots.append(r)
                valid_vecs.append(v / norm)

    norm_vecs = np.array(valid_vecs, dtype=np.float32)
    logging.info("Loaded %d normalized triliteral root vectors (dim=%d)", len(valid_roots), norm_vecs.shape[1])
    return valid_roots, norm_vecs, gloss_dict


def compute_branch_mean_sim(vecs: np.ndarray) -> float:
    """Compute mean pairwise cosine similarity of normalized vectors in O(N*d) time."""
    n = len(vecs)
    if n < 2:
        return 0.0
    sum_vec = np.sum(vecs, axis=0)
    norm_sq = np.sum(sum_vec * sum_vec)
    mean_sim = (norm_sq - n) / (n * (n - 1))
    return float(mean_sim)


def run_branch_permutation_test(
    branch_indices: List[int],
    all_vectors: np.ndarray,
    freq_bins: np.ndarray,
    n_perms: int = 10000,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, float, float, float]:
    """Test branch coherence against matched null permutations.

    Returns:
      (obs_sim, null_mean, null_std, z_score, p_value)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n = len(branch_indices)
    branch_vecs = all_vectors[branch_indices]
    obs_sim = compute_branch_mean_sim(branch_vecs)

    # Vectorized bin-matched sampling
    target_bins = freq_bins[branch_indices]
    unique_bins, counts_in_branch = np.unique(target_bins, return_counts=True)
    bin_to_indices = defaultdict(list)
    for idx, b in enumerate(freq_bins):
        bin_to_indices[b].append(idx)

    chunk_size = 2500
    n_chunks = (n_perms + chunk_size - 1) // chunk_size
    null_sims_list = []

    for _ in range(n_chunks):
        cur_perms = min(chunk_size, n_perms - len(null_sims_list) * chunk_size)
        perm_idx_parts = []
        for ub, cb in zip(unique_bins, counts_in_branch):
            pool = np.array(bin_to_indices[ub])
            sampled = rng.choice(pool, size=(cur_perms, cb))
            perm_idx_parts.append(sampled)

        perm_idx = np.concatenate(perm_idx_parts, axis=1)  # (cur_perms, n)
        # Vectorized similarity: ||sum v_i||^2 - n / (n*(n-1))
        sampled_vecs = all_vectors[perm_idx]  # (cur_perms, n, d)
        sum_vecs = sampled_vecs.sum(axis=1)    # (cur_perms, d)
        norm_sq = np.sum(sum_vecs * sum_vecs, axis=1)  # (cur_perms,)
        cur_sims = (norm_sq - n) / (n * (n - 1))
        null_sims_list.append(cur_sims)

    null_sims = np.concatenate(null_sims_list)[:n_perms]

    null_mean = float(np.mean(null_sims))
    null_std = float(np.std(null_sims)) + 1e-9
    z_score = float((obs_sim - null_mean) / null_std)
    p_val = float((1.0 + np.sum(null_sims >= obs_sim)) / (n_perms + 1.0))

    return obs_sim, null_mean, null_std, z_score, p_val


def benjamini_hochberg(p_values: List[float], q_thresh: float = 0.10) -> List[bool]:
    """Perform Benjamini-Hochberg FDR correction at rate q."""
    m = len(p_values)
    if m == 0:
        return []
    sorted_pairs = sorted(enumerate(p_values), key=lambda x: x[1])
    is_sig = [False] * m

    max_k = -1
    for k, (orig_idx, p) in enumerate(sorted_pairs, start=1):
        crit = (k / m) * q_thresh
        if p <= crit:
            max_k = k

    if max_k > 0:
        for k in range(max_k):
            orig_idx = sorted_pairs[k][0]
            is_sig[orig_idx] = True

    return is_sig


def evaluate_root_trees(
    vec_path: Path,
    gloss_path: Path,
    out_json: Path,
    min_l2_roots: int = 8,
    n_perms: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full T1 tree coherence evaluation across forward and reverse hierarchies."""
    roots, vectors, gloss_dict = load_root_vectors_and_glosses(vec_path, gloss_path)
    rng = np.random.default_rng(seed)

    # Assign frequency bins from corpus counts in gloss_dict
    counts = np.array([gloss_dict.get(r, {}).get("corpus_count", 0) for r in roots], dtype=np.float32)
    log_counts = np.log1p(counts)
    n_bins = 5
    quantiles = np.quantile(log_counts, np.linspace(0, 1, n_bins + 1))
    freq_bins = np.digitize(log_counts, quantiles[1:-1])

    # 1. Forward hierarchy: Level 1 (C1), Level 2 (C1 C2)
    fwd_l1 = defaultdict(list)
    fwd_l2 = defaultdict(list)

    # 2. Reverse hierarchy: Level 1 (C3), Level 2 (C3 C2)
    rev_l1 = defaultdict(list)
    rev_l2 = defaultdict(list)

    for idx, r in enumerate(roots):
        c1, c2, c3 = r.split(".")
        fwd_l1[c1].append(idx)
        fwd_l2[f"{c1}.{c2}"].append(idx)

        rev_l1[c3].append(idx)
        rev_l2[f"{c3}.{c2}"].append(idx)

    def process_branches(branch_dict: Dict[str, List[int]], min_size: int, level_name: str) -> List[Dict[str, Any]]:
        results = []
        qual_branches = {k: v for k, v in branch_dict.items() if len(v) >= min_size}
        logging.info("Testing %d qualifying branches for %s (min_size=%d)...", len(qual_branches), level_name, min_size)

        branch_keys = sorted(qual_branches.keys())
        p_vals = []
        raw_stats = []

        for b_key in branch_keys:
            b_indices = qual_branches[b_key]
            obs, n_mean, n_std, z, p = run_branch_permutation_test(b_indices, vectors, freq_bins, n_perms, rng)
            p_vals.append(p)
            raw_stats.append((b_key, b_indices, obs, n_mean, n_std, z, p))

        is_sig = benjamini_hochberg(p_vals, q_thresh=0.10)

        for (b_key, b_indices, obs, n_mean, n_std, z, p), sig in zip(raw_stats, is_sig):
            b_roots = [roots[i] for i in b_indices]
            b_glosses = []
            for r in b_roots[:10]:  # sample glosses
                g_entry = gloss_dict.get(r, {})
                gl = g_entry.get("glosses", [])
                b_glosses.append(f"{r} ({', '.join(gl[:3]) if gl else 'n/a'})")

            results.append({
                "branch": b_key,
                "level": level_name,
                "n_roots": len(b_indices),
                "obs_sim": round(obs, 4),
                "null_mean": round(n_mean, 4),
                "null_std": round(n_std, 4),
                "z_score": round(z, 2),
                "p_value": round(p, 5),
                "fdr_10_significant": sig,
                "sample_roots_and_glosses": b_glosses,
                "all_roots": b_roots,
            })

        return results

    logging.info("--- Evaluating Forward Hierarchy (C1 -> C1.C2) ---")
    fwd_l1_res = process_branches(fwd_l1, min_size=5, level_name="forward_L1_C1")
    fwd_l2_res = process_branches(fwd_l2, min_size=min_l2_roots, level_name="forward_L2_C1C2")

    logging.info("--- Evaluating Reverse Hierarchy (C3 -> C3.C2) ---")
    rev_l1_res = process_branches(rev_l1, min_size=5, level_name="reverse_L1_C3")
    rev_l2_res = process_branches(rev_l2, min_size=min_l2_roots, level_name="reverse_L2_C3C2")

    # Aggregate summaries
    def summarize(res_list: List[Dict[str, Any]], total_roots_count: int) -> Dict[str, Any]:
        total_branches = len(res_list)
        sig_branches = [r for r in res_list if r["fdr_10_significant"]]
        sig_roots = set()
        for b in sig_branches:
            sig_roots.update(b["all_roots"])
        return {
            "total_branches_tested": total_branches,
            "fdr_10_coherent_branches": len(sig_branches),
            "share_coherent_branches": round(len(sig_branches) / total_branches, 4) if total_branches > 0 else 0.0,
            "coherent_roots_count": len(sig_roots),
            "share_of_total_roots": round(len(sig_roots) / total_roots_count, 4),
            "mean_z_score": round(float(np.mean([r["z_score"] for r in res_list])), 2) if res_list else 0.0,
        }

    summary = {
        "dataset_total_roots": len(roots),
        "forward_L1": summarize(fwd_l1_res, len(roots)),
        "forward_L2": summarize(fwd_l2_res, len(roots)),
        "reverse_L1": summarize(rev_l1_res, len(roots)),
        "reverse_L2": summarize(rev_l2_res, len(roots)),
        "forward_L1_results": fwd_l1_res,
        "forward_L2_results": fwd_l2_res,
        "reverse_L1_results": rev_l1_res,
        "reverse_L2_results": rev_l2_res,
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logging.info("Saved Task 07 T1 results to %s", out_json)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate root tree coherence.")
    parser.add_argument("--vec-path", type=Path, default=Path("projects/arabic-lm/data/meaning/root_vectors_w2v.npz"))
    parser.add_argument("--gloss-path", type=Path, default=Path("projects/arabic-lm/data/meaning/root_gloss_tags.json"))
    parser.add_argument("--out-json", type=Path, default=Path("projects/arabic-lm/results/root_tree_eval.json"))
    parser.add_argument("--min-l2-roots", type=int, default=8)
    parser.add_argument("--n-perms", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = evaluate_root_trees(
        vec_path=args.vec_path,
        gloss_path=args.gloss_path,
        out_json=args.out_json,
        min_l2_roots=args.min_l2_roots,
        n_perms=args.n_perms,
        seed=args.seed,
    )

    print("\n=== ROOT TREE COHERENCE SUMMARY ===")
    print(f"Total Triliteral Roots: {summary['dataset_total_roots']}")
    for k in ["forward_L1", "forward_L2", "reverse_L1", "reverse_L2"]:
        s = summary[k]
        print(f"\n[{k}]:")
        print(f"  Branches Tested:      {s['total_branches_tested']}")
        print(f"  FDR 10% Coherent:     {s['fdr_10_coherent_branches']} ({s['share_coherent_branches']*100:.1f}%)")
        print(f"  Roots in Coherent:    {s['coherent_roots_count']} ({s['share_of_total_roots']*100:.1f}%)")
        print(f"  Mean Z-Score:         {s['mean_z_score']}")


if __name__ == "__main__":
    main()

"""Statistical tests for Letter-Class Permutation Families (H2) and Nuclei/Trees (H3/T1).

Task 07-T2:
Re-tests H2 and H3 with letters replaced by:
  1. Place of Articulation (Makharij, 7 classes)
  2. Rasm Dot Skeleton (9 archetypes + isolated)

Compares results side-by-side against Task 05 exact-letter baselines.
"""

import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# Ensure projects/arabic-lm/src is in sys.path
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from letter_classes import (
    CHAR_TO_PLACE,
    CHAR_TO_SKELETON,
    PLACE_CLASSES,
    SKELETON_CLASSES,
    get_root_place_multiset,
    get_root_skeleton_multiset,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = SRC_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def benjamini_hochberg(p_values: List[float], q: float = 0.10) -> List[bool]:
    """Benjamini-Hochberg FDR control."""
    m = len(p_values)
    if m == 0:
        return []
    sorted_indices = sorted(range(m), key=lambda i: p_values[i])
    sorted_p = [p_values[i] for i in sorted_indices]

    max_k = -1
    for k in range(m):
        threshold = (k + 1) / m * q
        if sorted_p[k] <= threshold:
            max_k = k

    is_sig = [False] * m
    if max_k >= 0:
        for k in range(max_k + 1):
            is_sig[sorted_indices[k]] = True
    return is_sig


def compute_grouping_similarity(
    groups: Dict[Tuple, List[int]],
    V: np.ndarray,
    n_perms: int = 10000,
    seed: int = 42,
    batch_size: int = 500,
) -> Tuple[float, float, float, float, float, List[dict]]:
    """Compute observed similarity, null distribution, d, p for a partitioning into groups."""
    multi_groups = {k: v for k, v in groups.items() if len(v) >= 2}
    if not multi_groups:
        return 0.0, 0.0, 0.0, 0.0, 1.0, []

    N_items = len(V)
    n_groups = len(multi_groups)
    group_sizes = np.array([len(v) for v in multi_groups.values()], dtype=np.float32)
    total_pairs = int(np.sum(group_sizes * (group_sizes - 1) / 2))

    if total_pairs == 0:
        return 0.0, 0.0, 0.0, 0.0, 1.0, []

    # Sparse-like matrix A: shape (n_groups, N_items)
    A = np.zeros((n_groups, N_items), dtype=np.float32)
    for g_idx, members in enumerate(multi_groups.values()):
        A[g_idx, members] = 1.0

    # Observed dot products
    S_obs = A @ V  # (n_groups, dim)
    group_pair_sums = 0.5 * (np.sum(S_obs**2, axis=1) - group_sizes)
    obs_pair_sum = np.sum(group_pair_sums)
    obs_mean = float(obs_pair_sum / total_pairs)

    # Per-group stats
    group_stats = []
    for g_idx, (g_key, members) in enumerate(multi_groups.items()):
        g_size = group_sizes[g_idx]
        g_pairs = g_size * (g_size - 1) / 2
        g_mean = float(group_pair_sums[g_idx] / g_pairs) if g_pairs > 0 else 0.0
        group_stats.append({
            "key": "-".join(g_key) if isinstance(g_key, tuple) else str(g_key),
            "count": int(g_size),
            "mean_sim": g_mean,
            "member_indices": members,
        })
    group_stats.sort(key=lambda x: x["mean_sim"], reverse=True)

    # Permutations
    rng = np.random.default_rng(seed)
    perm_means = np.zeros(n_perms, dtype=np.float32)

    for b in range(0, n_perms, batch_size):
        bs = min(batch_size, n_perms - b)
        perms = np.array([rng.permutation(N_items) for _ in range(bs)])
        V_perm = V[perms]  # (bs, N_items, dim)
        S_perm = np.matmul(A, V_perm)  # (bs, n_groups, dim)
        perm_pair_sums = 0.5 * np.sum(np.sum(S_perm**2, axis=2) - group_sizes, axis=1)
        perm_means[b : b + bs] = perm_pair_sums / total_pairs

    null_mean = float(np.mean(perm_means))
    null_std = float(np.std(perm_means))
    diff = obs_mean - null_mean
    d = float(diff / null_std) if null_std > 0 else 0.0
    p = float(np.mean(np.abs(perm_means - null_mean) >= np.abs(diff)))

    return obs_mean, null_mean, null_std, d, p, group_stats


def evaluate_branch_coherence(
    branch_dict: Dict[str, List[int]],
    V: np.ndarray,
    n_perms: int = 10000,
    seed: int = 42,
) -> List[dict]:
    """Evaluate branch-by-branch semantic coherence against matched null."""
    N_total = len(V)
    rng = np.random.default_rng(seed)
    results = []

    for branch_name, members in sorted(branch_dict.items()):
        N_b = len(members)
        if N_b < 2:
            continue
        v_b = V[members]
        sum_v = np.sum(v_b, axis=0)
        norm_sq = np.sum(sum_v**2)
        obs_sim = float((norm_sq - N_b) / (N_b * (N_b - 1)))

        # Chunked vectorized null
        chunk_size = 2500
        n_chunks = (n_perms + chunk_size - 1) // chunk_size
        null_sims_list = []
        for _ in range(n_chunks):
            cur_p = min(chunk_size, n_perms - len(null_sims_list) * chunk_size)
            idx_mat = rng.choice(N_total, size=(cur_p, N_b))
            v_perm = V[idx_mat]
            sums_perm = np.sum(v_perm, axis=1)
            norms_sq_perm = np.sum(sums_perm**2, axis=1)
            cur_sims = (norms_sq_perm - N_b) / (N_b * (N_b - 1))
            null_sims_list.append(cur_sims)
        null_sims = np.concatenate(null_sims_list)[:n_perms]

        null_mean = float(np.mean(null_sims))
        null_std = float(np.std(null_sims))
        diff = obs_sim - null_mean
        z_score = float(diff / null_std) if null_std > 0 else 0.0
        p_val = float(np.mean(null_sims >= obs_sim))

        results.append({
            "branch": branch_name,
            "n_roots": N_b,
            "obs_sim": obs_sim,
            "null_mean": null_mean,
            "null_std": null_std,
            "z_score": z_score,
            "p_value": p_val,
            "member_indices": members,
        })

    # Apply BH FDR 10%
    p_vals = [r["p_value"] for r in results]
    sig_flags = benjamini_hochberg(p_vals, q=0.10)
    for r, sig in zip(results, sig_flags):
        r["fdr_10_significant"] = sig

    return results


def main():
    logger.info("Loading root vectors and linguistic metadata...")
    vec_path = SRC_DIR.parent / "data" / "meaning" / "root_vectors_w2v.npz"
    tag_path = SRC_DIR.parent / "data" / "meaning" / "root_gloss_tags.json"

    vec_data = np.load(vec_path, allow_pickle=True)
    all_roots = list(vec_data["roots"])
    raw_vecs = vec_data["vectors"].astype(np.float32)

    # L2 normalize
    norms = np.linalg.norm(raw_vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    all_vecs = raw_vecs / norms

    with open(tag_path, "r", encoding="utf-8") as f:
        tag_data = json.load(f)

    root_to_idx = {r: i for i, r in enumerate(all_roots)}

    # Strong triliteral roots
    strong_roots = [
        r for r in all_roots
        if tag_data.get(r, {}).get("is_strong") and len(r.split(".")) == 3
    ]
    strong_indices = np.array([root_to_idx[r] for r in strong_roots], dtype=np.int32)
    V = all_vecs[strong_indices]
    N_roots = len(strong_roots)
    logger.info("Evaluating on %d strong triliteral roots.", N_roots)

    # -------------------------------------------------------------
    # 1. H2 Permutation Families
    # -------------------------------------------------------------
    logger.info("1. Running H2 Permutation Families (Place & Skeleton)...")

    # (a) Place families
    place_groups = defaultdict(list)
    for idx, r in enumerate(strong_roots):
        sig = get_root_place_multiset(r)
        place_groups[sig].append(idx)

    obs_p, null_p, std_p, d_p, p_val_p, stats_p = compute_grouping_similarity(
        place_groups, V, n_perms=10000, seed=42
    )
    n_pairs_p = sum(len(v) * (len(v) - 1) // 2 for v in place_groups.values() if len(v) >= 2)

    logger.info(
        "H2 Place: %d families, %d pairs. Obs=%.5f, Null=%.5f (std=%.5f), d=%+.2f, p=%.4f",
        len([v for v in place_groups.values() if len(v) >= 2]),
        n_pairs_p,
        obs_p,
        null_p,
        std_p,
        d_p,
        p_val_p,
    )

    # Enrich top place families with glosses
    for item in stats_p[:10]:
        mem_roots = [strong_roots[i] for i in item["member_indices"]]
        item["sample_roots"] = mem_roots[:6]
        item["sample_glosses"] = [
            f"{r} ({', '.join(tag_data.get(r, {}).get('glosses', [])[:2])})"
            for r in mem_roots[:4]
        ]
        del item["member_indices"]

    # (b) Skeleton families
    skel_groups = defaultdict(list)
    for idx, r in enumerate(strong_roots):
        sig = get_root_skeleton_multiset(r)
        skel_groups[sig].append(idx)

    obs_s, null_s, std_s, d_s, p_val_s, stats_s = compute_grouping_similarity(
        skel_groups, V, n_perms=10000, seed=42
    )
    n_pairs_s = sum(len(v) * (len(v) - 1) // 2 for v in skel_groups.values() if len(v) >= 2)

    logger.info(
        "H2 Skeleton: %d families, %d pairs. Obs=%.5f, Null=%.5f (std=%.5f), d=%+.2f, p=%.4f",
        len([v for v in skel_groups.values() if len(v) >= 2]),
        n_pairs_s,
        obs_s,
        null_s,
        std_s,
        d_s,
        p_val_s,
    )

    for item in stats_s[:10]:
        mem_roots = [strong_roots[i] for i in item["member_indices"]]
        item["sample_roots"] = mem_roots[:6]
        item["sample_glosses"] = [
            f"{r} ({', '.join(tag_data.get(r, {}).get('glosses', [])[:2])})"
            for r in mem_roots[:4]
        ]
        del item["member_indices"]

    # -------------------------------------------------------------
    # 2. H3 Two-Letter Nuclei (Classes)
    # -------------------------------------------------------------
    logger.info("2. Running H3 Two-Letter Nuclei (Place & Skeleton)...")

    # Helper for nuclei
    def run_nuclei_eval(extractor, label):
        pos_results = {}
        for pos_name, get_key in [
            ("initial_1_2", lambda r: (extractor(r[0]), extractor(r[1]))),
            ("final_2_3", lambda r: (extractor(r[1]), extractor(r[2]))),
            ("discontinuous_1_3", lambda r: (extractor(r[0]), extractor(r[2]))),
        ]:
            groups = defaultdict(list)
            for idx, r in enumerate(strong_roots):
                rads = r.split(".")
                key = get_key(rads)
                groups[key].append(idx)

            obs, null_m, null_sd, eff_d, p_v, g_stats = compute_grouping_similarity(
                groups, V, n_perms=10000, seed=42
            )
            n_multi = len([v for v in groups.values() if len(v) >= 2])
            n_p = sum(len(v) * (len(v) - 1) // 2 for v in groups.values() if len(v) >= 2)

            for item in g_stats[:5]:
                mem_roots = [strong_roots[i] for i in item["member_indices"]]
                item["sample_glosses"] = [
                    f"{r} ({', '.join(tag_data.get(r, {}).get('glosses', [])[:2])})"
                    for r in mem_roots[:3]
                ]
                del item["member_indices"]

            pos_results[pos_name] = {
                "n_nuclei": n_multi,
                "n_pairs": n_p,
                "observed_mean": obs,
                "null_mean": null_m,
                "null_std": null_sd,
                "effect_d": eff_d,
                "p_value": p_v,
                "top_5": g_stats[:5],
            }
            logger.info(
                "H3 %s %s: %d nuclei, %d pairs. Obs=%.5f, Null=%.5f, d=%+.2f, p=%.4f",
                label, pos_name, n_multi, n_p, obs, null_m, eff_d, p_v
            )
        return pos_results

    h3_place = run_nuclei_eval(lambda c: CHAR_TO_PLACE.get(c, "unknown"), "Place")
    h3_skel = run_nuclei_eval(lambda c: CHAR_TO_SKELETON.get(c, "unknown"), "Skeleton")

    # -------------------------------------------------------------
    # 3. Tree Branch Tests (Level 1 and Level 2)
    # -------------------------------------------------------------
    logger.info("3. Running Tree Branch Tests over Classes...")

    # (a) Place Trees
    place_l1_dict = defaultdict(list)
    place_l2_dict = defaultdict(list)
    for idx, r in enumerate(strong_roots):
        c1, c2, c3 = r.split(".")
        p1 = CHAR_TO_PLACE.get(c1, "unknown")
        p2 = CHAR_TO_PLACE.get(c2, "unknown")
        place_l1_dict[p1].append(idx)
        place_l2_dict[f"{p1}.{p2}"].append(idx)

    # Filter L2 with N >= 8
    place_l2_filtered = {k: v for k, v in place_l2_dict.items() if len(v) >= 8}

    place_tree_l1 = evaluate_branch_coherence(place_l1_dict, V, n_perms=10000, seed=42)
    place_tree_l2 = evaluate_branch_coherence(place_l2_filtered, V, n_perms=10000, seed=42)

    # (b) Skeleton Trees
    skel_l1_dict = defaultdict(list)
    skel_l2_dict = defaultdict(list)
    for idx, r in enumerate(strong_roots):
        c1, c2, c3 = r.split(".")
        s1 = CHAR_TO_SKELETON.get(c1, "unknown")
        s2 = CHAR_TO_SKELETON.get(c2, "unknown")
        skel_l1_dict[s1].append(idx)
        skel_l2_dict[f"{s1}.{s2}"].append(idx)

    skel_l2_filtered = {k: v for k, v in skel_l2_dict.items() if len(v) >= 8}

    skel_tree_l1 = evaluate_branch_coherence(skel_l1_dict, V, n_perms=10000, seed=42)
    skel_tree_l2 = evaluate_branch_coherence(skel_l2_filtered, V, n_perms=10000, seed=42)

    # Clean member_indices from tree results for JSON serialization
    def clean_tree_results(res_list):
        cleaned = []
        for r in res_list:
            c = dict(r)
            mem_roots = [strong_roots[i] for i in c["member_indices"]]
            c["sample_roots_and_glosses"] = [
                f"{root} ({', '.join(tag_data.get(root, {}).get('glosses', [])[:2])})"
                for root in mem_roots[:4]
            ]
            del c["member_indices"]
            cleaned.append(c)
        return cleaned

    tree_eval = {
        "place_L1": {
            "total_branches": len(place_tree_l1),
            "fdr_10_sig": sum(1 for r in place_tree_l1 if r["fdr_10_significant"]),
            "mean_z": float(np.mean([r["z_score"] for r in place_tree_l1])),
            "branches": clean_tree_results(place_tree_l1),
        },
        "place_L2": {
            "total_branches": len(place_tree_l2),
            "fdr_10_sig": sum(1 for r in place_tree_l2 if r["fdr_10_significant"]),
            "mean_z": float(np.mean([r["z_score"] for r in place_tree_l2])),
            "branches": clean_tree_results(place_tree_l2),
        },
        "skeleton_L1": {
            "total_branches": len(skel_tree_l1),
            "fdr_10_sig": sum(1 for r in skel_tree_l1 if r["fdr_10_significant"]),
            "mean_z": float(np.mean([r["z_score"] for r in skel_tree_l1])),
            "branches": clean_tree_results(skel_tree_l1),
        },
        "skeleton_L2": {
            "total_branches": len(skel_tree_l2),
            "fdr_10_sig": sum(1 for r in skel_tree_l2 if r["fdr_10_significant"]),
            "mean_z": float(np.mean([r["z_score"] for r in skel_tree_l2])),
            "branches": clean_tree_results(skel_tree_l2),
        },
    }

    # -------------------------------------------------------------
    # 4. Compile Full Output & Compare with Task 05
    # -------------------------------------------------------------
    final_output = {
        "dataset_total_roots": N_roots,
        "h2_permutation_families": {
            "task05_exact_letters": {
                "n_families": 448,
                "n_pairs": 1449,
                "observed_mean": 0.15462,
                "null_mean": 0.15637,
                "null_std": 0.0066,
                "effect_d": -0.26,
                "p_value": 0.7956,
            },
            "place_classes": {
                "n_families": len([v for v in place_groups.values() if len(v) >= 2]),
                "n_pairs": n_pairs_p,
                "observed_mean": obs_p,
                "null_mean": null_p,
                "null_std": std_p,
                "effect_d": d_p,
                "p_value": p_val_p,
                "top_10": stats_p[:10],
            },
            "skeleton_classes": {
                "n_families": len([v for v in skel_groups.values() if len(v) >= 2]),
                "n_pairs": n_pairs_s,
                "observed_mean": obs_s,
                "null_mean": null_s,
                "null_std": std_s,
                "effect_d": d_s,
                "p_value": p_val_s,
                "top_10": stats_s[:10],
            },
        },
        "h3_nuclei": {
            "task05_exact_letters": {
                "initial_C1C2": {"observed_mean": 0.15264, "null_mean": 0.15623, "effect_d": -0.54, "p_value": 0.5808},
                "final_C2C3": {"observed_mean": 0.15022, "null_mean": 0.15623, "effect_d": -0.91, "p_value": 0.3628},
                "discontinuous_C1C3": {"observed_mean": 0.15738, "null_mean": 0.15623, "effect_d": +0.17, "p_value": 0.8616},
            },
            "place_classes": h3_place,
            "skeleton_classes": h3_skel,
        },
        "trees": tree_eval,
    }

    out_file = RESULTS_DIR / "letter_class_eval.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2, ensure_ascii=False)
    logger.info("Saved complete letter-class evaluation to %s", out_file)


if __name__ == "__main__":
    main()

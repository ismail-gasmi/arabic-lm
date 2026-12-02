"""Statistical tests for Hypotheses H2 (Permutation Families) and H3 (Two-Letter Nuclei).

Task 05-T3:
- H2: Evaluate semantic cohesion of anagrammatic root permutations (same 3 consonants, scrambled order)
  vs random pairs, vs OCP-matched pairs, vs in-place 2-of-3 letter pairs.
- H3: Evaluate prefix nuclei (C1-C2) vs suffix nuclei (C2-C3) vs discontinuous shells (C1-C3).
- Outputs top 10 permutation families and top 10 nuclei with CAMeL glosses.
"""

import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CONSONANT_CLASSES = {
    "ب": "LABIAL", "ف": "LABIAL", "م": "LABIAL",
    "ت": "CORONAL_STOP", "د": "CORONAL_STOP", "ط": "CORONAL_STOP",
    "ث": "CORONAL_FRIC", "ذ": "CORONAL_FRIC", "ظ": "CORONAL_FRIC",
    "س": "CORONAL_FRIC", "ز": "CORONAL_FRIC", "ص": "CORONAL_FRIC",
    "ك": "DORSAL", "ق": "DORSAL", "غ": "DORSAL", "خ": "DORSAL",
    "ء": "GUTTURAL", "ه": "GUTTURAL", "ع": "GUTTURAL", "ح": "GUTTURAL",
    "ل": "SONORANT", "ن": "SONORANT", "ر": "SONORANT",
    "#": "WEAK", "و": "WEAK", "ي": "WEAK",
}


def get_root_class_signature(radicals: List[str]) -> Tuple[str, ...]:
    return tuple(sorted([CONSONANT_CLASSES.get(c, "OTHER") for c in radicals]))


def run_h2_permutations_test(
    roots: List[str],
    vectors: np.ndarray,
    tag_data: Dict[str, dict],
    n_perms: int = 10000,
    seed: int = 42,
) -> dict:
    """Test Hypothesis H2: Anagrammatic permutations share meaning."""
    logger.info("Running H2 Permutations Test...")
    root_to_idx = {r: i for i, r in enumerate(roots)}

    # Filter strong triliteral roots
    strong_roots = [
        r for r in roots
        if tag_data.get(r, {}).get("is_strong") and len(r.split(".")) == 3
    ]
    strong_indices = [root_to_idx[r] for r in strong_roots]
    logger.info("Total strong triliteral roots: %d", len(strong_roots))

    # Group by sorted characters
    families = defaultdict(list)
    for r in strong_roots:
        chars = tuple(sorted(r.split(".")))
        families[chars].append(r)

    multi_families = {k: v for k, v in families.items() if len(v) >= 2}

    # Extract all within-family pairs
    perm_pair_indices = []
    family_stats = []

    for chars, mems in sorted(multi_families.items()):
        mem_vecs = vectors[[root_to_idx[m] for m in mems]]
        pair_sims = []
        for i in range(len(mems)):
            for j in range(i + 1, len(mems)):
                idx1 = root_to_idx[mems[i]]
                idx2 = root_to_idx[mems[j]]
                perm_pair_indices.append((idx1, idx2))
                pair_sims.append(float(np.dot(vectors[idx1], vectors[idx2])))

        family_stats.append({
            "characters": chars,
            "roots": mems,
            "count": len(mems),
            "mean_sim": float(np.mean(pair_sims)),
            "glosses": {m: tag_data.get(m, {}).get("glosses", [])[:3] for m in mems},
        })

    # Sort families by internal mean similarity
    family_stats.sort(key=lambda x: x["mean_sim"], reverse=True)

    # Compute observed mean similarity across all permutation pairs
    obs_sims = np.array([np.dot(vectors[i1], vectors[i2]) for i1, i2 in perm_pair_indices], dtype=np.float32)
    obs_mean = float(np.mean(obs_sims))
    obs_std = float(np.std(obs_sims))
    N_pairs = len(perm_pair_indices)
    logger.info("H2: %d families, %d pairs. Observed mean sim: %.5f", len(multi_families), N_pairs, obs_mean)

    # Identify pairs sharing 2-of-3 in-place letters for comparison
    inplace_pairs = []
    for i in range(len(strong_roots)):
        r1 = strong_roots[i]
        c1a, c2a, c3a = r1.split(".")
        idx1 = root_to_idx[r1]
        for j in range(i + 1, min(len(strong_roots), i + 200)):  # sample pool
            r2 = strong_roots[j]
            c1b, c2b, c3b = r2.split(".")
            matches = (c1a == c1b) + (c2a == c2b) + (c3a == c3b)
            if matches == 2:
                idx2 = root_to_idx[r2]
                inplace_pairs.append((idx1, idx2))

    inplace_sims = [float(np.dot(vectors[i1], vectors[i2])) for i1, i2 in inplace_pairs]
    inplace_mean = float(np.mean(inplace_sims)) if inplace_pairs else 0.0

    # Class-matched OCP control pool
    class_to_roots = defaultdict(list)
    for r in strong_roots:
        sig = get_root_class_signature(r.split("."))
        class_to_roots[sig].append(root_to_idx[r])

    # Chunked fast permutation null (keeps peak RAM < 150 MB)
    rng = np.random.default_rng(seed)
    strong_arr = np.array(strong_indices, dtype=np.int32)
    K_sample = min(N_pairs, 1000)

    rand_means = []
    chunk_size = 200
    for _ in range(n_perms // chunk_size):
        idx1_mat = rng.choice(strong_arr, size=(chunk_size, K_sample))
        idx2_mat = rng.choice(strong_arr, size=(chunk_size, K_sample))
        v1_chunk = vectors[idx1_mat]
        v2_chunk = vectors[idx2_mat]
        chunk_means = np.mean(np.sum(v1_chunk * v2_chunk, axis=2), axis=1)
        rand_means.extend(chunk_means)
    rand_means = np.array(rand_means, dtype=np.float32)

    # 2. OCP-matched pairs null
    # Sample OCP-matched pairs in chunks
    ocp_means = []
    sig_list = list(class_to_roots.keys())
    sig_cands = [np.array(class_to_roots[s], dtype=np.int32) for s in sig_list]
    sig_lens = [len(c) for c in sig_cands]
    valid_sig_indices = [i for i, l in enumerate(sig_lens) if l >= 2]

    for _ in range(n_perms // chunk_size):
        # sample signatures for this chunk
        c_sigs = rng.choice(valid_sig_indices, size=(chunk_size, K_sample))
        # for each, pick 2 distinct roots
        ocp_chunk_sims = np.zeros((chunk_size, K_sample), dtype=np.float32)
        for b_idx in range(chunk_size):
            s1_idx = []
            s2_idx = []
            for s_idx in c_sigs[b_idx]:
                cands = sig_cands[s_idx]
                pair = rng.choice(cands, size=2, replace=False)
                s1_idx.append(pair[0])
                s2_idx.append(pair[1])
            v1_ocp = vectors[s1_idx]
            v2_ocp = vectors[s2_idx]
            ocp_chunk_sims[b_idx] = np.sum(v1_ocp * v2_ocp, axis=1)
        ocp_means.extend(np.mean(ocp_chunk_sims, axis=1))
    ocp_means = np.array(ocp_means, dtype=np.float32)

    rand_mean = float(np.mean(rand_means))
    rand_std = float(np.std(rand_means))
    rand_diff = obs_mean - rand_mean
    rand_p = float(np.mean(np.abs(rand_means - rand_mean) >= np.abs(rand_diff)))
    rand_d = rand_diff / rand_std if rand_std > 0 else 0.0

    ocp_mean = float(np.mean(ocp_means))
    ocp_std = float(np.std(ocp_means))
    ocp_diff = obs_mean - ocp_mean
    ocp_p = float(np.mean(np.abs(ocp_means - ocp_mean) >= np.abs(ocp_diff)))
    ocp_d = ocp_diff / ocp_std if ocp_std > 0 else 0.0

    return {
        "n_families": len(multi_families),
        "n_pairs": N_pairs,
        "observed_mean_sim": obs_mean,
        "observed_std_sim": obs_std,
        "ocp_null_mean": ocp_mean,
        "ocp_null_std": ocp_std,
        "ocp_effect_d": ocp_d,
        "ocp_p_value": ocp_p,
        "rand_null_mean": rand_mean,
        "rand_null_std": rand_std,
        "rand_effect_d": rand_d,
        "rand_p_value": rand_p,
        "inplace_2of3_mean": inplace_mean,
        "top_10_families": family_stats[:10],
    }


def run_h3_nuclei_test(
    roots: List[str],
    vectors: np.ndarray,
    tag_data: Dict[str, dict],
    n_perms: int = 10000,
    seed: int = 42,
) -> dict:
    """Test Hypothesis H3: Two-letter nuclei (C1-C2 vs C2-C3 vs C1-C3)."""
    logger.info("Running H3 Nuclei Test...")
    root_to_idx = {r: i for i, r in enumerate(roots)}

    strong_roots = [
        r for r in roots
        if tag_data.get(r, {}).get("is_strong") and len(r.split(".")) == 3
    ]
    strong_indices = [root_to_idx[r] for r in strong_roots]

    nuclei_types = ["C1_C2", "C2_C3", "C1_C3"]
    nuclei_results = {}

    for n_type in nuclei_types:
        groups = defaultdict(list)
        for r in strong_roots:
            c1, c2, c3 = r.split(".")
            if n_type == "C1_C2":
                key = (c1, c2)
            elif n_type == "C2_C3":
                key = (c2, c3)
            else:
                key = (c1, c3)
            groups[key].append(r)

        multi_groups = {k: v for k, v in groups.items() if len(v) >= 2}

        pair_indices = []
        group_stats = []
        for key, mems in sorted(multi_groups.items()):
            pair_sims = []
            for i in range(len(mems)):
                for j in range(i + 1, len(mems)):
                    i1 = root_to_idx[mems[i]]
                    i2 = root_to_idx[mems[j]]
                    pair_indices.append((i1, i2))
                    pair_sims.append(float(np.dot(vectors[i1], vectors[i2])))

            group_stats.append({
                "nucleus": "-".join(key),
                "roots": mems,
                "count": len(mems),
                "mean_sim": float(np.mean(pair_sims)),
                "glosses": {m: tag_data.get(m, {}).get("glosses", [])[:3] for m in mems},
            })

        group_stats.sort(key=lambda x: x["mean_sim"], reverse=True)

        sims = np.array([np.dot(vectors[i1], vectors[i2]) for i1, i2 in pair_indices], dtype=np.float32)
        obs_mean = float(np.mean(sims))
        obs_std = float(np.std(sims))
        N_pairs = len(pair_indices)

        # Null permutations (chunked fast random sampling, RAM < 150 MB)
        rng_h3 = np.random.default_rng(seed + len(n_type))
        strong_arr = np.array(strong_indices, dtype=np.int32)
        K_sample = min(N_pairs, 1000)
        rand_means = []
        chunk_size = 200
        for _ in range(n_perms // chunk_size):
            idx1_mat = rng_h3.choice(strong_arr, size=(chunk_size, K_sample))
            idx2_mat = rng_h3.choice(strong_arr, size=(chunk_size, K_sample))
            v1_chunk = vectors[idx1_mat]
            v2_chunk = vectors[idx2_mat]
            rand_means.extend(np.mean(np.sum(v1_chunk * v2_chunk, axis=2), axis=1))
        rand_means = np.array(rand_means, dtype=np.float32)

        rand_mean = float(np.mean(rand_means))
        rand_std = float(np.std(rand_means))
        diff = obs_mean - rand_mean
        p_val = float(np.mean(np.abs(rand_means - rand_mean) >= np.abs(diff)))
        d_val = diff / rand_std if rand_std > 0 else 0.0

        nuclei_results[n_type] = {
            "n_nuclei": len(multi_groups),
            "n_pairs": N_pairs,
            "observed_mean_sim": obs_mean,
            "observed_std_sim": obs_std,
            "null_mean": rand_mean,
            "null_std": rand_std,
            "effect_d": d_val,
            "p_value": p_val,
            "top_10_nuclei": group_stats[:10],
        }
        logger.info(
            "[%s] N_nuclei=%d, N_pairs=%d | Obs: %.5f vs Null: %.5f (d=%.2f, p=%.4f)",
            n_type, len(multi_groups), N_pairs, obs_mean, rand_mean, d_val, p_val
        )

    return nuclei_results


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "data"
    results_dir = base_dir / "results"
    meaning_dir = data_dir / "meaning"

    tag_file = meaning_dir / "root_gloss_tags.json"
    w2v_file = meaning_dir / "root_vectors_w2v.npz"
    learned_file = meaning_dir / "root_vectors_learned.npz"

    with open(tag_file, "r", encoding="utf-8") as f:
        tag_data = json.load(f)

    # Word2Vec evaluations
    w2v_data = np.load(w2v_file, allow_pickle=True)
    w2v_roots = list(w2v_data["roots"])
    w2v_vecs = w2v_data["vectors"]

    h2_w2v = run_h2_permutations_test(w2v_roots, w2v_vecs, tag_data, n_perms=10000)
    h3_w2v = run_h3_nuclei_test(w2v_roots, w2v_vecs, tag_data, n_perms=10000)

    # Learned LM evaluations
    h2_learned = None
    h3_learned = None
    if learned_file.exists():
        learned_data = np.load(learned_file, allow_pickle=True)
        learned_roots = list(learned_data["roots"])
        learned_vecs = learned_data["vectors"]
        h2_learned = run_h2_permutations_test(learned_roots, learned_vecs, tag_data, n_perms=10000)
        h3_learned = run_h3_nuclei_test(learned_roots, learned_vecs, tag_data, n_perms=10000)

    out_summary = {
        "h2_permutations_w2v": h2_w2v,
        "h3_nuclei_w2v": h3_w2v,
        "h2_permutations_learned": h2_learned,
        "h3_nuclei_learned": h3_learned,
    }

    out_path = results_dir / "h2_h3_submorphemes.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_summary, f, ensure_ascii=False, indent=2)

    logger.info("Task 05-T3 complete! Results saved to %s", out_path)


if __name__ == "__main__":
    main()

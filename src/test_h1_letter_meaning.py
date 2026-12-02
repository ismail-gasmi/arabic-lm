"""Statistical tests for Hypothesis H1: Arabic Letter Meaning (Task 05-T2).

Tests whether Arabic root letters carry semantic meaning above phonological
co-occurrence baselines (OCP-matched controls) using:
1. Static Word2Vec pooled root embeddings (100d).
2. Learned neural root embeddings from Task 03/04 LM (128d).
3. Dictionary gloss tag enrichment tests (Fisher exact / permutation).
4. Pre-registered classical minimal pairs analysis.
"""

import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Greenberg (1950) / Frisch et al. (2004) consonant articulatory classes
CONSONANT_CLASSES = {
    # Labials
    "ب": "LABIAL", "ف": "LABIAL", "م": "LABIAL",
    # Coronal stops
    "ت": "CORONAL_STOP", "د": "CORONAL_STOP", "ط": "CORONAL_STOP",
    # Coronal fricatives
    "ث": "CORONAL_FRIC", "ذ": "CORONAL_FRIC", "ظ": "CORONAL_FRIC",
    "س": "CORONAL_FRIC", "ز": "CORONAL_FRIC", "ص": "CORONAL_FRIC",
    # Dorsals (velar/uvular)
    "ك": "DORSAL", "ق": "DORSAL", "غ": "DORSAL", "خ": "DORSAL",
    # Gutturals / Pharyngeals / Laryngeals
    "ء": "GUTTURAL", "ه": "GUTTURAL", "هـ": "GUTTURAL", "ع": "GUTTURAL", "ح": "GUTTURAL",
    # Sonorants / Liquids
    "ل": "SONORANT", "ن": "SONORANT", "ر": "SONORANT",
    # Weak / Glides
    "#": "WEAK", "و": "WEAK", "ي": "WEAK", "ا": "WEAK", "ى": "WEAK", "ئ": "WEAK", "ؤ": "WEAK",
}

# Pre-registered targets and tags
TARGET_LETTERS = {
    "ق": {"tag": "FORCE_HARD", "cohort": ["ك", "غ", "خ"]},
    "خ": {"tag": "SOFT_POROUS", "cohort": ["ق", "ك", "غ"]},
    "ح": {"tag": "HEAT_VITALITY", "cohort": ["ع", "ء", "ه", "خ", "غ"]},
    "EMPHATICS": {"letters": ["ص", "ض", "ط", "ظ"], "tag": "HEAVY_ENCLOSED", "cohort": ["س", "د", "ت", "ذ"]},
}

MINIMAL_PAIRS = [
    ("خ.ض.م", "ق.ض.م", "خ vs ق (soft chew vs hard crunch)"),
    ("ف.ص.م", "ق.ص.م", "ف vs ق (crack vs violently shatter)"),
    ("ن.ض.ح", "ن.ض.خ", "ح vs خ (mild seepage vs violent gush)"),
    ("خ.ر.ق", "ح.ر.ق", "خ vs ح (rupture/tear soft cloth vs burn with fire)"),
    ("ح.م.#", "ه.م.#", "ح vs ه (heat/fever/protect vs flow softly)"),
    ("س.د.د", "ص.د.د", "س vs ص (block ordinary vs repel with resistance)"),
    ("ت.ف.ر", "ط.ف.ر", "ت vs ط (leap lightly vs spring violently)"),
]


def fast_mean_pairwise_similarity(vectors: np.ndarray) -> float:
    """Compute mean pairwise cosine similarity of unit-norm vectors in O(K*d) time."""
    K = len(vectors)
    if K < 2:
        return 0.0
    s = np.sum(vectors, axis=0)
    norm_s_sq = float(np.sum(s ** 2))
    return (norm_s_sq - K) / (K * (K - 1))


def get_root_context(radicals: List[str], target_pos: Optional[int]) -> Tuple[str, ...]:
    """Get articulatory class context of the other consonants in the root."""
    if len(radicals) != 3:
        return ("NON_TRILATERAL",)
    classes = [CONSONANT_CLASSES.get(c, "OTHER") for c in radicals]
    if target_pos == 1:
        return (classes[1], classes[2])
    elif target_pos == 2:
        return (classes[0], classes[2])
    elif target_pos == 3:
        return (classes[0], classes[1])
    else:
        # Anywhere: sorted context
        return tuple(sorted(classes))


def run_embedding_tests(
    roots: List[str],
    vectors: np.ndarray,
    tag_data: Dict[str, dict],
    n_perms: int = 10000,
    seed: int = 42,
) -> List[dict]:
    """Run within-letter similarity tests vs OCP-matched and unconstrained nulls."""
    rng = np.random.default_rng(seed)
    root_to_idx = {r: i for i, r in enumerate(roots)}

    # Index triliteral roots and their contexts
    triliteral_roots = []
    root_radicals = {}
    for r in roots:
        rec = tag_data.get(r, {})
        rads = rec.get("radicals", r.split("."))
        if len(rads) == 3:
            triliteral_roots.append(r)
            root_radicals[r] = rads

    logger.info("Evaluating %d triliteral roots with embeddings...", len(triliteral_roots))

    results = []

    # Test conditions: (target_key, position, pos_name)
    conditions = []
    for t_key in ["ق", "خ", "ح", "EMPHATICS"]:
        for pos in [None, 1, 2, 3]:
            pos_name = "any" if pos is None else f"C{pos}"
            conditions.append((t_key, pos, pos_name))

    for t_key, pos, pos_name in conditions:
        if t_key == "EMPHATICS":
            target_set = set(TARGET_LETTERS["EMPHATICS"]["letters"])
        else:
            target_set = {t_key}

        # Filter target roots
        target_root_indices = []
        for r in triliteral_roots:
            rads = root_radicals[r]
            matched = False
            if pos is None:
                matched = any(c in target_set for c in rads)
            elif 1 <= pos <= 3:
                matched = (rads[pos - 1] in target_set)

            if matched:
                target_root_indices.append(root_to_idx[r])

        K = len(target_root_indices)
        if K < 10:
            logger.warning("Too few roots (%d) for %s at %s, skipping", K, t_key, pos_name)
            continue

        target_vecs = vectors[target_root_indices]
        obs_sim = fast_mean_pairwise_similarity(target_vecs)

        # Build context groups for OCP matching
        # Candidate control pool: triliterals NOT containing the target letter(s)
        control_pool = []
        context_to_candidates: Dict[Tuple[str, ...], List[int]] = defaultdict(list)

        for r in triliteral_roots:
            idx = root_to_idx[r]
            rads = root_radicals[r]
            has_target = any(c in target_set for c in rads) if pos is None else (rads[pos - 1] in target_set)
            if not has_target:
                control_pool.append(idx)
                ctx = get_root_context(rads, pos)
                context_to_candidates[ctx].append(idx)

        # Contexts of the target set
        target_contexts = [get_root_context(root_radicals[roots[idx]], pos) for idx in target_root_indices]
        target_cand_lists = []
        for ctx in target_contexts:
            cands = context_to_candidates.get(ctx)
            if cands:
                target_cand_lists.append(cands)
            else:
                target_cand_lists.append(control_pool)

        # 1. OCP-matched permutations
        ocp_null_sims = np.zeros(n_perms, dtype=np.float32)
        # 2. Unconstrained random null
        unconstrained_null_sims = np.zeros(n_perms, dtype=np.float32)

        py_rand = random.Random(seed)
        all_tril_list = [root_to_idx[r] for r in triliteral_roots]

        for b in range(n_perms):
            # OCP-matched sampling: sample 1 control root per target root matching context
            ocp_sample = [py_rand.choice(cl) for cl in target_cand_lists]
            ocp_vecs = vectors[ocp_sample]
            ocp_null_sims[b] = fast_mean_pairwise_similarity(ocp_vecs)

            # Unconstrained random sampling
            rand_sample = py_rand.sample(all_tril_list, K)
            rand_vecs = vectors[rand_sample]
            unconstrained_null_sims[b] = fast_mean_pairwise_similarity(rand_vecs)

        # Compute statistics for OCP-null
        ocp_mean = float(np.mean(ocp_null_sims))
        ocp_std = float(np.std(ocp_null_sims))
        ocp_diff = obs_sim - ocp_mean
        ocp_p = float(np.mean(np.abs(ocp_null_sims - ocp_mean) >= np.abs(ocp_diff)))
        ocp_d = ocp_diff / ocp_std if ocp_std > 0 else 0.0

        # Compute statistics for Unconstrained null
        rand_mean = float(np.mean(unconstrained_null_sims))
        rand_std = float(np.std(unconstrained_null_sims))
        rand_diff = obs_sim - rand_mean
        rand_p = float(np.mean(np.abs(unconstrained_null_sims - rand_mean) >= np.abs(rand_diff)))
        rand_d = rand_diff / rand_std if rand_std > 0 else 0.0

        res_entry = {
            "target": t_key,
            "position": pos_name,
            "count": K,
            "observed_sim": float(obs_sim),
            "ocp_null_mean": ocp_mean,
            "ocp_null_std": ocp_std,
            "ocp_effect_d": float(ocp_d),
            "ocp_p_value": float(ocp_p),
            "rand_null_mean": rand_mean,
            "rand_null_std": rand_std,
            "rand_effect_d": float(rand_d),
            "rand_p_value": float(rand_p),
        }
        results.append(res_entry)
        logger.info(
            "[%s @ %s, N=%d] Obs: %.5f | OCP Null: %.5f (d=%.2f, p=%.4f)",
            t_key, pos_name, K, obs_sim, ocp_mean, ocp_d, ocp_p
        )

    # Apply Holm-Bonferroni correction across the tested conditions
    results.sort(key=lambda x: x["ocp_p_value"])
    m = len(results)
    for rank, item in enumerate(results, start=1):
        corrected_p = min(1.0, item["ocp_p_value"] * (m - rank + 1))
        item["ocp_p_holm"] = float(corrected_p)

    return results


def run_tag_enrichment_tests(tag_data: Dict[str, dict]) -> List[dict]:
    """Test whether target letters are significantly enriched for pre-registered semantic tags."""
    logger.info("Running dictionary gloss tag enrichment tests...")
    triliteral_roots = [r for r, rec in tag_data.items() if rec.get("is_trilateral")]

    results = []
    for t_key, meta in TARGET_LETTERS.items():
        tag = meta["tag"]
        cohort = meta["cohort"]
        if t_key == "EMPHATICS":
            target_chars = set(meta["letters"])
        else:
            target_chars = {t_key}

        cohort_chars = set(cohort)

        # Group roots into target, cohort, and other
        target_roots = []
        cohort_roots = []
        other_roots = []

        for r in triliteral_roots:
            rads = tag_data[r]["radicals"]
            has_target = any(c in target_chars for c in rads)
            has_cohort = any(c in cohort_chars for c in rads)

            if has_target:
                target_roots.append(r)
            elif has_cohort:
                cohort_roots.append(r)
            else:
                other_roots.append(r)

        # 2x2 table vs Homorganic Cohort
        a = sum(1 for r in target_roots if tag in tag_data[r]["tags"])
        b = len(target_roots) - a
        c = sum(1 for r in cohort_roots if tag in tag_data[r]["tags"])
        d = len(cohort_roots) - c

        # 2x2 table vs All Other Roots
        c_all = sum(1 for r in (cohort_roots + other_roots) if tag in tag_data[r]["tags"])
        d_all = len(cohort_roots + other_roots) - c_all

        odds_ratio_cohort, p_cohort = stats.fisher_exact([[a, b], [c, d]])
        odds_ratio_all, p_all = stats.fisher_exact([[a, b], [c_all, d_all]])

        target_pct = (a / len(target_roots)) * 100 if target_roots else 0.0
        cohort_pct = (c / len(cohort_roots)) * 100 if cohort_roots else 0.0
        all_pct = (c_all / (len(cohort_roots) + len(other_roots))) * 100

        entry = {
            "target": t_key,
            "tag": tag,
            "target_count": len(target_roots),
            "target_with_tag": a,
            "target_pct": float(target_pct),
            "cohort": cohort,
            "cohort_count": len(cohort_roots),
            "cohort_with_tag": c,
            "cohort_pct": float(cohort_pct),
            "or_vs_cohort": float(odds_ratio_cohort),
            "p_vs_cohort": float(p_cohort),
            "all_control_count": len(cohort_roots) + len(other_roots),
            "all_control_with_tag": c_all,
            "all_control_pct": float(all_pct),
            "or_vs_all": float(odds_ratio_all),
            "p_vs_all": float(p_all),
        }
        results.append(entry)
        logger.info(
            "Tag %s for %s: Target %.1f%% (%d/%d) vs Cohort %.1f%% (%d/%d) | OR=%.2f, p=%.4f",
            tag, t_key, target_pct, a, len(target_roots), cohort_pct, c, len(cohort_roots),
            odds_ratio_cohort, p_cohort
        )

    # Holm-Bonferroni correction
    results.sort(key=lambda x: x["p_vs_cohort"])
    m = len(results)
    for rank, item in enumerate(results, start=1):
        item["p_cohort_holm"] = float(min(1.0, item["p_vs_cohort"] * (m - rank + 1)))

    return results


def evaluate_minimal_pairs(
    w2v_roots: List[str],
    w2v_vectors: np.ndarray,
    tag_data: Dict[str, dict],
) -> List[dict]:
    """Evaluate pre-registered minimal pairs in Word2Vec embedding space."""
    root_to_idx = {r: i for i, r in enumerate(w2v_roots)}
    results = []

    # Compute global mean similarity of random root pairs for reference
    n_roots = len(w2v_roots)
    rng = np.random.default_rng(42)
    idx_a = rng.choice(n_roots, size=5000)
    idx_b = rng.choice(n_roots, size=5000)
    ref_sims = [float(np.dot(w2v_vectors[ia], w2v_vectors[ib])) for ia, ib in zip(idx_a, idx_b) if ia != ib]
    baseline_sim = float(np.mean(ref_sims))

    for r1, r2, desc in MINIMAL_PAIRS:
        has_r1 = r1 in root_to_idx
        has_r2 = r2 in root_to_idx

        if has_r1 and has_r2:
            v1 = w2v_vectors[root_to_idx[r1]]
            v2 = w2v_vectors[root_to_idx[r2]]
            sim = float(np.dot(v1, v2))
            dist = float(np.linalg.norm(v1 - v2))
        else:
            sim = None
            dist = None

        g1 = tag_data.get(r1, {}).get("glosses", [])
        g2 = tag_data.get(r2, {}).get("glosses", [])
        t1 = tag_data.get(r1, {}).get("tags", [])
        t2 = tag_data.get(r2, {}).get("tags", [])

        results.append({
            "pair": f"{r1} / {r2}",
            "description": desc,
            "root1": r1,
            "root2": r2,
            "cosine_similarity": sim,
            "euclidean_distance": dist,
            "baseline_sim": baseline_sim,
            "delta_over_baseline": (sim - baseline_sim) if sim is not None else None,
            "gloss1": g1[:3],
            "gloss2": g2[:3],
            "tags1": t1,
            "tags2": t2,
        })
    return results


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

    # 1. Tag enrichment tests
    tag_results = run_tag_enrichment_tests(tag_data)

    # 2. Embedding tests on Word2Vec
    w2v_data = np.load(w2v_file, allow_pickle=True)
    w2v_roots = list(w2v_data["roots"])
    w2v_vecs = w2v_data["vectors"]
    logger.info("Running Word2Vec embedding tests (10,000 permutations)...")
    w2v_results = run_embedding_tests(w2v_roots, w2v_vecs, tag_data, n_perms=10000)

    # 3. Embedding tests on Learned LM
    learned_results = []
    if learned_file.exists():
        learned_data = np.load(learned_file, allow_pickle=True)
        learned_roots = list(learned_data["roots"])
        learned_vecs = learned_data["vectors"]
        logger.info("Running Learned LM embedding tests (10,000 permutations)...")
        learned_results = run_embedding_tests(learned_roots, learned_vecs, tag_data, n_perms=10000)

    # 4. Minimal pairs analysis
    min_pairs_results = evaluate_minimal_pairs(w2v_roots, w2v_vecs, tag_data)

    # Save summary
    out_summary = {
        "tag_enrichment": tag_results,
        "w2v_embedding_tests": w2v_results,
        "learned_embedding_tests": learned_results,
        "minimal_pairs": min_pairs_results,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "h1_letter_meaning.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_summary, f, ensure_ascii=False, indent=2)

    logger.info("Task 05-T2 evaluation complete! Summary saved to %s", out_path)


if __name__ == "__main__":
    main()

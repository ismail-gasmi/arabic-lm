"""Task 06-T1: Robustness Stress-Testing of Arabic Letter Meaning Signals (خ and ق).

Stress tests:
1. Leave-one-family-out (LOFO): Drop top 10 most frequent roots and derivatives.
2. Frequency-controlled OCP null: Match both articulatory class and frequency bins.
3. Second embedding seed & window size: Train w2v with seed=123, window=10.
4. Loanwords & onomatopoeia filter: Exclude sound-imitative and loan roots.
5. All 28 letters exploratory sweep with Holm-Bonferroni correction.
"""

import json
import logging
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CLEAN_DIR = DATA_DIR / "clean"
SPLITS_DIR = DATA_DIR / "splits"
MEANING_DIR = DATA_DIR / "meaning"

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

ALL_28_LETTERS = [
    "ء", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر", "ز", "س", "ش",
    "ص", "ض", "ط", "ظ", "ع", "غ", "ف", "ق", "ك", "ل", "م", "ن", "ه", "و", "ي"
]

# Known sound-imitative / onomatopoeic and loanword roots to test filtering
ONOMATOPOEIC_AND_LOAN_ROOTS = {
    # Sound imitative / reduplicated
    "خ.ش.ش", "خ.ر.ر", "خ.ر.خ.ر", "خ.ف.خ.ف", "خ.ض.خ.ض", "خ.ل.خ.ل",
    "ق.ه.ق.ه", "ق.ع.ق.ع", "ق.ر.ق.ر", "ق.ط.ق.ط", "ق.ن.ق.ن", "ق.ص.ق.ص", "ق.ش.ق.ش", "ق.ل.ق.ل",
    "ط.ن.ن", "ص.ر.ص.ر", "ط.ق.ط.ق", "ب.ق.ب.ق", "غ.ر.غ.ر", "و.س.و.س", "ز.م.ز.م", "ه.م.ه.م",
    # Classical/Modern loanwords
    "ف.ل.س.ف", "ب.ن.ك", "ر.ا.د.ي", "م.غ.ن.ط", "س.ك.ر.ت.ر", "د.ك.ت.ر", "ج.غ.ر.ف", "ت.ل.ف.ز",
    "ب.ر.م.ج", "ق.ن.ب.ل", "ب.و.ل.ي.س", "ط.م.ا.ط.م", "ب.ط.ا.ط.ا", "س.ي.ن.م.ا", "ق.ن.ط.ر"
}


def fast_mean_pairwise_similarity(vectors: np.ndarray) -> float:
    """Compute mean pairwise cosine similarity in O(K*d) time."""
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
        return tuple(sorted(classes))


def get_freq_bin(count: int) -> int:
    """Log10 frequency bin: 0 (<10), 1 (10-100), 2 (100-1k), 3 (1k-10k), 4 (10k-100k), 5 (>100k)."""
    if count <= 0:
        return 0
    return min(5, int(np.log10(count)))


def run_single_permutation_test(
    target_indices: List[int],
    vectors: np.ndarray,
    candidate_lists: List[List[int]],
    n_perms: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float, float, float]:
    """Runs permutation test given target indices and per-item candidate control lists."""
    target_vecs = vectors[target_indices]
    obs_sim = fast_mean_pairwise_similarity(target_vecs)

    py_rand = random.Random(seed)
    null_sims = np.zeros(n_perms, dtype=np.float32)

    for b in range(n_perms):
        sample = [py_rand.choice(cl) for cl in candidate_lists]
        sample_vecs = vectors[sample]
        null_sims[b] = fast_mean_pairwise_similarity(sample_vecs)

    null_mean = float(np.mean(null_sims))
    null_std = float(np.std(null_sims))
    diff = obs_sim - null_mean
    p_val = float(np.mean(np.abs(null_sims - null_mean) >= np.abs(diff)))
    effect_d = diff / null_std if null_std > 0 else 0.0

    return obs_sim, null_mean, null_std, effect_d, p_val


def fisher_exact_test(a: int, b: int, c: int, d: int) -> Tuple[float, float]:
    """Fisher exact test on [[a, b], [c, d]]."""
    table = [[a, b], [c, d]]
    res = stats.fisher_exact(table)
    return float(res.statistic), float(res.pvalue)


def load_data():
    with open(MEANING_DIR / "root_gloss_tags.json", "r", encoding="utf-8") as f:
        tag_data = json.load(f)
    w2v_data = np.load(MEANING_DIR / "root_vectors_w2v.npz", allow_pickle=True)
    w2v_roots = list(w2v_data["roots"])
    w2v_vectors = w2v_data["vectors"]
    return tag_data, w2v_roots, w2v_vectors


def run_lofo_test(tag_data, roots, vectors):
    """1. Leave-one-family-out: drop top 10 most frequent roots and re-test."""
    logger.info("--- Running Test 1: Leave-One-Family-Out (LOFO) ---")
    results = {}

    # Find top 10 roots for خ and ق
    kha_roots = sorted(
        [(r, tag_data.get(r, {}).get("corpus_count", 0)) for r in roots if "خ" in r.split(".")],
        key=lambda x: x[1], reverse=True
    )
    top10_kha = set(r for r, _ in kha_roots[:10])

    qaf_roots = sorted(
        [(r, tag_data.get(r, {}).get("corpus_count", 0)) for r in roots if "ق" in r.split(".")],
        key=lambda x: x[1], reverse=True
    )
    top10_qaf = set(r for r, _ in qaf_roots[:10])

    logger.info("Top 10 خ roots dropped: %s", sorted(top10_kha))
    logger.info("Top 10 ق roots dropped: %s", sorted(top10_qaf))

    # A. Test vector clustering without top 10 خ
    lofo_roots = [r for r in roots if r not in top10_kha]
    lofo_idx_map = {r: i for i, r in enumerate(roots) if r not in top10_kha}
    lofo_vecs = vectors[[lofo_idx_map[r] for r in lofo_roots]]
    lofo_root_to_idx = {r: i for i, r in enumerate(lofo_roots)}

    # Triliterals
    trils = [r for r in lofo_roots if len(r.split(".")) == 3]

    for pos, pos_name in [(None, "any"), (3, "C3")]:
        target_indices = []
        for r in trils:
            rads = r.split(".")
            if pos is None and "خ" in rads:
                target_indices.append(lofo_root_to_idx[r])
            elif pos is not None and rads[pos - 1] == "خ":
                target_indices.append(lofo_root_to_idx[r])

        control_pool = []
        ctx_map = defaultdict(list)
        for r in trils:
            rads = r.split(".")
            has_kha = ("خ" in rads) if pos is None else (rads[pos - 1] == "خ")
            if not has_kha:
                idx = lofo_root_to_idx[r]
                control_pool.append(idx)
                ctx_map[get_root_context(rads, pos)].append(idx)

        cand_lists = []
        for idx in target_indices:
            rads = lofo_roots[idx].split(".")
            ctx = get_root_context(rads, pos)
            cand_lists.append(ctx_map.get(ctx, control_pool))

        obs, null_m, null_s, d, p = run_single_permutation_test(target_indices, lofo_vecs, cand_lists)
        results[f"kha_vector_{pos_name}"] = {
            "obs": obs, "null_mean": null_m, "effect_d": d, "p_value": p,
            "survived": bool(d > 2.0 and p < 0.05), "n_roots": len(target_indices)
        }
        logger.info("LOFO خ (%s): Obs=%.4f, Null=%.4f, d=+%.2f, p=%.4f (Survived: %s)",
                    pos_name, obs, null_m, d, p, results[f"kha_vector_{pos_name}"]["survived"])

    # B. Test tag enrichment without top 10 roots
    for target, top_set, tag, cohort in [
        ("خ", top10_kha, "SOFT_POROUS", ["ق", "ك", "غ"]),
        ("ق", top10_qaf, "FORCE_HARD", ["ك", "غ", "خ"]),
    ]:
        valid_items = {r: d for r, d in tag_data.items() if r not in top_set}
        target_roots = [r for r, d in valid_items.items() if target in d.get("radicals", [])]
        cohort_roots = [r for r, d in valid_items.items() if any(c in d.get("radicals", []) for c in cohort) and target not in d.get("radicals", [])]

        a = sum(1 for r in target_roots if tag in valid_items[r].get("tags", []))
        b = len(target_roots) - a
        c = sum(1 for r in cohort_roots if tag in valid_items[r].get("tags", []))
        d_val = len(cohort_roots) - c

        odds_ratio, p_val = fisher_exact_test(a, b, c, d_val)
        survived = bool(odds_ratio > 1.2 and p_val < 0.05)
        results[f"{target}_tag_{tag}"] = {
            "target_pct": 100 * a / len(target_roots) if target_roots else 0,
            "cohort_pct": 100 * c / len(cohort_roots) if cohort_roots else 0,
            "odds_ratio": odds_ratio, "p_value": p_val, "survived": survived
        }
        logger.info("LOFO %s (%s): %.1f%% vs %.1f%% (OR=%.2f, p=%.4f, Survived: %s)",
                    target, tag, results[f"{target}_tag_{tag}"]["target_pct"],
                    results[f"{target}_tag_{tag}"]["cohort_pct"], odds_ratio, p_val, survived)

    return results


def run_frequency_controlled_null(tag_data, roots, vectors):
    """2. Match roots on corpus frequency as well as OCP class in the null."""
    logger.info("--- Running Test 2: Frequency-Controlled OCP Null ---")
    results = {}
    root_to_idx = {r: i for i, r in enumerate(roots)}
    trils = [r for r in roots if len(r.split(".")) == 3]

    for target_letter, pos, pos_name in [("خ", None, "any"), ("خ", 3, "C3"), ("ق", None, "any")]:
        target_indices = []
        for r in trils:
            rads = r.split(".")
            has_target = (target_letter in rads) if pos is None else (rads[pos - 1] == target_letter)
            if has_target:
                target_indices.append(root_to_idx[r])

        # Candidate mapping: (OCP_context, freq_bin) -> list of control indices
        joint_map = defaultdict(list)
        ocp_only_map = defaultdict(list)
        control_pool = []

        for r in trils:
            rads = r.split(".")
            has_target = (target_letter in rads) if pos is None else (rads[pos - 1] == target_letter)
            if not has_target:
                idx = root_to_idx[r]
                control_pool.append(idx)
                ctx = get_root_context(rads, pos)
                f_bin = get_freq_bin(tag_data.get(r, {}).get("corpus_count", 0))
                joint_map[(ctx, f_bin)].append(idx)
                ocp_only_map[ctx].append(idx)

        cand_lists = []
        for idx in target_indices:
            r = roots[idx]
            rads = r.split(".")
            ctx = get_root_context(rads, pos)
            f_bin = get_freq_bin(tag_data.get(r, {}).get("corpus_count", 0))

            # Try exact joint match
            cands = joint_map.get((ctx, f_bin))
            if not cands:
                # Try neighboring frequency bins
                for delta in [-1, 1, -2, 2]:
                    cands = joint_map.get((ctx, f_bin + delta))
                    if cands:
                        break
            if not cands:
                cands = ocp_only_map.get(ctx, control_pool)

            cand_lists.append(cands)

        obs, null_m, null_s, d, p = run_single_permutation_test(target_indices, vectors, cand_lists)
        survived = bool(d > 2.0 and p < 0.05) if target_letter == "خ" else bool(p > 0.05)
        results[f"{target_letter}_{pos_name}_freq_controlled"] = {
            "obs": obs, "null_mean": null_m, "effect_d": d, "p_value": p, "survived": survived
        }
        logger.info("Freq-OCP Null %s (%s): Obs=%.4f, Null=%.4f, d=+%.2f, p=%.4f (Survived: %s)",
                    target_letter, pos_name, obs, null_m, d, p, survived)

    return results


def run_second_w2v_model(tag_data, orig_roots, orig_vectors):
    """3. Train second Word2Vec model (seed=123, window=10) and re-test."""
    logger.info("--- Running Test 3: Second Embedding Model (seed=123, window=10) ---")
    results = {}
    new_vectors_path = MEANING_DIR / "root_vectors_w2v_w10_seed123.npz"

    if not new_vectors_path.exists():
        import gensim
        from gensim.models import Word2Vec
        from camel_tools.morphology.database import MorphologyDB
        from camel_tools.morphology.analyzer import Analyzer

        train_file = SPLITS_DIR / "train_wiki.txt"
        logger.info("Training Word2Vec (100d, window=10, seed=123, 5 epochs) on %s...", train_file)
        t0 = time.time()

        class LineSentenceIterator:
            def __init__(self, filepath):
                self.filepath = filepath
            def __iter__(self):
                with open(self.filepath, "r", encoding="utf-8") as f:
                    for line in f:
                        tokens = line.strip().split()
                        if tokens:
                            yield tokens

        sentences = LineSentenceIterator(train_file)
        model = Word2Vec(
            sentences=sentences,
            vector_size=100,
            window=10,
            min_count=5,
            workers=4,
            seed=123,
            epochs=5,
        )
        logger.info("Trained second Word2Vec in %.1fs.", time.time() - t0)

        # Disambiguate and pool words into roots
        logger.info("Loading CAMeL morphological analyzer for root pooling...")
        db = MorphologyDB.builtin_db()
        analyzer = Analyzer(db)

        root_word_vecs = defaultdict(list)
        for word in model.wv.index_to_key:
            analyses = analyzer.analyze(word)
            if not analyses:
                continue
            r_str = analyses[0].get("root")
            if r_str:
                norm_root = ".".join(list(r_str))
                root_word_vecs[norm_root].append(model.wv[word])

        new_roots = []
        new_vecs = []
        for r, vec_list in root_word_vecs.items():
            if len(vec_list) >= 1:
                mean_v = np.mean(vec_list, axis=0)
                norm = np.linalg.norm(mean_v)
                if norm > 1e-8:
                    new_roots.append(r)
                    new_vecs.append(mean_v / norm)

        new_roots = np.array(new_roots)
        new_vecs = np.array(new_vecs, dtype=np.float32)
        np.savez_compressed(new_vectors_path, roots=new_roots, vectors=new_vecs)
        logger.info("Saved %d pooled root vectors to %s", len(new_roots), new_vectors_path)
    else:
        logger.info("Loading existing second Word2Vec model from %s", new_vectors_path)
        data = np.load(new_vectors_path, allow_pickle=True)
        new_roots = [r.replace("...", ".").replace("..", ".") for r in data["roots"]]
        new_vecs = data["vectors"]
        # Resave with cleaned root names
        np.savez_compressed(new_vectors_path, roots=np.array(new_roots, dtype=object), vectors=new_vecs)

    root_to_idx = {r: i for i, r in enumerate(new_roots)}
    trils = [r for r in new_roots if len(r.split(".")) == 3]

    for pos, pos_name in [(None, "any"), (3, "C3")]:
        target_indices = []
        for r in trils:
            rads = r.split(".")
            if pos is None and "خ" in rads:
                target_indices.append(root_to_idx[r])
            elif pos is not None and rads[pos - 1] == "خ":
                target_indices.append(root_to_idx[r])

        control_pool = []
        ctx_map = defaultdict(list)
        for r in trils:
            rads = r.split(".")
            has_kha = ("خ" in rads) if pos is None else (rads[pos - 1] == "خ")
            if not has_kha:
                idx = root_to_idx[r]
                control_pool.append(idx)
                ctx_map[get_root_context(rads, pos)].append(idx)

        cand_lists = [ctx_map.get(get_root_context(new_roots[idx].split("."), pos), control_pool) for idx in target_indices]
        obs, null_m, null_s, d, p = run_single_permutation_test(target_indices, new_vecs, cand_lists)
        survived = bool(d > 2.0 and p < 0.05)
        results[f"kha_w10_{pos_name}"] = {
            "obs": obs, "null_mean": null_m, "effect_d": d, "p_value": p, "survived": survived
        }
        logger.info("Window=10 Word2Vec خ (%s): Obs=%.4f, Null=%.4f, d=+%.2f, p=%.4f (Survived: %s)",
                    pos_name, obs, null_m, d, p, survived)

    # Minimal pairs
    min_pairs = [("خ.ض.م", "ق.ض.م"), ("ن.ض.ح", "ن.ض.خ")]
    for r1, r2 in min_pairs:
        if r1 in root_to_idx and r2 in root_to_idx:
            sim = float(np.dot(new_vecs[root_to_idx[r1]], new_vecs[root_to_idx[r2]]))
            results[f"pair_{r1}_{r2}"] = sim
            logger.info("Pair %s / %s in w10 model: Cosine Sim = %.4f", r1, r2, sim)

    return results


def run_loanwords_and_onomatopoeia_filter(tag_data, roots, vectors):
    """4. Exclude loanwords and sound-imitative/onomatopoeic roots."""
    logger.info("--- Running Test 4: Loanwords and Onomatopoeia Filter ---")
    results = {}

    def is_loan_or_onomatopoeia(r: str) -> bool:
        if r in ONOMATOPOEIC_AND_LOAN_ROOTS:
            return True
        rads = r.split(".")
        # Geminate reduplicated onomatopoeia
        if len(rads) == 3 and rads[1] == rads[2] and rads[0] in ["خ", "ق", "ط", "ص"]:
            # Onomatopoeic roots like خ.ش.ش, خ.ر.ر, ق.ر.ر, ط.ن.ن
            return True
        return False

    filtered_roots = [r for r in roots if not is_loan_or_onomatopoeia(r)]
    logger.info("Filtered out %d loan/onomatopoeic roots; %d remain.", len(roots) - len(filtered_roots), len(filtered_roots))

    filt_idx_map = {r: i for i, r in enumerate(roots) if not is_loan_or_onomatopoeia(r)}
    filt_vecs = vectors[[filt_idx_map[r] for r in filtered_roots]]
    filt_root_to_idx = {r: i for i, r in enumerate(filtered_roots)}
    trils = [r for r in filtered_roots if len(r.split(".")) == 3]

    for pos, pos_name in [(None, "any"), (3, "C3")]:
        target_indices = []
        for r in trils:
            rads = r.split(".")
            if pos is None and "خ" in rads:
                target_indices.append(filt_root_to_idx[r])
            elif pos is not None and rads[pos - 1] == "خ":
                target_indices.append(filt_root_to_idx[r])

        control_pool = []
        ctx_map = defaultdict(list)
        for r in trils:
            rads = r.split(".")
            has_kha = ("خ" in rads) if pos is None else (rads[pos - 1] == "خ")
            if not has_kha:
                idx = filt_root_to_idx[r]
                control_pool.append(idx)
                ctx_map[get_root_context(rads, pos)].append(idx)

        cand_lists = [ctx_map.get(get_root_context(filtered_roots[idx].split("."), pos), control_pool) for idx in target_indices]
        obs, null_m, null_s, d, p = run_single_permutation_test(target_indices, filt_vecs, cand_lists)
        survived = bool(d > 2.0 and p < 0.05)
        results[f"kha_filt_{pos_name}"] = {
            "obs": obs, "null_mean": null_m, "effect_d": d, "p_value": p, "survived": survived
        }
        logger.info("Clean/No-Onomatopoeia خ (%s): Obs=%.4f, Null=%.4f, d=+%.2f, p=%.4f (Survived: %s)",
                    pos_name, obs, null_m, d, p, survived)

    # Tag enrichment on filtered
    valid_items = {r: d for r, d in tag_data.items() if not is_loan_or_onomatopoeia(r)}
    for target, tag, cohort in [
        ("خ", "SOFT_POROUS", ["ق", "ك", "غ"]),
        ("ق", "FORCE_HARD", ["ك", "غ", "خ"]),
    ]:
        target_roots = [r for r, d in valid_items.items() if target in d.get("radicals", [])]
        cohort_roots = [r for r, d in valid_items.items() if any(c in d.get("radicals", []) for c in cohort) and target not in d.get("radicals", [])]
        a = sum(1 for r in target_roots if tag in valid_items[r].get("tags", []))
        b = len(target_roots) - a
        c = sum(1 for r in cohort_roots if tag in valid_items[r].get("tags", []))
        d_val = len(cohort_roots) - c
        odds_ratio, p_val = fisher_exact_test(a, b, c, d_val)
        survived = bool(odds_ratio > 1.2 and p_val < 0.05)
        results[f"{target}_tag_clean"] = {
            "target_pct": 100 * a / len(target_roots) if target_roots else 0,
            "cohort_pct": 100 * c / len(cohort_roots) if cohort_roots else 0,
            "odds_ratio": odds_ratio, "p_value": p_val, "survived": survived
        }
        logger.info("Clean %s (%s): %.1f%% vs %.1f%% (OR=%.2f, p=%.4f, Survived: %s)",
                    target, tag, results[f"{target}_tag_clean"]["target_pct"],
                    results[f"{target}_tag_clean"]["cohort_pct"], odds_ratio, p_val, survived)

    return results


def run_all_28_letters_sweep(tag_data, roots, vectors):
    """5. Exploratory sweep across all 28 letters with Holm-Bonferroni correction."""
    logger.info("--- Running Test 5: All 28 Letters Exploratory Sweep ---")
    root_to_idx = {r: i for i, r in enumerate(roots)}
    trils = [r for r in roots if len(r.split(".")) == 3]

    raw_results = []
    for letter in ALL_28_LETTERS:
        target_indices = [root_to_idx[r] for r in trils if letter in r.split(".")]
        if len(target_indices) < 15:
            continue

        control_pool = []
        ctx_map = defaultdict(list)
        for r in trils:
            rads = r.split(".")
            if letter not in rads:
                idx = root_to_idx[r]
                control_pool.append(idx)
                ctx_map[get_root_context(rads, None)].append(idx)

        cand_lists = [ctx_map.get(get_root_context(roots[idx].split("."), None), control_pool) for idx in target_indices]
        obs, null_m, null_s, d, p = run_single_permutation_test(target_indices, vectors, cand_lists)
        raw_results.append({
            "letter": letter, "n_roots": len(target_indices),
            "obs_sim": obs, "null_mean": null_m, "null_std": null_s,
            "effect_d": d, "p_value": p
        })

    # Apply Holm-Bonferroni correction across all 28 letters
    raw_results.sort(key=lambda x: x["p_value"])
    M = len(raw_results)
    for i, item in enumerate(raw_results):
        item["p_holm"] = min(1.0, item["p_value"] * (M - i))

    # Re-sort by effect size descending
    raw_results.sort(key=lambda x: x["effect_d"], reverse=True)
    logger.info("--- All 28 Letters Ranked by Effect Size d ---")
    for rank, item in enumerate(raw_results, 1):
        sig_str = "***" if item["p_holm"] < 0.001 else ("**" if item["p_holm"] < 0.01 else ("*" if item["p_holm"] < 0.05 else "n.s."))
        logger.info("Rank %2d: Letter %s (N=%3d) | Obs=%.4f, Null=%.4f | d=%+5.2f | p=%.4f (Holm: %.4f %s)",
                    rank, item["letter"], item["n_roots"], item["obs_sim"], item["null_mean"],
                    item["effect_d"], item["p_value"], item["p_holm"], sig_str)

    return raw_results


def main():
    tag_data, roots, vectors = load_data()

    lofo_res = run_lofo_test(tag_data, roots, vectors)
    freq_res = run_frequency_controlled_null(tag_data, roots, vectors)
    w10_res = run_second_w2v_model(tag_data, roots, vectors)
    loan_res = run_loanwords_and_onomatopoeia_filter(tag_data, roots, vectors)
    sweep_res = run_all_28_letters_sweep(tag_data, roots, vectors)

    output = {
        "lofo_test": lofo_res,
        "freq_controlled_null": freq_res,
        "second_w2v_window10": w10_res,
        "loan_and_onomatopoeia_filter": loan_res,
        "all_28_letters_sweep": sweep_res,
    }

    out_file = RESULTS_DIR / "letter_robustness_tests.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info("Saved all robustness results to %s", out_file)


if __name__ == "__main__":
    main()

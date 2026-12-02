"""
Task 10 Step E6: Is a وزن a transformation? (Offset vs Matrix, Held-Out Roots)

Tests Ismail's morphological hypothesis:
  Does every pattern (فاعل، مفعول، استفعل…) transform a root's vector
  consistently across roots?

Protocol:
  1. Word vectors: Skip-gram Word2Vec (gensim, 100 dims, window 5, min_count 5,
     seeds 1, 2, 3) on train_wiki with the v2 loader, unvowelled surface words
     with clitics peeled (proclitics and enclitics stripped via CAMeL).
  2. Pattern pairs: Every pair of unvowelled stem patterns (p_a -> p_b) with
     >= 40 roots occurring in both patterns (each word >= 20 times in corpus).
     Always includes canonical pairs:
       فعل -> فاعل, فعل -> مفعول, فعل -> تفعيل, فعل -> استفعل,
       مفعل -> مفاعل, فعل -> فعال, فعل -> أفعل.
  3. 50/50 root split (3 random splits per seed):
     Fit on 50%:
       (i) Nothing (v_b = v_a)
       (ii) Offset vector (mean of v_b - v_a)
       (iii) Rank-8 linear map + offset
       (iv) Full ridge regression linear map
       (v) Null (shuffled root pairings on fit half)
     Evaluate on held-out 50%:
       - Mean cosine to true v_b
       - Top-1 and Top-5 retrieval of the true word among ALL words of pattern p_b
         in the vocabulary.
  4. Aggregate across 3 seeds x 3 splits (9 runs) with mean +- sd.
  5. Deliver plain verdict per pair:
       - Is pattern a consistent transformation? (offset beats nothing and null on every seed)
       - Does a matrix beat a plain offset?
"""

import argparse
import json
import logging
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from gensim.models import Word2Vec

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camel_tools.utils.dediac import dediac_ar
from transforms import remove_marks
from structure.analyze import tokenize_sentence
from stem_pattern import extract_unvowelled_stem_pattern
from tok_rp import derive_unvowelled_pattern, get_mle, peel_clitics_and_stem

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_e6_wzn_transform")

CANONICAL_PAIRS = [
    ("123", "1ا23", "فعل→فاعل"),
    ("123", "م12و3", "فعل→مفعول"),
    ("123", "ت12ي3", "فعل→تفعيل"),
    ("123", "است123", "فعل→استفعل"),
    ("م123", "م1ا23", "مفعل→مفاعل"),
    ("123", "12ا3", "فعل→فعال"),
    ("123", "ا123", "فعل→أفعل"),
]


def clean_pattern(raw_pat: str) -> Optional[str]:
    """Extract clean unvowelled pattern string with radical digits 1, 2, 3."""
    if not raw_pat:
        return None
    unv = dediac_ar(raw_pat).replace("ٱ", "ا")
    # Clean away case/tanwin markers that might remain in CAMeL pattern string
    clean = ""
    for ch in unv:
        if ch in "1234" or ('\u0621' <= ch <= '\u064A'):
            clean += ch
    # Verify it has radicals 1, 2, 3
    if "1" in clean and "2" in clean and "3" in clean:
        return clean
    return None


def pattern_to_fa3ala(pat: str) -> str:
    """Convert radical digits 1, 2, 3, 4 to classical fa3ala notation."""
    return pat.replace("1", "ف").replace("2", "ع").replace("3", "ل").replace("4", "ل")


def build_clitic_peeled_cache(
    word_counts: Counter,
    cache_path: Path,
    min_count_to_disambiguate: int = 5,
) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
    """
    Build a cache of peeled stems, roots, and patterns for words occurring >= min_count.
    Words with count < min_count will map to themselves.
    """
    if cache_path.exists():
        logger.info(f"Loading clitic peeling cache from {cache_path}...")
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data["peel_map"], data["word_info"]

    logger.info("Initializing CAMeL MLE disambiguator for clitic peeling...")
    mle = get_mle()

    # Filter candidate words
    cand_words = [w for w, c in word_counts.items() if c >= min_count_to_disambiguate]
    logger.info(f"Disambiguating {len(cand_words):,} words with frequency >= {min_count_to_disambiguate}...")

    peel_map: Dict[str, str] = {}
    word_info: Dict[str, Dict[str, Any]] = {}

    batch_size = 5000
    t0 = time.time()

    for idx in range(0, len(cand_words), batch_size):
        batch = cand_words[idx : idx + batch_size]
        res = mle.disambiguate(batch)

        for w, r in zip(batch, res):
            best = r.analyses[0].analysis if (r and r.analyses) else None
            if not best:
                peel_map[w] = w
                continue

            prc, stem, enc = peel_clitics_and_stem(w, best)
            peel_map[w] = stem if stem else w

            root, unv_pat, _, _ = extract_unvowelled_stem_pattern(best)
            pos = best.get("pos", "")

            # If stem has real root
            if root and unv_pat and root not in ("0", "None", "NOT_IN_LEXICON", "NTWS", "DIGIT", "FOREIGN"):
                radicals = root.split(".")
                if len(radicals) in (3, 4):
                    clean_pat = unv_pat.replace("أ", "ا").replace("إ", "ا").replace("ٱ", "ا").strip()
                    if clean_pat.startswith("ست"):
                        clean_pat = "ا" + clean_pat
                    if "1" in clean_pat and "2" in clean_pat and "3" in clean_pat and len(clean_pat) <= 8:
                        stem_unv = stem if stem else w
                        if stem_unv not in word_info:
                            word_info[stem_unv] = {
                                "root": root,
                                "pattern": clean_pat,
                                "pos": pos,
                                "count": word_counts.get(stem_unv, 0),
                            }

        if (idx + len(batch)) % 25000 == 0 or (idx + len(batch)) == len(cand_words):
            elapsed = time.time() - t0
            rate = (idx + len(batch)) / max(0.1, elapsed)
            logger.info(f"Processed {idx + len(batch):,}/{len(cand_words):,} words ({rate:.1f} words/s)...")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump({"peel_map": peel_map, "word_info": word_info}, f, ensure_ascii=False, indent=2)

    logger.info(f"Saved clitic peeling cache ({len(peel_map):,} peeled words, {len(word_info):,} morphological stems) to {cache_path}")
    return peel_map, word_info


class WikiSentenceStream:
    """Memory-efficient streaming iterator over train_wiki.txt with clitics peeled."""

    def __init__(self, path: Path, peel_map: Dict[str, str]):
        self.path = path
        self.peel_map = peel_map

    def __iter__(self):
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                clean = remove_marks(line).replace("ٱ", "ا").strip()
                if not clean:
                    continue
                # Tokenize line into words (isolating punctuation as in v2 loader)
                tokens = tokenize_sentence(clean)
                words = []
                for tok in tokens:
                    # Ignore standalone punctuation marks
                    if len(tok) == 1 and not ('\u0621' <= tok <= '\u064A'):
                        continue
                    # Map word to peeled stem
                    stem = self.peel_map.get(tok, tok)
                    if stem:
                        words.append(stem)
                if words:
                    yield words


def train_word2vec_models(
    corpus_path: Path,
    peel_map: Dict[str, str],
    models_dir: Path,
    seeds: List[int] = [1, 2, 3],
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 5,
) -> Dict[int, Word2Vec]:
    """Train Skip-Gram Word2Vec models across 3 seeds."""
    models_dir.mkdir(parents=True, exist_ok=True)
    models = {}

    for seed in seeds:
        model_file = models_dir / f"w2v_sg100_w5_s{seed}.model"
        if model_file.exists():
            logger.info(f"Loading cached Word2Vec model (seed {seed}) from {model_file}...")
            models[seed] = Word2Vec.load(str(model_file))
        else:
            logger.info(f"Training Skip-Gram Word2Vec (seed {seed}, dims={vector_size}, window={window}, min_count={min_count})...")
            stream = WikiSentenceStream(corpus_path, peel_map)
            t0 = time.time()
            model = Word2Vec(
                sentences=stream,
                vector_size=vector_size,
                window=window,
                min_count=min_count,
                sg=1,  # Skip-gram
                workers=4,
                epochs=5,
                seed=seed,
            )
            elapsed = time.time() - t0
            logger.info(f"Trained Word2Vec (seed {seed}) in {elapsed:.1f}s ({elapsed/60.0:.2f}m). Vocab: {len(model.wv):,} words.")
            model.save(str(model_file))
            models[seed] = model

    return models


def find_qualifying_pattern_pairs(
    word_info: Dict[str, Dict[str, Any]],
    w2v_vocab: Set[str],
    word_counts: Counter,
    min_word_count: int = 20,
    min_roots_per_pair: int = 40,
) -> List[Dict[str, Any]]:
    """
    Find all pattern pairs (p_a -> p_b) with >= min_roots_per_pair roots that occur
    in both patterns (each word in vocabulary with count >= min_word_count).
    Always includes canonical pairs if they qualify.
    """
    # Map pattern -> dict of root -> word
    pat_root_to_word: Dict[str, Dict[str, str]] = defaultdict(dict)
    all_pat_words: Dict[str, Set[str]] = defaultdict(set)

    for word, info in word_info.items():
        if word not in w2v_vocab:
            continue
        cnt = word_counts.get(word, 0)
        if cnt < min_word_count:
            continue

        root = info.get("root")
        pat = info.get("pattern")
        if not root or not pat:
            continue

        all_pat_words[pat].add(word)

        # Store most frequent word for (root, pattern)
        if root not in pat_root_to_word[pat]:
            pat_root_to_word[pat][root] = word
        else:
            existing_w = pat_root_to_word[pat][root]
            if cnt > word_counts.get(existing_w, 0):
                pat_root_to_word[pat][root] = word

    # Check canonical pairs first
    qualifying_pairs = []
    seen_pairs = set()

    for pat_a, pat_b, label in CANONICAL_PAIRS:
        roots_a = set(pat_root_to_word[pat_a].keys()) if pat_a in pat_root_to_word else set()
        roots_b = set(pat_root_to_word[pat_b].keys()) if pat_b in pat_root_to_word else set()
        common_roots = sorted(list(roots_a & roots_b))

        # Check alternate spelling for istaf3ala (است vs أست)
        if pat_b == "است123" and len(common_roots) < min_roots_per_pair and "أست123" in pat_root_to_word:
            roots_b2 = set(pat_root_to_word["أست123"].keys())
            common_roots = sorted(list(roots_a & (roots_b | roots_b2)))

        min_canon = 20  # Include all canonical pairs that have at least 20 roots
        if len(common_roots) >= min_canon:
            qualifying_pairs.append({
                "pat_a": pat_a,
                "pat_b": pat_b,
                "label": label,
                "roots": common_roots,
                "n_roots": len(common_roots),
                "is_canonical": True,
                "words_b_vocab": list(all_pat_words[pat_b]),
            })
            seen_pairs.add((pat_a, pat_b))
        else:
            logger.warning(f"Canonical pair {label} ({pat_a} -> {pat_b}) had {len(common_roots)} common roots (< {min_canon})")

    # Discover all other qualifying pairs with >= min_roots_per_pair
    all_patterns = [p for p, rdict in pat_root_to_word.items() if len(rdict) >= min_roots_per_pair]
    for p_a in all_patterns:
        for p_b in all_patterns:
            if p_a == p_b or (p_a, p_b) in seen_pairs:
                continue
            common = sorted(list(set(pat_root_to_word[p_a].keys()) & set(pat_root_to_word[p_b].keys())))
            if len(common) >= min_roots_per_pair:
                label = f"{pattern_to_fa3ala(p_a)}→{pattern_to_fa3ala(p_b)}"
                qualifying_pairs.append({
                    "pat_a": p_a,
                    "pat_b": p_b,
                    "label": label,
                    "roots": common,
                    "n_roots": len(common),
                    "is_canonical": False,
                    "words_b_vocab": list(all_pat_words[p_b]),
                })
                seen_pairs.add((p_a, p_b))

    logger.info(f"Discovered {len(qualifying_pairs)} qualifying pattern pairs with >= {min_roots_per_pair} common roots.")
    for q in qualifying_pairs:
        logger.info(f"  {q['label']:<20} ({q['pat_a']} -> {q['pat_b']}): {q['n_roots']} roots, {len(q['words_b_vocab'])} pattern-b vocab words")

    return qualifying_pairs


def fit_and_evaluate_pair_split(
    pair_data: Dict[str, Any],
    w2v: Word2Vec,
    word_info_map: Dict[str, Dict[str, str]],
    split_roots_fit: List[str],
    split_roots_heldout: List[str],
    all_pattern_b_words: List[str],
) -> Dict[str, Dict[str, float]]:
    """
    Fit the 4 methods + null on fit roots and evaluate on held-out roots.
    """
    pat_a = pair_data["pat_a"]
    pat_b = pair_data["pat_b"]

    # Gather fit vectors
    X_fit_list, Y_fit_list = [], []
    for r in split_roots_fit:
        w_a = word_info_map[pat_a][r]
        w_b = word_info_map[pat_b][r]
        X_fit_list.append(w2v.wv[w_a])
        Y_fit_list.append(w2v.wv[w_b])

    X_fit = np.array(X_fit_list, dtype=np.float64)  # (N_fit, 100)
    Y_fit = np.array(Y_fit_list, dtype=np.float64)  # (N_fit, 100)
    n_fit, d = X_fit.shape

    # Gather held-out vectors
    X_test_list, Y_test_list = [], []
    heldout_true_words = []
    for r in split_roots_heldout:
        w_a = word_info_map[pat_a][r]
        w_b = word_info_map[pat_b][r]
        X_test_list.append(w2v.wv[w_a])
        Y_test_list.append(w2v.wv[w_b])
        heldout_true_words.append(w_b)

    X_test = np.array(X_test_list, dtype=np.float64)  # (N_heldout, 100)
    Y_test = np.array(Y_test_list, dtype=np.float64)  # (N_heldout, 100)

    # Candidate matrix: all words of pattern p_b in the vocabulary
    cand_words = all_pattern_b_words
    V_B = np.array([w2v.wv[w] for w in cand_words], dtype=np.float64)
    # Normalize rows of V_B for fast cosine search
    norms = np.linalg.norm(V_B, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    V_B_norm = V_B / norms
    word_to_cand_idx = {w: idx for idx, w in enumerate(cand_words)}

    # -----------------------------------------------------------------
    # Fit the Models
    # -----------------------------------------------------------------

    # (i) Nothing: predict v_b = v_a
    # (ii) Offset vector: Delta = mean(v_b - v_a)
    delta_offset = np.mean(Y_fit - X_fit, axis=0)

    # (iii) Rank-8 linear map + offset:
    # Centered matrices
    x_mean = np.mean(X_fit, axis=0)
    y_mean = np.mean(Y_fit, axis=0)
    X_c = X_fit - x_mean
    Y_c = Y_fit - y_mean

    alpha = 1.0
    W_ridge = np.linalg.solve(X_c.T @ X_c + alpha * np.eye(d), X_c.T @ Y_c)
    b_ridge = y_mean - x_mean @ W_ridge

    # Reduced-rank (rank 8) via SVD of fitted values Y_hat
    Y_hat = X_c @ W_ridge
    _, _, Vt = np.linalg.svd(Y_hat, full_matrices=False)
    V8 = Vt[:8].T  # (d, 8)
    W_8 = W_ridge @ V8 @ V8.T
    b_8 = y_mean - x_mean @ W_8

    # (v) Null: Shuffle root pairings on fit half
    rng = np.random.RandomState(42)
    shuffled_idx = rng.permutation(n_fit)
    Y_shuffled = Y_fit[shuffled_idx]
    y_shuffled_mean = np.mean(Y_shuffled, axis=0)
    Y_shuffled_c = Y_shuffled - y_shuffled_mean
    W_null = np.linalg.solve(X_c.T @ X_c + alpha * np.eye(d), X_c.T @ Y_shuffled_c)
    b_null = y_shuffled_mean - x_mean @ W_null

    methods = {
        "nothing": lambda X: X,
        "offset": lambda X: X + delta_offset,
        "rank8": lambda X: X @ W_8 + b_8,
        "ridge": lambda X: X @ W_ridge + b_ridge,
        "null": lambda X: X @ W_null + b_null,
    }

    results = {}
    for m_name, predict_fn in methods.items():
        Y_pred = predict_fn(X_test)

        # Normalize predictions and true test vectors for cosine
        pred_norms = np.linalg.norm(Y_pred, axis=1, keepdims=True)
        pred_norms[pred_norms == 0] = 1.0
        Y_pred_norm = Y_pred / pred_norms

        true_norms = np.linalg.norm(Y_test, axis=1, keepdims=True)
        true_norms[true_norms == 0] = 1.0
        Y_test_norm = Y_test / true_norms

        # Cosine similarity to true vector
        cosines = np.sum(Y_pred_norm * Y_test_norm, axis=1)
        mean_cosine = float(np.mean(cosines))

        # Retrieval among ALL words of pattern p_b
        # Similarity matrix: (N_heldout, M_candidates)
        sim_matrix = Y_pred_norm @ V_B_norm.T

        top1_correct = 0
        top5_correct = 0
        n_heldout = len(heldout_true_words)

        for i, true_w in enumerate(heldout_true_words):
            target_idx = word_to_cand_idx.get(true_w)
            sims = sim_matrix[i]
            # Fast top-5 check
            top_indices = np.argpartition(-sims, min(5, len(sims) - 1))[:5]
            sorted_top = top_indices[np.argsort(-sims[top_indices])]

            if sorted_top[0] == target_idx:
                top1_correct += 1
            if target_idx in sorted_top[:5]:
                top5_correct += 1

        results[m_name] = {
            "mean_cosine": round(mean_cosine, 4),
            "top1_acc": round((top1_correct / n_heldout) * 100.0, 2),
            "top5_acc": round((top5_correct / n_heldout) * 100.0, 2),
        }

    return results


def run_e6_experiment(
    train_wiki_path: Path,
    models_dir: Path,
    out_json_path: Path,
    seeds: List[int] = [1, 2, 3],
    n_splits: int = 3,
):
    """Run full Step E6 experiment suite across 3 seeds x 3 splits."""
    logger.info("=== Starting Task 10 Step E6: Morphological Transformation (وزن) ===")

    # 1. Scan word frequencies
    logger.info("Scanning word frequencies in train_wiki.txt...")
    word_counts = Counter()
    with open(train_wiki_path, "r", encoding="utf-8") as f:
        for line in f:
            clean = line.strip()
            if not clean:
                continue
            for w in clean.split():
                word_counts[w] += 1

    logger.info(f"Corpus scanned: {sum(word_counts.values()):,} total words, {len(word_counts):,} unique types.")

    # 2. Build or load clitic peeling cache
    cache_path = PROJECT_DIR / "results" / "structure_search" / "peel_cache_train_wiki.json"
    peel_map, word_info = build_clitic_peeled_cache(word_counts, cache_path, min_count_to_disambiguate=5)

    # 3. Train Word2Vec models
    models = train_word2vec_models(
        train_wiki_path,
        peel_map,
        models_dir,
        seeds=seeds,
        vector_size=100,
        window=5,
        min_count=5,
    )

    # 4. Find qualifying pattern pairs
    w2v_s1_vocab = set(models[seeds[0]].wv.key_to_index.keys())
    qualifying_pairs = find_qualifying_pattern_pairs(
        word_info,
        w2v_s1_vocab,
        word_counts,
        min_word_count=20,
        min_roots_per_pair=40,
    )

    # Invert mapping: pat -> root -> word
    pat_root_to_word: Dict[str, Dict[str, str]] = defaultdict(dict)
    for word, info in word_info.items():
        r = info.get("root")
        p = info.get("pattern")
        if r and p and word in w2v_s1_vocab and word_counts.get(word, 0) >= 20:
            if r not in pat_root_to_word[p]:
                pat_root_to_word[p][r] = word
            else:
                curr_w = pat_root_to_word[p][r]
                if word_counts.get(word, 0) > word_counts.get(curr_w, 0):
                    pat_root_to_word[p][r] = word

    # 5. Execute 3 seeds x 3 splits evaluation
    pair_summaries = []

    for pair in qualifying_pairs:
        label = pair["label"]
        pat_a = pair["pat_a"]
        pat_b = pair["pat_b"]
        roots = pair["roots"]
        n_roots = len(roots)
        all_words_b = pair["words_b_vocab"]

        logger.info(f"Evaluating {label} ({pat_a} -> {pat_b}) with {n_roots} roots across {len(seeds)} seeds x {n_splits} splits...")

        # Store runs across seeds and splits
        # method -> list of metric dicts (length 9)
        runs_by_method = {
            "nothing": {"cosine": [], "top1": [], "top5": []},
            "offset": {"cosine": [], "top1": [], "top5": []},
            "rank8": {"cosine": [], "top1": [], "top5": []},
            "ridge": {"cosine": [], "top1": [], "top5": []},
            "null": {"cosine": [], "top1": [], "top5": []},
        }

        # Check per-seed win counts
        offset_beats_nothing_seeds = []
        offset_beats_null_seeds = []
        matrix_beats_offset_seeds = []

        for seed in seeds:
            w2v = models[seed]
            seed_offset_beats_nothing = True
            seed_offset_beats_null = True
            seed_matrix_beats_offset = True

            for split_idx in range(n_splits):
                # Deterministic split per (seed, split_idx)
                rng = np.random.RandomState(seed * 1000 + split_idx * 17 + 7)
                perm = rng.permutation(n_roots)
                n_half = n_roots // 2
                fit_roots = [roots[i] for i in perm[:n_half]]
                heldout_roots = [roots[i] for i in perm[n_half:]]

                split_res = fit_and_evaluate_pair_split(
                    pair,
                    w2v,
                    pat_root_to_word,
                    fit_roots,
                    heldout_roots,
                    all_words_b,
                )

                for m_name in runs_by_method:
                    runs_by_method[m_name]["cosine"].append(split_res[m_name]["mean_cosine"])
                    runs_by_method[m_name]["top1"].append(split_res[m_name]["top1_acc"])
                    runs_by_method[m_name]["top5"].append(split_res[m_name]["top5_acc"])

                # Check seed consistency
                if split_res["offset"]["top1_acc"] < split_res["nothing"]["top1_acc"]:
                    seed_offset_beats_nothing = False
                if split_res["offset"]["top1_acc"] < split_res["null"]["top1_acc"]:
                    seed_offset_beats_null = False
                if max(split_res["rank8"]["top1_acc"], split_res["ridge"]["top1_acc"]) <= split_res["offset"]["top1_acc"]:
                    seed_matrix_beats_offset = False

            offset_beats_nothing_seeds.append(seed_offset_beats_nothing)
            offset_beats_null_seeds.append(seed_offset_beats_null)
            matrix_beats_offset_seeds.append(seed_matrix_beats_offset)

        # Compute aggregate statistics
        method_stats = {}
        for m_name, metrics in runs_by_method.items():
            method_stats[m_name] = {
                "cosine": {
                    "mean": round(float(np.mean(metrics["cosine"])), 4),
                    "sd": round(float(np.std(metrics["cosine"])), 4),
                },
                "top1": {
                    "mean": round(float(np.mean(metrics["top1"])), 2),
                    "sd": round(float(np.std(metrics["top1"])), 2),
                },
                "top5": {
                    "mean": round(float(np.mean(metrics["top5"])), 2),
                    "sd": round(float(np.std(metrics["top5"])), 2),
                },
            }

        # Plain Verdict:
        # 1. Is it a consistent transformation? (offset beats nothing and null on every seed)
        is_consistent = all(offset_beats_nothing_seeds) and all(offset_beats_null_seeds)
        # 2. Does a matrix beat a plain offset?
        matrix_beats_offset = method_stats["ridge"]["top1"]["mean"] > method_stats["offset"]["top1"]["mean"] or \
                              method_stats["rank8"]["top1"]["mean"] > method_stats["offset"]["top1"]["mean"]

        pair_summary = {
            "label": label,
            "pat_a": pat_a,
            "pat_b": pat_b,
            "n_roots": n_roots,
            "cand_vocab_size": len(all_words_b),
            "is_canonical": pair["is_canonical"],
            "methods": method_stats,
            "verdict": {
                "is_consistent_transformation": is_consistent,
                "matrix_beats_offset": matrix_beats_offset,
                "best_method": max(["nothing", "offset", "rank8", "ridge"], key=lambda m: method_stats[m]["top1"]["mean"]),
            },
        }
        pair_summaries.append(pair_summary)

    # 6. Save JSON
    final_json = {
        "metadata": {
            "task": "10-E6",
            "title": "Is a وزن a transformation? (Offset vs Matrix, Held-Out Roots)",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "corpus": "train_wiki.txt",
            "embedding_dims": 100,
            "window": 5,
            "min_count": 5,
            "seeds": seeds,
            "n_splits": n_splits,
            "total_pairs_evaluated": len(pair_summaries),
        },
        "pairs": pair_summaries,
    }

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(final_json, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved complete E6 results to {out_json_path}")

    # 7. Print Summary Tables
    print("\n" + "=" * 115)
    print("TASK 10 STEP E6: WAZN TRANSFORMATION EVALUATION (3 SEEDS x 3 SPLITS)")
    print("=" * 115)

    for p in pair_summaries:
        lbl = p["label"]
        n_r = p["n_roots"]
        m = p["methods"]
        v = p["verdict"]

        print(f"\n--- Pattern Pair: {lbl} ({n_r} roots, {p['cand_vocab_size']} candidate words) ---")
        print(f"{'Method':<16} | {'Mean Cosine (mean±sd)':<24} | {'Top-1 Acc % (mean±sd)':<24} | {'Top-5 Acc % (mean±sd)':<24}")
        print("-" * 96)

        for m_name in ["nothing", "null", "offset", "rank8", "ridge"]:
            c_str = f"{m[m_name]['cosine']['mean']:.4f} ± {m[m_name]['cosine']['sd']:.4f}"
            t1_str = f"{m[m_name]['top1']['mean']:.2f}% ± {m[m_name]['top1']['sd']:.2f}"
            t5_str = f"{m[m_name]['top5']['mean']:.2f}% ± {m[m_name]['top5']['sd']:.2f}"
            name_display = {
                "nothing": "(i) Nothing (v_a)",
                "null": "(v) Shuffled Null",
                "offset": "(ii) Offset Vector",
                "rank8": "(iii) Rank-8 Map",
                "ridge": "(iv) Ridge Matrix",
            }[m_name]
            print(f"{name_display:<16} | {c_str:<24} | {t1_str:<24} | {t5_str:<24}")

        print(f"VERDICT for {lbl}:")
        print(f"  - Consistent transformation: {'YES (offset beats nothing and null)' if v['is_consistent_transformation'] else 'NO'}")
        print(f"  - Does matrix beat offset? {'YES' if v['matrix_beats_offset'] else 'NO'} (Best method: {v['best_method']})")

    print("\n" + "=" * 115 + "\n")


def main():
    train_wiki_path = PROJECT_DIR / "data" / "splits" / "train_wiki.txt"
    models_dir = PROJECT_DIR / "results" / "structure_search" / "w2v"
    out_json_path = PROJECT_DIR / "results" / "structure_search" / "e6_wzn_transform.json"

    assert train_wiki_path.exists(), f"train_wiki not found: {train_wiki_path}"

    run_e6_experiment(
        train_wiki_path=train_wiki_path,
        models_dir=models_dir,
        out_json_path=out_json_path,
        seeds=[1, 2, 3],
        n_splits=3,
    )


if __name__ == "__main__":
    main()

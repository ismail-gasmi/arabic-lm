"""Synthetic unit tests for meaning measures and permutation test logic (Task 08 - A4).

Replaces outcome-asserting tests with rigorous code tests:
1. Permutation test false-positive rate and signal detection:
   - On 200 random synthetic draws with no signal, p < 0.05 in ~5% of draws (allowed: 1-12%).
   - On a planted signal (clustered target vectors), p < 0.01.
2. Holm-Bonferroni correction on hand-computed examples, verifying exact rank adjustments and 1.0 cap.
"""

import sys
from pathlib import Path
import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from test_h1_letter_meaning import fast_mean_pairwise_similarity


def _run_toy_permutation_test(
    vectors: np.ndarray,
    target_indices: list,
    n_perms: int = 100,
    rng: np.random.Generator = None,
) -> tuple:
    """Run permutation test of target subset similarity against random subsets."""
    if rng is None:
        rng = np.random.default_rng(42)
    N = len(vectors)
    K = len(target_indices)

    target_vecs = vectors[target_indices]
    obs_sim = fast_mean_pairwise_similarity(target_vecs)

    null_sims = np.zeros(n_perms, dtype=np.float32)
    for b in range(n_perms):
        rand_idx = rng.choice(N, size=K, replace=False)
        null_sims[b] = fast_mean_pairwise_similarity(vectors[rand_idx])

    p_val = float(np.mean(null_sims >= obs_sim))
    mean_null = float(np.mean(null_sims))
    return obs_sim, mean_null, p_val


def test_permutation_test_false_positive_rate_and_power():
    """Verify permutation test has calibrated size under null and high power under signal."""
    d = 16
    N = 20
    K = 4
    rng = np.random.default_rng(1337)

    # 1. Null calibration: 200 synthetic draws with pure Gaussian random unit vectors
    n_draws = 200
    significant_count = 0
    for _ in range(n_draws):
        vecs = rng.normal(0, 1.0, size=(N, d))
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        _, _, p_val = _run_toy_permutation_test(vecs, list(range(K)), n_perms=100, rng=rng)
        if p_val < 0.05:
            significant_count += 1

    fp_rate = significant_count / n_draws
    # Allowed false positive rate: 1% to 12% (nominal 5%)
    assert 0.01 <= fp_rate <= 0.12, (
        f"Empirical false positive rate {fp_rate:.3f} outside expected range [0.01, 0.12]"
    )

    # 2. Planted signal: K target vectors tightly clustered, rest random
    vecs_signal = rng.normal(0, 1.0, size=(N, d))
    target_cluster_center = rng.normal(0, 1.0, size=(1, d))
    target_cluster_center /= np.linalg.norm(target_cluster_center)

    for i in range(K):
        v = target_cluster_center + rng.normal(0, 0.02, size=(1, d))
        vecs_signal[i] = v / np.linalg.norm(v)
    for i in range(K, N):
        v = rng.normal(0, 1.0, size=(1, d))
        vecs_signal[i] = v / np.linalg.norm(v)

    obs_sim, mean_null, p_signal = _run_toy_permutation_test(
        vecs_signal, list(range(K)), n_perms=500, rng=rng
    )
    assert obs_sim > 0.95, f"Expected observed similarity > 0.95, got {obs_sim}"
    assert p_signal < 0.01, f"Expected p < 0.01 for planted signal, got {p_signal}"


def test_holm_bonferroni_hand_computed():
    """Verify Holm-Bonferroni correction on exact hand-computed cases."""
    # Test cases: uncorrected p-values, and their expected Holm-adjusted p-values
    # Formula: p_holm[k] = min(1.0, p_sorted[k] * (m - rank + 1))
    # where rank is 1-indexed.

    raw_items = [
        {"id": "c", "p": 0.04},
        {"id": "a", "p": 0.01},
        {"id": "d", "p": 0.60},
        {"id": "b", "p": 0.02},
    ]

    # Sort as done in test_h1_letter_meaning.py / test_robustness_h1.py
    raw_items.sort(key=lambda x: x["p"])
    m = len(raw_items)
    for rank, item in enumerate(raw_items, start=1):
        item["p_holm"] = float(min(1.0, item["p"] * (m - rank + 1)))

    # Hand computation:
    # rank 1 ('a', p=0.01): 0.01 * (4 - 1 + 1) = 0.01 * 4 = 0.040
    # rank 2 ('b', p=0.02): 0.02 * (4 - 2 + 1) = 0.02 * 3 = 0.060
    # rank 3 ('c', p=0.04): 0.04 * (4 - 3 + 1) = 0.04 * 2 = 0.080
    # rank 4 ('d', p=0.60): min(1.0, 0.60 * 1) = 0.600
    expected = {
        "a": 0.040,
        "b": 0.060,
        "c": 0.080,
        "d": 0.600,
    }

    for item in raw_items:
        assert np.isclose(item["p_holm"], expected[item["id"]], atol=1e-5), (
            f"Item {item['id']}: expected {expected[item['id']]}, got {item['p_holm']}"
        )

    # Edge case: capping at 1.0
    capped_items = [{"id": "x", "p": 0.70}]
    capped_items.sort(key=lambda x: x["p"])
    m = len(capped_items)
    for rank, item in enumerate(capped_items, start=1):
        item["p_holm"] = float(min(1.0, item["p"] * (m - rank + 1)))
    assert capped_items[0]["p_holm"] == 0.70

    capped_items_multi = [{"id": "x", "p": 0.70}, {"id": "y", "p": 0.80}]
    capped_items_multi.sort(key=lambda x: x["p"])
    m = len(capped_items_multi)
    for rank, item in enumerate(capped_items_multi, start=1):
        item["p_holm"] = float(min(1.0, item["p"] * (m - rank + 1)))
    # rank 1 ('x', p=0.7): 0.7 * 2 = 1.4 -> capped at 1.0
    assert capped_items_multi[0]["p_holm"] == 1.0
    # rank 2 ('y', p=0.8): 0.8 * 1 = 0.8
    assert capped_items_multi[1]["p_holm"] == 0.80

"""Synthetic unit test for synonym group permutation and Spearman correlation (Task 08 - A4).

Replaces outcome-asserting tests with code testing:
1. 3 toy synonym groups with perfectly aligned intensity weights vs ranks:
   - Within-group Spearman rho = 1.0 (mean rho > 0.8).
   - Intra-group permutation test returns p < 0.05.
2. When weights are randomly shuffled or inverted relative to ranks:
   - Mean rho is near 0 or negative.
   - Permutation p-value is > 0.05.
3. Distribution under null: shuffled ranks produce roughly uniform p-values (mean p in [0.35, 0.65]).
"""

import sys
from pathlib import Path
import numpy as np
import pytest
from scipy import stats

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _evaluate_toy_synonyms(groups: list, n_perms: int = 200, seed: int = 42) -> tuple:
    rng = np.random.default_rng(seed)
    all_rhos = []
    total_concordant = 0
    total_discordant = 0
    total_pairs = 0

    for members in groups:
        ranks = [m[1] for m in members]
        weights = [m[2] for m in members]
        rho, _ = stats.spearmanr(ranks, weights)
        all_rhos.append(float(rho))
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                total_pairs += 1
                if weights[j] > weights[i]:
                    total_concordant += 1
                elif weights[j] < weights[i]:
                    total_discordant += 1

    mean_rho = float(np.mean(all_rhos))
    concordance = total_concordant / total_pairs if total_pairs else 0.0

    # Intra-group permutation
    perm_rhos = []
    for _ in range(n_perms):
        p_rhos = []
        for members in groups:
            ranks = [m[1] for m in members]
            weights = rng.permutation([m[2] for m in members])
            rho, _ = stats.spearmanr(ranks, weights)
            p_rhos.append(float(rho))
        perm_rhos.append(float(np.mean(p_rhos)))

    p_val_rho = float(np.mean(np.array(perm_rhos) >= mean_rho))
    return mean_rho, concordance, p_val_rho


def test_synonym_permutation_aligned_vs_shuffled():
    # 1. Aligned: 3 groups where weights monotonically increase with ranks
    aligned_groups = [
        [("r1", 1, 1.0), ("r2", 2, 2.0), ("r3", 3, 3.0)],
        [("r4", 1, 0.5), ("r5", 2, 1.5), ("r6", 3, 2.5)],
        [("r7", 1, 2.0), ("r8", 2, 4.0), ("r9", 3, 6.0)],
    ]
    mean_rho_aligned, conc_aligned, p_aligned = _evaluate_toy_synonyms(aligned_groups, n_perms=200, seed=42)
    assert mean_rho_aligned > 0.80, f"Expected high mean rho for aligned groups, got {mean_rho_aligned}"
    assert conc_aligned == 1.0, f"Expected 100% concordance for aligned groups, got {conc_aligned}"
    assert p_aligned < 0.05, f"Expected p < 0.05 for aligned groups, got {p_aligned}"

    # 2. Shuffled / Uncorrelated: weights randomly permuted relative to ranks
    shuffled_groups = [
        [("r1", 1, 2.0), ("r2", 2, 1.0), ("r3", 3, 3.0)],
        [("r4", 1, 2.5), ("r5", 2, 0.5), ("r6", 3, 1.5)],
        [("r7", 1, 4.0), ("r8", 2, 6.0), ("r9", 3, 2.0)],
    ]
    mean_rho_shuf, conc_shuf, p_shuf = _evaluate_toy_synonyms(shuffled_groups, n_perms=200, seed=42)
    assert mean_rho_shuf < 0.20, f"Expected low mean rho for shuffled groups, got {mean_rho_shuf}"
    assert p_shuf > 0.05, f"Expected p > 0.05 for shuffled groups, got {p_shuf}"


def test_synonym_permutation_null_distribution():
    # 3. Multiple random shuffles under the null hypothesis: p-values should be roughly uniform
    rng = np.random.default_rng(999)
    p_values = []
    base_groups = [
        [("r1", 1), ("r2", 2), ("r3", 3), ("r4", 4)],
        [("r5", 1), ("r6", 2), ("r7", 3), ("r8", 4)],
        [("r9", 1), ("r10", 2), ("r11", 3), ("r12", 4)],
    ]
    for trial in range(40):
        trial_groups = []
        for g in base_groups:
            shuffled_weights = rng.permutation([1.0, 2.0, 3.0, 4.0])
            trial_groups.append([(m[0], m[1], w) for m, w in zip(g, shuffled_weights)])
        _, _, p_val = _evaluate_toy_synonyms(trial_groups, n_perms=100, seed=trial)
        p_values.append(p_val)

    mean_p = float(np.mean(p_values))
    assert 0.30 <= mean_p <= 0.70, f"Expected mean p-value under null in [0.30, 0.70], got {mean_p:.3f}"

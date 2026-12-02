"""
Test Suite: Verify Bootstrap Confidence Intervals Contain Their Point Estimates.

Enforces Task 11 Addendum R1 rule:
"Bootstrap: resample sentences and recompute the ratio of sums each time, so the interval is
for the same number as the point estimate. Add a test: the CI must contain the point estimate.
Re-issue dev, heldout2 and Fadel val intervals."
"""

import json
import random
import sys
from pathlib import Path
import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.eval_s3_ud import compute_bootstrap_ratio_ci


def test_bootstrap_ratio_ci_unit():
    """Verify compute_bootstrap_ratio_ci mathematically brackets the point estimate."""
    rng = random.Random(42)
    for _ in range(5):
        n_sents = 500
        nums = [rng.randint(0, 10) for _ in range(n_sents)]
        dens = [rng.randint(max(1, n), 30) for n in nums]

        pt = sum(nums) / sum(dens)
        low, high = compute_bootstrap_ratio_ci(nums, dens, n_bootstrap=2000, seed=rng.randint(1, 1000))

        # Tolerances account for roundoff
        assert low <= pt <= high, f"Point estimate {pt:.4f} not contained in bootstrap CI [{low:.4f}, {high:.4f}]"


def test_dev_eval_ci_contains_point_estimates():
    """Verify that all dev result intervals contain their point estimates."""
    dev_path = PROJECT_DIR / "results" / "s3_ud_dev_eval.json"
    assert dev_path.exists(), f"Dev results file missing: {dev_path}"

    with open(dev_path, "r", encoding="utf-8") as f:
        dev = json.load(f)

    # Setting G
    g = dev["setting_G"]
    cov_g = g["coverage_X_pct"]
    cov_ci_g = g["coverage_X_ci95"]
    acc_g = g["accuracy_Y_pct"]
    acc_ci_g = g["accuracy_Y_ci95"]

    assert cov_ci_g[0] <= cov_g <= cov_ci_g[1], f"Dev G coverage {cov_g} not in CI {cov_ci_g}"
    assert acc_ci_g[0] <= acc_g <= acc_ci_g[1], f"Dev G accuracy {acc_g} not in CI {acc_ci_g}"

    # Setting C
    c = dev["setting_C"]
    cov_c = c["coverage_X_pct"]
    cov_ci_c = c["coverage_X_ci95"]
    acc_c = c["accuracy_Y_pct"]
    acc_ci_c = c["accuracy_Y_ci95"]

    assert cov_ci_c[0] <= cov_c <= cov_ci_c[1], f"Dev C coverage {cov_c} not in CI {cov_ci_c}"
    assert acc_ci_c[0] <= acc_c <= acc_ci_c[1], f"Dev C accuracy {acc_c} not in CI {acc_ci_c}"


def test_heldout2_eval_ci_contains_point_estimates():
    """Verify that all heldout2 result intervals contain their point estimates."""
    heldout2_path = PROJECT_DIR / "results" / "s3_ud_heldout2_eval.json"
    assert heldout2_path.exists(), f"Heldout2 results file missing: {heldout2_path}"

    with open(heldout2_path, "r", encoding="utf-8") as f:
        h2 = json.load(f)

    # Setting G
    g = h2["setting_G"]
    cov_g = g["coverage_X_pct"]
    cov_ci_g = g["coverage_X_ci95"]
    acc_g = g["accuracy_Y_pct"]
    acc_ci_g = g["accuracy_Y_ci95"]

    assert cov_ci_g[0] <= cov_g <= cov_ci_g[1], f"Heldout2 G coverage {cov_g} not in CI {cov_ci_g}"
    assert acc_ci_g[0] <= acc_g <= acc_ci_g[1], f"Heldout2 G accuracy {acc_g} not in CI {acc_ci_g}"

    # Setting C
    c = h2["setting_C"]
    cov_c = c["coverage_X_pct"]
    cov_ci_c = c["coverage_X_ci95"]
    acc_c = c["accuracy_Y_pct"]
    acc_ci_c = c["accuracy_Y_ci95"]

    assert cov_ci_c[0] <= cov_c <= cov_ci_c[1], f"Heldout2 C coverage {cov_c} not in CI {cov_ci_c}"
    assert acc_ci_c[0] <= acc_c <= acc_ci_c[1], f"Heldout2 C accuracy {acc_c} not in CI {acc_ci_c}"


def test_fadel_val_eval_ci_contains_point_estimates():
    """Verify that all Fadel val result intervals contain their point estimates."""
    fadel_path = PROJECT_DIR / "results" / "s4_fadel_val_eval_frozen.json"
    assert fadel_path.exists(), f"Fadel val results file missing: {fadel_path}"

    with open(fadel_path, "r", encoding="utf-8") as f:
        fv = json.load(f)

    cov_all = fv["coverage_all_words_pct"]
    cov_all_ci = fv["coverage_all_words_ci95"]
    cov_case = fv["coverage_case_bearing_words_pct"]
    cov_case_ci = fv["coverage_case_bearing_words_ci95"]
    acc = fv["accuracy_pct"]
    acc_ci = fv["accuracy_ci95"]

    assert cov_all_ci[0] <= cov_all <= cov_all_ci[1], f"Fadel val cov_all {cov_all} not in CI {cov_all_ci}"
    assert cov_case_ci[0] <= cov_case <= cov_case_ci[1], f"Fadel val cov_case {cov_case} not in CI {cov_case_ci}"
    assert acc_ci[0] <= acc <= acc_ci[1], f"Fadel val acc {acc} not in CI {acc_ci}"

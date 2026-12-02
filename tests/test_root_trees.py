"""Tests for Task 07-T1 root tree evaluation results."""

import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def test_root_tree_eval_schema_and_results():
    summary_path = RESULTS_DIR / "root_tree_eval.json"
    assert summary_path.exists(), f"Missing {summary_path}"

    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert "dataset_total_roots" in data
    assert data["dataset_total_roots"] == 1877

    for level in ["forward_L1", "forward_L2", "reverse_L1", "reverse_L2"]:
        assert level in data
        assert f"{level}_results" in data
        summary = data[level]
        assert "total_branches_tested" in summary
        assert "fdr_10_coherent_branches" in summary
        assert "share_coherent_branches" in summary
        assert "coherent_roots_count" in summary
        assert "mean_z_score" in summary

    # Branch counts per pre-registration
    assert data["forward_L1"]["total_branches_tested"] == 25
    assert data["forward_L2"]["total_branches_tested"] == 54
    assert data["reverse_L1"]["total_branches_tested"] == 25
    assert data["reverse_L2"]["total_branches_tested"] == 78

    # Core statistical finding: 0 branches pass FDR 10%
    assert data["forward_L1"]["fdr_10_coherent_branches"] == 0
    assert data["forward_L2"]["fdr_10_coherent_branches"] == 0
    assert data["reverse_L1"]["fdr_10_coherent_branches"] == 0
    assert data["reverse_L2"]["fdr_10_coherent_branches"] == 0

    # Top uncorrected branches
    fwd_l1 = {item["branch"]: item for item in data["forward_L1_results"]}
    assert "خ" in fwd_l1
    assert fwd_l1["خ"]["z_score"] > 2.0
    assert fwd_l1["خ"]["p_value"] < 0.05

    fwd_l2 = {item["branch"]: item for item in data["forward_L2_results"]}
    assert "س.م" in fwd_l2
    assert fwd_l2["س.م"]["z_score"] > 2.0

    rev_l2 = {item["branch"]: item for item in data["reverse_L2_results"]}
    assert "ر.ف" in rev_l2
    assert rev_l2["ر.ف"]["z_score"] > 2.0

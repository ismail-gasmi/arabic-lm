"""Tests for Task 07-T3 synonym groups and sound intensity evaluation."""

import csv
import json
from pathlib import Path

GOLD_DIR = Path(__file__).resolve().parent.parent / "data" / "gold"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def test_synonym_groups_tsv_schema_and_integrity():
    tsv_path = GOLD_DIR / "synonym_groups.tsv"
    assert tsv_path.exists(), f"Missing {tsv_path}"

    with open(tsv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = list(reader)

    # Required columns
    expected_cols = [
        "group_id",
        "domain_en",
        "domain_ar",
        "root",
        "gloss",
        "sound_weight",
        "proxy_intensity_rank",
        "ismail_intensity_rank",
    ]
    assert reader.fieldnames == expected_cols

    # Count groups
    group_ids = set(r["group_id"] for r in rows)
    assert len(group_ids) >= 40, f"Expected >= 40 groups, got {len(group_ids)}"

    # Check each group has 3 to 6 roots
    group_counts = {}
    for r in rows:
        gid = r["group_id"]
        group_counts[gid] = group_counts.get(gid, 0) + 1
        # ismail_intensity_rank must be empty for Ismail to fill
        assert r["ismail_intensity_rank"] == "", "ismail_intensity_rank must be blank"
        # proxy_intensity_rank must be positive integer
        assert int(r["proxy_intensity_rank"]) >= 1
        # sound_weight must be non-negative integer
        assert int(r["sound_weight"]) >= 0

    for gid, count in group_counts.items():
        assert 3 <= count <= 6, f"Group {gid} has {count} roots (expected 3-6)"


def test_sound_intensity_results():
    res_path = RESULTS_DIR / "sound_intensity_eval.json"
    assert res_path.exists(), f"Missing {res_path}"

    with open(res_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["n_groups"] >= 40
    assert data["total_pairs"] > 0
    assert "observed_concordance_rate" in data
    assert "concordance_p_value" in data
    assert "observed_mean_spearman_rho" in data
    assert "rho_p_value" in data

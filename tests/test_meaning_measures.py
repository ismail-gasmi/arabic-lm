"""Tests for Arabic root meaning measures (Task 05-T1)."""

import json
from pathlib import Path
import numpy as np
import pytest

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MEANING_DIR = DATA_DIR / "meaning"


def test_root_gloss_tags_coverage_and_schema():
    tags_file = MEANING_DIR / "root_gloss_tags.json"
    assert tags_file.exists(), f"Missing {tags_file}"

    with open(tags_file, "r", encoding="utf-8") as f:
        records = json.load(f)

    assert len(records) > 2000, f"Expected >2000 roots, got {len(records)}"

    # Check top 95% roots coverage
    census_file = DATA_DIR / "census_full.json"
    with open(census_file, "r", encoding="utf-8") as f:
        census = json.load(f)

    root_counts = census["root_counts"]
    sorted_roots = sorted(root_counts.items(), key=lambda x: x[1], reverse=True)
    total_tokens = sum(root_counts.values())
    cum = 0
    top_95_roots = []
    for r, count in sorted_roots:
        cum += count
        top_95_roots.append(r)
        if cum >= 0.95 * total_tokens:
            break

    missing = [r for r in top_95_roots if r not in records]
    assert len(missing) == 0, f"Missing {len(missing)} top roots from 95% usage set: {missing[:5]}"

    # Verify schema of records
    sample_key = top_95_roots[0]
    sample = records[sample_key]
    assert "root" in sample
    assert "radicals" in sample
    assert "is_trilateral" in sample
    assert "is_strong" in sample
    assert "glosses" in sample
    assert "tags" in sample


def test_root_vectors_w2v_properties():
    vec_file = MEANING_DIR / "root_vectors_w2v.npz"
    if not vec_file.exists():
        pytest.skip("root_vectors_w2v.npz not generated yet")

    data = np.load(vec_file, allow_pickle=True)
    assert "roots" in data
    assert "vectors" in data
    assert "word_counts" in data
    assert "token_counts" in data

    vectors = data["vectors"]
    assert len(vectors.shape) == 2
    assert vectors.shape[1] == 100
    assert vectors.shape[0] > 1000

    # Vectors must be unit normalized
    norms = np.linalg.norm(vectors, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


def test_root_vectors_learned_properties():
    vec_file = MEANING_DIR / "root_vectors_learned.npz"
    if not vec_file.exists():
        pytest.skip("root_vectors_learned.npz not generated yet")

    data = np.load(vec_file, allow_pickle=True)
    assert "roots" in data
    assert "vectors" in data

    vectors = data["vectors"]
    assert len(vectors.shape) == 2
    assert vectors.shape[1] == 128
    assert vectors.shape[0] > 1000

    norms = np.linalg.norm(vectors, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)

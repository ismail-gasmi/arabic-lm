"""Tests for dataset splits generation and manifest integrity."""

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Set

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from splits import split_doc_ids, write_splits_and_deduplicate


def test_split_doc_ids_no_overlap():
    """Verify that split_doc_ids creates mutually exclusive splits with correct ratios."""
    doc_ids = [f"doc_{i:04d}" for i in range(1000)]
    train, dev, test = split_doc_ids(doc_ids, seed=13, train_ratio=0.90, dev_ratio=0.05)

    assert len(train) == 900
    assert len(dev) == 50
    assert len(test) == 50

    train_set = set(train)
    dev_set = set(dev)
    test_set = set(test)

    # Disjointness checks
    assert train_set.isdisjoint(dev_set), "Overlap between train and dev"
    assert train_set.isdisjoint(test_set), "Overlap between train and test"
    assert dev_set.isdisjoint(test_set), "Overlap between dev and test"
    assert len(train_set | dev_set | test_set) == 1000


def test_split_reproducibility():
    """Verify that identical seed produces identical document assignment."""
    doc_ids = [f"article_{i}" for i in range(250)]
    train1, dev1, test1 = split_doc_ids(doc_ids, seed=13)
    train2, dev2, test2 = split_doc_ids(doc_ids, seed=13)

    assert train1 == train2
    assert dev1 == dev2
    assert test1 == test2


def test_no_cross_split_line_leakage(tmp_path: Path):
    """Verify that exact-duplicate lines across splits are removed."""
    docs = {
        "doc1": ["هذا سطر تدريب فريد", "سطر مشترك بين التدريب والتقييم"],
        "doc2": ["سطر مشترك بين التدريب والتقييم", "سطر تقييم فريد"],
        "doc3": ["هذا سطر اختبار فريد", "سطر مشترك بين التدريب والتقييم"],
    }

    train_ids = ["doc1"]
    dev_ids = ["doc2"]
    test_ids = ["doc3"]

    seen_train: Set[str] = set()
    seen_dev: Set[str] = set()

    stats = write_splits_and_deduplicate(
        "test_source", docs, train_ids, dev_ids, test_ids, tmp_path, seen_train, seen_dev
    )

    with open(tmp_path / "train_test_source.txt", "r", encoding="utf-8") as f:
        train_lines = set(line.strip() for line in f)

    with open(tmp_path / "dev_test_source.txt", "r", encoding="utf-8") as f:
        dev_lines = set(line.strip() for line in f)

    with open(tmp_path / "test_test_source.txt", "r", encoding="utf-8") as f:
        test_lines = set(line.strip() for line in f)

    # Shared line must only be in train
    assert "سطر مشترك بين التدريب والتقييم" in train_lines
    assert "سطر مشترك بين التدريب والتقييم" not in dev_lines
    assert "سطر مشترك بين التدريب والتقييم" not in test_lines

    # Mutually exclusive line sets
    assert train_lines.isdisjoint(dev_lines)
    assert train_lines.isdisjoint(test_lines)
    assert dev_lines.isdisjoint(test_lines)


def test_manifest_file_disjoint(tmp_path: Path):
    """Verify that real splits_manifest.json contains no duplicate doc IDs across splits."""
    manifest_path = Path("projects/arabic-lm/results/splits_manifest.json")
    if not manifest_path.exists():
        return  # Skipped until manifest is generated

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for source in ["wiki", "tashkeela", "textbooks"]:
        if source in data:
            train = set(data[source]["train"])
            dev = set(data[source]["dev"])
            test = set(data[source]["test"])

            assert train.isdisjoint(dev), f"Leakage in {source} between train and dev"
            assert train.isdisjoint(test), f"Leakage in {source} between train and test"
            assert dev.isdisjoint(test), f"Leakage in {source} between dev and test"

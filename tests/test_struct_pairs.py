"""Unit tests for Structure Minimal Pairs (Task 11 B0).

Verifies data/gold/struct_pairs_dev.jsonl and data/gold/struct_pairs_check_50.tsv.
"""

import csv
import json
from pathlib import Path
import pytest

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "gold"
STRUCT_PAIRS_PATH = DATA_DIR / "struct_pairs_dev.jsonl"
CHECK_50_PATH = DATA_DIR / "struct_pairs_check_50.tsv"


def test_struct_pairs_counts_and_types():
    assert STRUCT_PAIRS_PATH.exists(), f"Missing {STRUCT_PAIRS_PATH}"
    items = []
    with open(STRUCT_PAIRS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))

    assert len(items) >= 1500, f"Expected >= 1500 items, got {len(items)}"

    counts = {}
    for it in items:
        t = it["type"]
        counts[t] = counts.get(t, 0) + 1

    assert counts.get("g1_al_gate", 0) >= 500, f"g1 count too low: {counts.get('g1_al_gate')}"
    assert counts.get("g2_gender_agreement", 0) >= 500, f"g2 count too low: {counts.get('g2_gender_agreement')}"
    assert counts.get("g3_jar_verb", 0) >= 500, f"g3 count too low: {counts.get('g3_jar_verb')}"


def test_struct_pairs_target_validity():
    with open(STRUCT_PAIRS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            it = json.loads(line)
            sentence = it["sentence"]
            target = it["target_word"]
            distractor = it["distractor"]
            idx = it["target_idx"]

            # Target never first word
            assert idx >= 1, f"Item {it['id']} has target_idx < 1: {idx}"

            words = sentence.split()
            assert idx < len(words), f"Item {it['id']} has target_idx out of range"
            assert words[idx] == target, f"Item {it['id']} words[{idx}]='{words[idx]}' != target='{target}'"
            assert distractor != target, f"Item {it['id']} distractor equals target"

            # Type specific checks
            if it["type"] == "g1_al_gate":
                assert target.startswith("ال"), f"g1 target must start with al: {target}"
                assert distractor == target[2:], f"g1 distractor must be target without al: {distractor} vs {target}"
            elif it["type"] == "g2_gender_agreement":
                if target.endswith("ة"):
                    assert distractor == target[:-1]
                else:
                    assert distractor == target + "ة"


def test_struct_pairs_check_50_sheet():
    assert CHECK_50_PATH.exists(), f"Missing {CHECK_50_PATH}"
    rows = []
    with open(CHECK_50_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            rows.append(row)

    assert len(rows) == 50, f"Expected 50 items in check sheet, got {len(rows)}"
    types = {r["type"] for r in rows}
    assert types == {"g1_al_gate", "g2_gender_agreement", "g3_jar_verb"}

"""
Schema and content tests for rules/pattern_meanings.yaml (Task 18 Step M1).
"""

from pathlib import Path
import pytest
import yaml

RULES_FILE = Path(__file__).resolve().parent.parent.parent.parent / "rules" / "pattern_meanings.yaml"
if not RULES_FILE.exists():
    RULES_FILE = Path(__file__).resolve().parent.parent / "rules" / "pattern_meanings.yaml"


@pytest.fixture(scope="module")
def pattern_rules():
    assert RULES_FILE.exists(), f"Missing pattern_meanings.yaml at {RULES_FILE}"
    with open(RULES_FILE, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data


def test_pattern_rules_count(pattern_rules):
    assert isinstance(pattern_rules, list), "YAML root must be a list"
    assert len(pattern_rules) == 150, f"Expected exactly 150 patterns, found {len(pattern_rules)}"


def test_unique_pattern_ids(pattern_rules):
    ids = [r["id"] for r in pattern_rules]
    assert len(ids) == len(set(ids)), f"Duplicate pattern IDs found: {len(ids)} vs {len(set(ids))}"
    unv = [r["unvowelled"] for r in pattern_rules]
    assert len(unv) == len(set(unv)), f"Duplicate unvowelled patterns found: {len(unv)} vs {len(set(unv))}"


def test_pattern_required_fields(pattern_rules):
    for r in pattern_rules:
        r_id = r.get("id", "UNKNOWN")
        assert "unvowelled" in r and len(r["unvowelled"].strip()) > 0, f"Rule {r_id} missing unvowelled"
        assert "name_ar" in r and len(r["name_ar"].strip()) > 0, f"Rule {r_id} missing name_ar"
        assert "vowelled_patterns" in r and isinstance(r["vowelled_patterns"], list) and len(r["vowelled_patterns"]) > 0, (
            f"Rule {r_id} missing vowelled_patterns"
        )
        assert "function" in r and len(r["function"].strip()) > 0, f"Rule {r_id} missing function"
        assert "example" in r and len(r["example"].strip()) > 0, f"Rule {r_id} missing example"
        assert "source" in r and len(r["source"].strip()) > 0, f"Rule {r_id} missing source"
        assert ("Ryding" in r["source"] or "al-Ghalayini" in r["source"]), f"Rule {r_id} citation missing authoritative source: {r['source']}"
        assert "reviewed_by_ismail" in r and isinstance(r["reviewed_by_ismail"], bool), f"Rule {r_id} missing reviewed_by_ismail flag"
        assert r["reviewed_by_ismail"] is False, f"Rule {r_id} must start with reviewed_by_ismail=False"

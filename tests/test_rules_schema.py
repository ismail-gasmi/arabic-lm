"""
Schema validation tests for rule inventories:
  - rules/jar.yaml
  - rules/al_gate.yaml
  - rules/zarf_idafa.yaml
"""

from pathlib import Path
import pytest
import yaml

RULES_DIR = Path(__file__).resolve().parent.parent / "rules"


@pytest.fixture(scope="module")
def loaded_rules():
    jar_file = RULES_DIR / "jar.yaml"
    al_gate_file = RULES_DIR / "al_gate.yaml"
    zarf_file = RULES_DIR / "zarf_idafa.yaml"

    assert jar_file.exists(), f"Missing jar.yaml at {jar_file}"
    assert al_gate_file.exists(), f"Missing al_gate.yaml at {al_gate_file}"
    assert zarf_file.exists(), f"Missing zarf_idafa.yaml at {zarf_file}"

    with open(jar_file, "r", encoding="utf-8") as f:
        jar_rules = yaml.safe_load(f)
    with open(al_gate_file, "r", encoding="utf-8") as f:
        al_gate_rules = yaml.safe_load(f)
    with open(zarf_file, "r", encoding="utf-8") as f:
        zarf_rules = yaml.safe_load(f)

    return {
        "jar": jar_rules,
        "al_gate": al_gate_rules,
        "zarf_idafa": zarf_rules,
    }


def test_unique_rule_ids(loaded_rules):
    all_ids = []
    for category, rules in loaded_rules.items():
        assert isinstance(rules, list), f"{category} must be a list of rule entries"
        for rule in rules:
            assert "id" in rule, f"Rule missing 'id': {rule}"
            all_ids.append(rule["id"])

    assert len(all_ids) == len(set(all_ids)), f"Duplicate rule IDs found: {all_ids}"


def test_common_required_fields(loaded_rules):
    for category, rules in loaded_rules.items():
        for rule in rules:
            r_id = rule["id"]
            # Every rule must have non-empty id, name_ar, source, example, reviewed_by_ismail
            assert isinstance(rule.get("name_ar"), str) and len(rule["name_ar"].strip()) > 0, (
                f"Rule {r_id} in {category} missing name_ar"
            )
            assert isinstance(rule.get("source"), str) and len(rule["source"].strip()) > 0, (
                f"Rule {r_id} in {category} missing source citation"
            )
            assert "al-Ghalayini" in rule["source"] or "Ryding" in rule["source"] or "textbook" in rule["source"], (
                f"Rule {r_id} citation must reference an authoritative source: {rule['source']}"
            )
            assert isinstance(rule.get("example"), str) and len(rule["example"].strip()) > 0, (
                f"Rule {r_id} in {category} missing example"
            )
            assert "reviewed_by_ismail" in rule, f"Rule {r_id} missing reviewed_by_ismail flag"
            assert isinstance(rule["reviewed_by_ismail"], bool)


def test_jar_schema(loaded_rules):
    jar_rules = loaded_rules["jar"]
    assert len(jar_rules) >= 14, f"Expected at least 14 jar rules, got {len(jar_rules)}"

    core_expected = {"jar_min", "jar_ila", "jar_an", "jar_ala", "jar_fi", "jar_bi", "jar_li", "jar_ka", "jar_hatta"}
    found_ids = {r["id"] for r in jar_rules}
    assert core_expected.issubset(found_ids), f"Missing core jar rules: {core_expected - found_ids}"

    for rule in jar_rules:
        r_id = rule["id"]
        assert "forms" in rule and isinstance(rule["forms"], list) and len(rule["forms"]) > 0
        assert rule.get("attachment") in ["separate", "clitic_prefix"], f"Invalid attachment in {r_id}"
        assert "governs" in rule and len(rule["governs"].strip()) > 0
        assert "marking" in rule and isinstance(rule["marking"], dict)
        assert "standard" in rule["marking"]
        assert "traps" in rule and isinstance(rule["traps"], list) and len(rule["traps"]) > 0


def test_al_gate_schema(loaded_rules):
    al_rules = loaded_rules["al_gate"]
    assert len(al_rules) >= 4, f"Expected at least 4 al_gate rules, got {len(al_rules)}"

    expected_ids = {"al_idafa_def", "al_naat_def", "al_naat_indef", "al_mubtada_khabar"}
    found_ids = {r["id"] for r in al_rules}
    assert expected_ids.issubset(found_ids), f"Missing core al_gate rules: {expected_ids - found_ids}"

    for rule in al_rules:
        r_id = rule["id"]
        assert "structure" in rule and len(rule["structure"]) > 0
        assert "case_effect" in rule and len(rule["case_effect"]) > 0
        assert "signals" in rule and isinstance(rule["signals"], list) and len(rule["signals"]) > 0


def test_zarf_idafa_schema(loaded_rules):
    zarf_rules = loaded_rules["zarf_idafa"]
    expected_zarf = {
        "zarf_fawqa", "zarf_tahta", "zarf_inda", "zarf_bada", "zarf_qabla",
        "zarf_bayna", "zarf_maa", "zarf_duna", "zarf_hawla", "zarf_amama",
        "zarf_khalfa", "zarf_laday"
    }
    found_ids = {r["id"] for r in zarf_rules}
    assert expected_zarf.issubset(found_ids), f"Missing expected zarf rules: {expected_zarf - found_ids}"

    for rule in zarf_rules:
        r_id = rule["id"]
        assert "forms" in rule and isinstance(rule["forms"], list) and len(rule["forms"]) > 0
        assert "governs" in rule and len(rule["governs"].strip()) > 0
        assert "marking" in rule and isinstance(rule["marking"], dict)
        assert "traps" in rule and isinstance(rule["traps"], list)

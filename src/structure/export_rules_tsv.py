"""Export all grammatical rule inventories to data/gold/rules_review_ismail.tsv.

Reads the authoritative YAML rules and compiles a unified review TSV for Ismail,
preserving existing review comments and status while incorporating newly added rules.
"""

from __future__ import annotations

import csv
import pathlib
import sys
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
RULES_DIR = PROJECT_ROOT / "rules"

OUTPUT_PATHS = [
    PROJECT_ROOT / "data" / "gold" / "rules_review_ismail.tsv",
    REPO_ROOT / "data" / "gold" / "rules_review_ismail.tsv",
]

YAML_FILES = [
    "jar.yaml",
    "al_gate.yaml",
    "zarf_idafa.yaml",
    "nawasikh.yaml",
    "rabt.yaml",
    "adawat_fil.yaml",
]


def load_existing_tsv(path: pathlib.Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    entries = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if "id" in row:
                entries[row["id"]] = row
    return entries


def export_rules_tsv() -> None:
    # Read existing TSV annotations if available
    existing = {}
    for p in OUTPUT_PATHS:
        if p.exists():
            existing = load_existing_tsv(p)
            break

    rows = []
    seen_ids = set()

    for yaml_filename in YAML_FILES:
        yaml_path = RULES_DIR / yaml_filename
        if not yaml_path.exists():
            print(f"Warning: {yaml_path} not found")
            continue
        with open(yaml_path, "r", encoding="utf-8") as f:
            rules = yaml.safe_load(f) or []

        for rule in rules:
            rule_id = rule.get("id")
            if not rule_id or rule_id in seen_ids:
                continue
            seen_ids.add(rule_id)

            name_ar = rule.get("name_ar", "")
            example = (
                rule.get("example")
                or rule.get("example_clause_level")
                or rule.get("example_phrase_level")
                or ""
            )
            plain_desc = rule.get("plain_description", "")

            # If existing entry has details, preserve them
            if rule_id in existing:
                prev = existing[rule_id]
                name_ar = prev.get("name_ar", name_ar)
                plain_desc = prev.get("plain_description", plain_desc)
                example = prev.get("example", example)
                ismail_ok = prev.get("ismail_ok", "false")
                ismail_note = prev.get("ismail_note", "")
            else:
                ismail_ok = "false"
                ismail_note = ""

            rows.append({
                "id": rule_id,
                "name_ar": name_ar,
                "plain_description": plain_desc,
                "example": example,
                "ismail_ok": ismail_ok,
                "ismail_note": ismail_note,
            })

    for out_path in OUTPUT_PATHS:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["id", "name_ar", "plain_description", "example", "ismail_ok", "ismail_note"],
                delimiter="\t",
                lineterminator="\n",
            )
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        print(f"Exported {len(rows)} rules to {out_path}")


if __name__ == "__main__":
    export_rules_tsv()

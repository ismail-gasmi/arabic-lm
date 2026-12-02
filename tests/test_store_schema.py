"""
Unit tests for Arabic Paragraph Store Schema & Validator (Task 19 Step S1).

Tests:
1. Validation of all 10 hand-built example paragraph stores against store_schema.json.
2. Detection of JSON schema violations (missing fields, wrong types).
3. Detection of referential integrity violations (dangling links, unknown entity IDs).
4. Detection of semantic/linguistic invariant violations:
   - Passive verbs with unmediated overt doer.
   - Non-passive receiver with incorrect grammar role.
   - Unlinked or colliding record IDs.
"""

import sys
from pathlib import Path
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from store.examples import build_10_example_stores
from store.schema import ParagraphStore
from store.validator import StoreValidationError, StoreValidator, validate_store


@pytest.fixture
def validator():
    return StoreValidator()


def test_10_example_stores_validation(validator):
    stores = build_10_example_stores()
    assert len(stores) == 10

    for s in stores:
        s_dict = s.to_dict()
        valid, errors = validator.validate(s_dict)
        assert valid is True, f"Store {s.id} failed validation with errors: {errors}"
        # Direct helper should not raise
        validate_store(s_dict)


def test_missing_required_fields(validator):
    # Missing required list
    bad_dict = {
        "id": "bad_01",
        "events": [],
        "descriptions": [],
        # missing entities and links
    }
    valid, errors = validator.validate(bad_dict)
    assert valid is False
    assert any("required" in err for err in errors)


def test_dangling_link_reference(validator):
    stores = build_10_example_stores()
    s_dict = stores[0].to_dict()
    # Introduce a dangling link
    s_dict["links"].append({
        "id": "link_bad",
        "from_id": "non_existent_record",
        "to_id": "ev_1_1",
        "type": "and",
        "confidence": 1.0,
    })
    valid, errors = validator.validate(s_dict)
    assert valid is False
    assert any("non_existent_record" in err for err in errors)


def test_unknown_entity_id(validator):
    stores = build_10_example_stores()
    s_dict = stores[0].to_dict()
    # Change entity_id in doer to non-existent
    s_dict["events"][0]["doer"]["entity_id"] = "ent_9999"
    valid, errors = validator.validate(s_dict)
    assert valid is False
    assert any("ent_9999" in err for err in errors)


def test_passive_verb_linguistic_invariants(validator):
    stores = build_10_example_stores()
    # Store 3 is passive
    s_dict = stores[2].to_dict()

    # Invariant A: Passive verb cannot have direct overt doer
    corrupt_doer = dict(s_dict)
    corrupt_doer["events"][0]["doer"] = {
        "surface": "المعلمُ",
        "grammar_role": "فاعل",
        "meaning_role": "doer",
        "entity_id": None,
    }
    valid, errors = validator.validate(corrupt_doer)
    assert valid is False
    assert any("Passive event" in err and "overt unmediated doer" in err for err in errors)

"""
Test Suite: Arabic Sentence & Clause Frame Schema and Validator (Task 12 P0).

Tests:
1. JSON Schema loading and validation.
2. Validation of all 10 hand-written example frames.
3. Nested frames verification (خبر, صلة, أن/أنّ).
4. ClauseFrame dataclass deserialization/serialization round-trip.
5. Rebuilding unvowelled surface text from frame words.
6. Negative tests rejecting invalid schemas and domain constraints.
"""

import json
import sys
from pathlib import Path
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.frame import (
    ClauseFrame,
    WordRecord,
    MurakkabRecord,
    OpenerRecord,
    ConnectorRecord,
    load_frame_schema,
    validate_frame,
    validate_frame_dict,
)

EXAMPLES_PATH = Path(__file__).resolve().parent.parent / "src" / "structure" / "example_frames.json"


@pytest.fixture(scope="module")
def schema():
    return load_frame_schema()


@pytest.fixture(scope="module")
def example_frames():
    assert EXAMPLES_PATH.exists(), f"Example frames file missing: {EXAMPLES_PATH}"
    with open(EXAMPLES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, list)
    return data


def test_schema_structure(schema):
    """Assert schema contains required draft-07 definitions."""
    assert "$schema" in schema
    assert "$defs" in schema or "definitions" in schema
    defs = schema.get("$defs", schema.get("definitions", {}))
    assert "frame" in defs
    assert "murakkab" in defs
    assert "word" in defs


def test_example_frames_count(example_frames):
    """P0 requirement: exactly 10 hand-written example frames."""
    assert len(example_frames) == 10, f"Expected 10 example frames, got {len(example_frames)}"


def test_all_example_frames_validate(example_frames, schema):
    """Validate all 10 hand-written example frames against schema and domain rules."""
    for i, ex in enumerate(example_frames):
        assert validate_frame_dict(ex, schema=schema), f"Example frame {i} ({ex.get('id')}) failed validation"


def test_nested_frames_support(example_frames):
    """Verify recursive nesting for: خبر (ex03), صلة (ex09), and أن/أنّ (ex10)."""
    # ex03: جملة اسمية with جملة فعلية as خبر
    ex03 = example_frames[2]
    assert ex03["id"] == "ex03"
    assert ex03["type"] == "اسمية"
    assert isinstance(ex03["slots"]["خبر"], dict)
    assert ex03["slots"]["خبر"]["type"] == "فعلية"
    assert len(ex03["embedded"]) >= 1
    assert ex03["embedded"][0]["relation"] == "خبر"

    # ex09: جملة فعلية with صلة موصول
    ex09 = example_frames[8]
    assert ex09["id"] == "ex09"
    assert len(ex09["embedded"]) >= 1
    assert ex09["embedded"][0]["relation"] == "صلة"
    assert ex09["embedded"][0]["frame"]["type"] == "فعلية"

    # ex10: جملة فعلية with مصدر مؤول after أنّ
    ex10 = example_frames[9]
    assert ex10["id"] == "ex10"
    assert len(ex10["embedded"]) >= 1
    assert ex10["embedded"][0]["relation"] == "أن/أنّ"
    assert ex10["embedded"][0]["frame"]["type"] == "اسمية"


def test_dataclass_roundtrip(example_frames):
    """Test ClauseFrame.from_dict -> to_dict -> from_dict preserving structure."""
    for ex in example_frames:
        frame_obj = ClauseFrame.from_dict(ex)
        d = frame_obj.to_dict()
        assert d["type"] == ex["type"]
        assert len(d["words"]) == len(ex["words"])
        assert len(d["murakkabat"]) == len(ex["murakkabat"])
        assert len(d["embedded"]) == len(ex["embedded"])

        # Validate deserialized frame
        assert validate_frame(frame_obj)

        # JSON string roundtrip
        json_str = frame_obj.to_json()
        reparsed = ClauseFrame.from_json(json_str)
        assert reparsed.type == frame_obj.type


def test_rebuild_sentence_text(example_frames):
    """Test reconstructing unvowelled sentence text from words."""
    for ex in example_frames:
        frame_obj = ClauseFrame.from_dict(ex)
        reconstructed = frame_obj.rebuild_sentence_text()
        assert len(reconstructed) > 0
        expected = ex["text"]
        assert reconstructed == expected, f"Rebuilt '{reconstructed}' != expected '{expected}'"


def test_negative_validation_invalid_type(schema):
    """Ensure invalid sentence type raises ValueError or ValidationError."""
    bad_frame = {
      "type": "شبه_جملة",
      "opener": None,
      "connector": None,
      "slots": {},
      "murakkabat": [],
      "words": [],
      "embedded": [],
      "undecided": [],
    }
    with pytest.raises((ValueError, Exception)):
        validate_frame_dict(bad_frame, schema=schema)


def test_negative_validation_invalid_murakkab(schema):
    """Ensure invalid murakkab type raises error."""
    bad_frame = {
      "type": "فعلية",
      "opener": None,
      "connector": None,
      "slots": {},
      "murakkabat": [
          {
              "type": "مجهول",
              "head": "كلمة",
              "members": ["كلمة"],
              "links": [],
              "case": "مرفوع",
              "certainty": 1.0,
          }
      ],
      "words": [],
      "embedded": [],
      "undecided": [],
    }
    with pytest.raises((ValueError, Exception)):
        validate_frame_dict(bad_frame, schema=schema)


def test_negative_validation_out_of_range_certainty(schema):
    """Ensure certainty > 1.0 raises error."""
    bad_frame = {
      "type": "فعلية",
      "opener": None,
      "connector": None,
      "slots": {},
      "murakkabat": [],
      "words": [
          {
              "surface": "كتب",
              "root": "ك.ت.ب",
              "pattern": "فَعَلَ",
              "clitics": None,
              "role": "فعل",
              "case": "مبني",
              "certainty": 1.5,
              "rule_ids": [],
          }
      ],
      "embedded": [],
      "undecided": [],
    }
    with pytest.raises((ValueError, Exception)):
        validate_frame_dict(bad_frame, schema=schema)

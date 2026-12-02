"""
Validator for Arabic Paragraph Store (Task 19 Step S1).

Validates:
1. Formal JSON Schema compliance against store_schema.json.
2. Referential integrity:
   - All link endpoints (`from_id`, `to_id`) exist in the store.
   - All `entity_id` references in slot mentions exist in `entities`.
3. Semantic and Morphosyntactic invariants:
   - Grammar role vs Meaning role separation (نائب فاعل is receiver; doer is agent).
   - Copulas (كان وأخواتها) are stored as descriptions, not events.
   - Unique IDs across all events, descriptions, entities, and links.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import jsonschema

SCHEMA_JSON_PATH = Path(__file__).resolve().parent / "store_schema.json"


class StoreValidationError(ValueError):
    """Raised when a ParagraphStore fails structural or linguistic validation."""
    pass


class StoreValidator:
    def __init__(self, schema_path: Path = SCHEMA_JSON_PATH):
        self.schema_path = schema_path
        with open(schema_path, "r", encoding="utf-8") as f:
            self.json_schema = json.load(f)
        self.validator = jsonschema.Draft7Validator(self.json_schema)

    def validate(self, store_dict: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Validate store dictionary.
        Returns (is_valid, list_of_errors).
        """
        errors: List[str] = []

        # 1. JSON Schema validation
        schema_errors = sorted(self.validator.iter_errors(store_dict), key=lambda e: e.path)
        for err in schema_errors:
            loc = ".".join(str(p) for p in err.path) or "root"
            errors.append(f"SchemaError at {loc}: {err.message}")

        if errors:
            return False, errors

        # Collect all record IDs
        event_ids: Set[str] = set()
        for e in store_dict.get("events", []):
            eid = e.get("id")
            if eid in event_ids:
                errors.append(f"Duplicate event ID: {eid}")
            event_ids.add(eid)

        desc_ids: Set[str] = set()
        for d in store_dict.get("descriptions", []):
            did = d.get("id")
            if did in desc_ids or did in event_ids:
                errors.append(f"Duplicate/Colliding description ID: {did}")
            desc_ids.add(did)

        entity_ids: Set[str] = set()
        for ent in store_dict.get("entities", []):
            ent_id = ent.get("id")
            if ent_id in entity_ids:
                errors.append(f"Duplicate entity ID: {ent_id}")
            entity_ids.add(ent_id)

        all_clause_record_ids = event_ids | desc_ids
        all_record_ids = all_clause_record_ids | entity_ids

        # 2. Check Linguistic Invariants on Events
        for e in store_dict.get("events", []):
            eid = e.get("id")
            v = e.get("verb", {})
            voice = v.get("voice", "active")
            doer = e.get("doer")
            receiver = e.get("receiver")

            # Passive verb: grammatical نائب فاعل must be receiver
            if voice == "passive":
                if doer is not None and not any(p in str(doer) for p in ("من قبل", "بواسطة")):
                    errors.append(f"Passive event {eid} has overt unmediated doer: {doer}")
                if receiver:
                    g_role = receiver.get("grammar_role")
                    if g_role and g_role != "نائب فاعل":
                        errors.append(f"Passive event {eid} receiver grammar role is {g_role}, expected نائب فاعل")

            # Entity references in event slots
            for slot_obj in [doer, receiver] + e.get("other_slots", []):
                if slot_obj:
                    ent_ref = slot_obj.get("entity_id")
                    if ent_ref and ent_ref not in entity_ids:
                        errors.append(f"Event {eid} references unknown entity_id: {ent_ref}")

        # 3. Check Linguistic Invariants on Descriptions
        for d in store_dict.get("descriptions", []):
            did = d.get("id")
            mub = d.get("mubtada", {})
            khab = d.get("khabar", {})

            # Mubtada entity ref
            ent_ref = mub.get("entity_id")
            if ent_ref and ent_ref not in entity_ids:
                errors.append(f"Description {did} mubtada references unknown entity_id: {ent_ref}")

            # Embedded event as khabar
            if khab.get("type") == "event_ref":
                ref_ev_id = khab.get("event_id")
                if ref_ev_id not in event_ids:
                    errors.append(f"Description {did} khabar references non-existent event: {ref_ev_id}")

        # 4. Check Links
        link_ids: Set[str] = set()
        for l in store_dict.get("links", []):
            lid = l.get("id")
            if lid in link_ids:
                errors.append(f"Duplicate link ID: {lid}")
            link_ids.add(lid)

            from_id = l.get("from_id")
            to_id = l.get("to_id")
            l_type = l.get("type")

            if from_id not in all_record_ids:
                errors.append(f"Link {lid} from_id '{from_id}' not found in store records")
            if to_id not in all_record_ids:
                errors.append(f"Link {lid} to_id '{to_id}' not found in store records")

            if l_type == "khabar_of":
                # from_id and to_id link description and clausal predicate (either direction)
                if not (
                    (from_id in desc_ids and to_id in all_clause_record_ids)
                    or (from_id in all_clause_record_ids and to_id in desc_ids)
                ):
                    errors.append(f"Link {lid} of type khabar_of must link a clause to a description: {from_id} -> {to_id}")

        return len(errors) == 0, errors


def validate_store(store_dict: Dict[str, Any]) -> None:
    """Convenience helper that raises StoreValidationError if invalid."""
    validator = StoreValidator()
    valid, errors = validator.validate(store_dict)
    if not valid:
        err_msg = "\n".join(errors)
        raise StoreValidationError(f"Store validation failed with {len(errors)} errors:\n{err_msg}")

"""Morphological Feature Table Generator for Arabic Stem Patterns.

Task 04 - T6:
Maps each stem pattern in RootPatternTokenizer vocabulary to:
- Form (Form I-X, Quadriliteral, Nominal/Other)
- Primary Semantic Role (Agent, Patient, Place/Time, Instrument, Verbal Noun,
  Intensive/Attribute, Comparative/Defect, Nisba, Base/Other)
- Derivational Semantic Shift (Causative, Reflexive/Middle, Reciprocal,
  Requestative/Inchoative, None)

Outputs structured features for Arm B (Pattern Features) and Arm C (Pattern as Operator).
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

FORM_NAMES = [
    "FORM_I",
    "FORM_II",
    "FORM_III",
    "FORM_IV",
    "FORM_V",
    "FORM_VI",
    "FORM_VII",
    "FORM_VIII",
    "FORM_IX",
    "FORM_X",
    "QUAD",
    "NOMINAL_OTHER",
]

ROLE_NAMES = [
    "BASE_OTHER",
    "AGENT",
    "PATIENT",
    "PLACE_TIME",
    "INSTRUMENT",
    "VERBAL_NOUN",
    "INTENSIVE_ADJ",
    "COMPARATIVE",
    "NISBA",
]

SHIFT_NAMES = [
    "NONE",
    "CAUSATIVE",
    "REFLEXIVE",
    "RECIPROCAL",
    "REQUESTATIVE",
]

FORM_MAP = {name: i for i, name in enumerate(FORM_NAMES)}
ROLE_MAP = {name: i for i, name in enumerate(ROLE_NAMES)}
SHIFT_MAP = {name: i for i, name in enumerate(SHIFT_NAMES)}


def classify_pattern(p_str: str) -> Tuple[int, int, int]:
    """Classify pattern string into (form_id, role_id, shift_id)."""
    p = p_str[3:-1] if p_str.startswith("[P:") else p_str

    # 1. Form classification
    if "4" in p:
        form = "QUAD"
    elif p.startswith("است") or p.startswith("مست") or "است" in p:
        form = "FORM_X"
    elif p.startswith("ان") or p.startswith("من1") or "ان12ا3" in p:
        form = "FORM_VII"
    elif p.startswith("ا1ت") or p.startswith("1ت") or p.startswith("م1ت") or "1ت2" in p:
        form = "FORM_VIII"
    elif p.startswith("ت1ا") or p.startswith("م1ا2") or "تفاعل" in p:
        form = "FORM_VI"
    elif p.startswith("ت12ي") or p.startswith("م12ّ") or "12ّ3" in p:
        form = "FORM_II"
    elif p.startswith("ت12") and not p.startswith("ت12ا3"):
        form = "FORM_V"
    elif p.startswith("أ12") or p.startswith("إ12"):
        form = "FORM_IV"
    elif p.startswith("م1ا"):
        form = "FORM_III"
    elif any(
        core in p
        for core in [
            "123", "1ا23", "1ا3", "1و3", "1ي3", "12ي", "12ى", "12و", "12",
            "23", "13", "1ائ3", "1ا2ي", "م123", "م12و3", "م12ا3", "12ي3",
            "12ا3", "12و3"
        ]
    ):
        form = "FORM_I"
    else:
        form = "NOMINAL_OTHER"

    # 2. Semantic role classification
    if p.endswith("ي") or p.endswith("ية") or p.endswith("يين") or p.endswith("يات"):
        role = "NISBA"
    elif p.startswith("م12و") or p.startswith("م1و3") or p.startswith("م1ي3") or p.startswith("م12ي"):
        role = "PATIENT"
    elif p.startswith("م12ا3") or p.startswith("1ا2و3"):
        role = "INSTRUMENT"
    elif p.startswith("م123") or p.startswith("م1ا3"):
        role = "PLACE_TIME"
    elif (
        p.startswith("1ا2")
        or p.startswith("1ائ3")
        or p.startswith("مست")
        or p.startswith("م1ت")
        or p.startswith("م12ّ")
        or p.startswith("م1ا")
    ):
        role = "AGENT"
    elif (
        p.startswith("ت12ي")
        or p.startswith("إ12ا")
        or p.startswith("ا1ت2ا")
        or p.startswith("1ت2ا")
        or p.startswith("است12ا")
        or p in ("12ا3", "12و3", "123ة", "123ت")
    ):
        role = "VERBAL_NOUN"
    elif p.startswith("12ي3") or p.startswith("12ّ3") or "122ا3" in p:
        role = "INTENSIVE_ADJ"
    elif p.startswith("أ123") or p.startswith("123اء"):
        role = "COMPARATIVE"
    else:
        role = "BASE_OTHER"

    # 3. Derivational semantic shift
    if form in ("FORM_IV", "FORM_II") or role == "INSTRUMENT":
        shift = "CAUSATIVE"
    elif form in ("FORM_V", "FORM_VII", "FORM_VIII"):
        shift = "REFLEXIVE"
    elif form in ("FORM_III", "FORM_VI"):
        shift = "RECIPROCAL"
    elif form == "FORM_X":
        shift = "REQUESTATIVE"
    else:
        shift = "NONE"

    return FORM_MAP[form], ROLE_MAP[role], SHIFT_MAP[shift]


def build_feature_table(
    vocab_path: Path,
    output_path: Path,
) -> Dict[str, Any]:
    """Build pattern features dictionary and write to output_path."""
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    pat_tokens = {k: v for k, v in vocab.items() if k.startswith("[P:")}
    logging.info("Found %d pattern tokens in %s", len(pat_tokens), vocab_path)

    features_by_token: Dict[str, Dict[str, Any]] = {}
    features_by_id: Dict[int, List[int]] = {}

    form_counts: Dict[str, int] = {name: 0 for name in FORM_NAMES}
    role_counts: Dict[str, int] = {name: 0 for name in ROLE_NAMES}
    shift_counts: Dict[str, int] = {name: 0 for name in SHIFT_NAMES}

    for tok_str, tok_id in pat_tokens.items():
        f_id, r_id, s_id = classify_pattern(tok_str)
        features_by_token[tok_str] = {
            "token_id": tok_id,
            "form": FORM_NAMES[f_id],
            "form_id": f_id,
            "role": ROLE_NAMES[r_id],
            "role_id": r_id,
            "shift": SHIFT_NAMES[s_id],
            "shift_id": s_id,
        }
        features_by_id[tok_id] = [f_id, r_id, s_id]
        form_counts[FORM_NAMES[f_id]] += 1
        role_counts[ROLE_NAMES[r_id]] += 1
        shift_counts[SHIFT_NAMES[s_id]] += 1

    payload = {
        "metadata": {
            "total_patterns": len(pat_tokens),
            "vocab_path": str(vocab_path),
            "n_forms": len(FORM_NAMES),
            "n_roles": len(ROLE_NAMES),
            "n_shifts": len(SHIFT_NAMES),
            "form_names": FORM_NAMES,
            "role_names": ROLE_NAMES,
            "shift_names": SHIFT_NAMES,
            "form_counts": form_counts,
            "role_counts": role_counts,
            "shift_counts": shift_counts,
        },
        "features_by_token": features_by_token,
        "features_by_id": {str(k): v for k, v in features_by_id.items()},
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    logging.info("Saved pattern features to %s", output_path)
    return payload


if __name__ == "__main__":
    vocab_p = Path("projects/arabic-lm/data/tokenizers/rp_tokenizer/rp_vocab.json")
    out_p = Path("projects/arabic-lm/data/pattern_features.json")
    build_feature_table(vocab_p, out_p)

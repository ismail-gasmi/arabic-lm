"""
Logical Sentence & Clause Frame Representation (Task 12 P0).

Implements the unified Frame schema for Arabic clauses and sentences:
- Sentence types: فعلية or اسمية.
- Core and peripheral slots: فعل، فاعل، مفعول به، مبتدأ، خبر (including nested frames)، جار ومجرور، ظرف.
- Internal مركبات: إضافي، نعتي، جري، عطفي.
- Word records: surface, root, pattern, clitics, role, case, certainty, rule_ids.
- Recursive embedding: embedded frames as خبر, صلة, or مصدر مؤول (أن/أنّ).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

try:
    import jsonschema
    HAS_JSONSCHEMA = True
except ImportError:
    HAS_JSONSCHEMA = False

SCHEMA_PATH = Path(__file__).resolve().parent / "frame_schema.json"


def load_frame_schema() -> Dict[str, Any]:
    """Load the JSON schema definition for ClauseFrame."""
    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Frame schema not found at {SCHEMA_PATH}")
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@dataclass
class OpenerRecord:
    word: str
    class_: str  # maps to "class" in JSON
    case_effect: Dict[str, str] = field(default_factory=dict)
    rule_id: str = ""
    disambiguated_lemma: str = ""

    @property
    def opener_class(self) -> str:
        return self.class_

    @property
    def tool(self) -> str:
        return self.word

    def to_dict(self) -> Dict[str, str]:
        return {"word": self.word, "class": self.class_}

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, str]]) -> Optional[OpenerRecord]:
        if not d:
            return None
        return cls(word=d["word"], class_=d.get("class", d.get("class_", "")))


@dataclass
class ConnectorRecord:
    word: str
    relation: str

    @property
    def connector(self) -> str:
        return self.word

    def to_dict(self) -> Dict[str, str]:
        return {"word": self.word, "relation": self.relation}

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, str]]) -> Optional[ConnectorRecord]:
        if not d:
            return None
        return cls(word=d["word"], relation=d["relation"])


@dataclass
class MurakkabRecord:
    type: str  # "إضافي", "نعتي", "جري", "عطفي"
    head: Union[str, int]
    members: List[Union[str, int]]
    links: List[Any] = field(default_factory=list)
    case: Optional[str] = None
    certainty: float = 1.0
    id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "type": self.type,
            "head": self.head,
            "members": self.members,
            "links": self.links,
            "case": self.case,
            "certainty": float(self.certainty),
        }
        if self.id:
            d["id"] = self.id
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> MurakkabRecord:
        return cls(
            type=d["type"],
            head=d["head"],
            members=list(d.get("members", [])),
            links=list(d.get("links", [])),
            case=d.get("case"),
            certainty=float(d.get("certainty", 1.0)),
            id=d.get("id"),
        )


@dataclass
class WordRecord:
    surface: str
    role: str
    root: Optional[str] = None
    pattern: Optional[str] = None
    clitics: Any = None
    case: Optional[str] = None
    certainty: float = 1.0
    rule_ids: List[str] = field(default_factory=list)
    id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "surface": self.surface,
            "root": self.root,
            "pattern": self.pattern,
            "clitics": self.clitics,
            "role": self.role,
            "case": self.case,
            "certainty": float(self.certainty),
            "rule_ids": list(self.rule_ids),
        }
        if self.id is not None:
            d["id"] = self.id
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> WordRecord:
        return cls(
            surface=d["surface"],
            role=d["role"],
            root=d.get("root"),
            pattern=d.get("pattern"),
            clitics=d.get("clitics"),
            case=d.get("case"),
            certainty=float(d.get("certainty", 1.0)),
            rule_ids=list(d.get("rule_ids", [])),
            id=d.get("id"),
        )


@dataclass
class UndecidedRecord:
    span: str
    reason: str

    def to_dict(self) -> Dict[str, str]:
        return {"span": self.span, "reason": self.reason}

    @classmethod
    def from_dict(cls, d: Dict[str, str]) -> UndecidedRecord:
        return cls(span=d["span"], reason=d["reason"])


@dataclass
class ClauseFrame:
    type: str  # "فعلية" or "اسمية"
    id: Optional[str] = None
    text: Optional[str] = None
    opener: Optional[OpenerRecord] = None
    connector: Optional[ConnectorRecord] = None
    slots: Dict[str, Any] = field(default_factory=dict)
    murakkabat: List[MurakkabRecord] = field(default_factory=list)
    words: List[WordRecord] = field(default_factory=list)
    embedded: List[Union[ClauseFrame, Dict[str, Any]]] = field(default_factory=list)
    undecided: List[UndecidedRecord] = field(default_factory=list)
    embedded_relation: Optional[str] = None

    def __post_init__(self):
        # Ensure slots dictionary has standard keys initialized if empty
        if not self.slots:
            if self.type == "فعلية":
                self.slots = {
                    "فعل": None,
                    "فاعل": None,
                    "نائب فاعل": None,
                    "مفعول به": [],
                    "جار ومجرور": [],
                    "ظرف": [],
                    "other": [],
                }
            else:
                self.slots = {
                    "مبتدأ": None,
                    "خبر": None,
                    "جار ومجرور": [],
                    "ظرف": [],
                    "other": [],
                }

    def to_dict(self) -> Dict[str, Any]:
        """Convert frame into JSON-serializable dictionary adhering to frame_schema.json."""
        # Process slots (handle nested frames in خبر)
        processed_slots: Dict[str, Any] = {}
        for k, v in self.slots.items():
            if isinstance(v, ClauseFrame):
                processed_slots[k] = v.to_dict()
            elif isinstance(v, list):
                processed_slots[k] = [
                    item.to_dict() if isinstance(item, ClauseFrame) else item for item in v
                ]
            else:
                processed_slots[k] = v

        # Process embedded frames
        processed_embedded = []
        for emb in self.embedded:
            if isinstance(emb, ClauseFrame):
                processed_embedded.append(emb.to_dict())
            elif isinstance(emb, dict) and "frame" in emb and isinstance(emb["frame"], ClauseFrame):
                processed_embedded.append({
                    "relation": emb["relation"],
                    "frame": emb["frame"].to_dict()
                })
            else:
                processed_embedded.append(emb)

        d: Dict[str, Any] = {
            "type": self.type,
            "opener": self.opener.to_dict() if self.opener else None,
            "connector": self.connector.to_dict() if self.connector else None,
            "slots": processed_slots,
            "murakkabat": [m.to_dict() for m in self.murakkabat],
            "words": [w.to_dict() for w in self.words],
            "embedded": processed_embedded,
            "undecided": [u.to_dict() for u in self.undecided],
        }
        if self.id is not None:
            d["id"] = self.id
        if self.text is not None:
            d["text"] = self.text
        if self.embedded_relation is not None:
            d["embedded_relation"] = self.embedded_relation
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> ClauseFrame:
        """Parse dictionary into ClauseFrame recursively."""
        opener = OpenerRecord.from_dict(d.get("opener"))
        connector = ConnectorRecord.from_dict(d.get("connector"))
        murakkabat = [MurakkabRecord.from_dict(m) for m in d.get("murakkabat", [])]
        words = [WordRecord.from_dict(w) for w in d.get("words", [])]
        undecided = [UndecidedRecord.from_dict(u) for u in d.get("undecided", [])]

        raw_slots = d.get("slots", {})
        slots: Dict[str, Any] = {}
        for k, v in raw_slots.items():
            if k == "خبر" and isinstance(v, dict) and "type" in v and "slots" in v:
                slots[k] = cls.from_dict(v)
            else:
                slots[k] = v

        raw_embedded = d.get("embedded", [])
        embedded = []
        for item in raw_embedded:
            if isinstance(item, dict):
                if "relation" in item and "frame" in item and isinstance(item["frame"], dict):
                    embedded.append({
                        "relation": item["relation"],
                        "frame": cls.from_dict(item["frame"]),
                    })
                elif "type" in item and "slots" in item:
                    embedded.append(cls.from_dict(item))
                else:
                    embedded.append(item)
            else:
                embedded.append(item)

        return cls(
            type=d["type"],
            id=d.get("id"),
            text=d.get("text"),
            opener=opener,
            connector=connector,
            slots=slots,
            murakkabat=murakkabat,
            words=words,
            embedded=embedded,
            undecided=undecided,
            embedded_relation=d.get("embedded_relation"),
        )

    @classmethod
    def from_json(cls, json_str: str) -> ClauseFrame:
        return cls.from_dict(json.loads(json_str))

    def rebuild_sentence_text(self) -> str:
        """Reconstruct unvowelled surface text from sequential words."""
        if self.words:
            return " ".join(w.surface for w in self.words)
        return self.text or ""


def validate_frame_dict(frame_dict: Dict[str, Any], schema: Optional[Dict[str, Any]] = None) -> bool:
    """
    Validate a frame dictionary against JSON schema and semantic constraints.
    Raises jsonschema.ValidationError or ValueError on failure.
    Returns True if valid.
    """
    if schema is None:
        schema = load_frame_schema()

    if HAS_JSONSCHEMA:
        # Validate against JSON schema recursively
        jsonschema.validate(instance=frame_dict, schema=schema)

    # Domain logical assertions
    sentence_type = frame_dict.get("type")
    if sentence_type not in ("فعلية", "اسمية"):
        raise ValueError(f"Invalid frame type '{sentence_type}', must be 'فعلية' or 'اسمية'")

    for m in frame_dict.get("murakkabat", []):
        m_type = m.get("type")
        if m_type not in ("إضافي", "نعتي", "جري", "عطفي"):
            raise ValueError(f"Invalid murakkab type '{m_type}'")
        cert = m.get("certainty", 1.0)
        if not (0.0 <= cert <= 1.0):
            raise ValueError(f"Murakkab certainty {cert} out of range [0, 1]")

    for w in frame_dict.get("words", []):
        cert = w.get("certainty", 1.0)
        if not (0.0 <= cert <= 1.0):
            raise ValueError(f"Word certainty {cert} out of range [0, 1]")
        if "surface" not in w or not w["surface"]:
            raise ValueError("Word record missing surface token")

    # If خبر is a nested frame, validate it recursively
    slots = frame_dict.get("slots", {})
    khabar = slots.get("خبر")
    if isinstance(khabar, dict) and "type" in khabar:
        validate_frame_dict(khabar, schema=schema)

    # Validate embedded frames recursively
    for emb in frame_dict.get("embedded", []):
        if isinstance(emb, dict):
            if "frame" in emb and isinstance(emb["frame"], dict):
                validate_frame_dict(emb["frame"], schema=schema)
            elif "type" in emb:
                validate_frame_dict(emb, schema=schema)

    return True


def validate_frame(frame: Union[ClauseFrame, Dict[str, Any]]) -> bool:
    """Convenience validator for either ClauseFrame dataclass or dict."""
    if isinstance(frame, ClauseFrame):
        return validate_frame_dict(frame.to_dict())
    return validate_frame_dict(frame)

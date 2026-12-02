"""
Arabic Paragraph Store Schema and Data Classes (Task 19 Step S1).

Defines four primary lists of semantic memory for whole paragraphs:
  1. events (from جمل فعلية): actions, verbal aspects, doer, receiver, circumstantials.
  2. descriptions (from جمل اسمية / كان وأخواتها / إن وأخواتها): topics, predicates, openers.
  3. entities: unique nominal entities, roots, agreement features, and cross-record mention trails.
  4. links: discourse and structural links (khabar_of, and, so, then, relative, pronoun).

Grammar role and meaning role are strictly separated:
  - نائب فاعل (grammar) -> receiver (meaning role).
  - كان (grammar copula) -> description (not an event).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

SCHEMA_JSON_PATH = Path(__file__).resolve().parent / "store_schema.json"


@dataclass
class VerbRecord:
    surface: str
    tense: str  # "past", "present", "imperative", "future"
    negation: bool = False
    voice: str = "active"  # "active", "passive"
    root: Optional[str] = None
    pattern: Optional[str] = None
    meaning: Optional[Dict[str, Any]] = None
    aspect: Optional[str] = None  # e.g. "begin", "almost", "keep", "qad"
    mood: Optional[str] = None
    markers: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SlotEntityMention:
    surface: str = ""
    grammar_role: str = "other"  # e.g. "فاعل", "نائب فاعل", "مفعول به", "مبتدأ", "خبر", "مجرور بحرف", "مضاف إليه", "ظرف"
    meaning_role: str = "other"  # e.g. "doer", "receiver", "topic", "predicate", "attribute", "location", "time", "instrument"
    entity_id: Optional[str] = None
    case: Optional[str] = None
    meaning: Optional[Dict[str, Any]] = None
    span: str = ""
    head: str = ""
    parts: List[Dict[str, Any]] = field(default_factory=list)
    pronoun: Optional[Dict[str, Any]] = None
    flags: List[str] = field(default_factory=list)
    preposition: Optional[str] = None
    reason: Optional[str] = None

    def __post_init__(self):
        if not self.span and self.surface:
            self.span = self.surface
        if not self.head and self.surface:
            self.head = self.surface
        if not self.surface and self.span:
            self.surface = self.span

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "surface": self.surface,
            "span": self.span,
            "head": self.head,
            "grammar_role": self.grammar_role,
            "meaning_role": self.meaning_role,
            "entity_id": self.entity_id,
            "case": self.case,
            "meaning": self.meaning,
            "parts": self.parts,
            "pronoun": self.pronoun,
            "flags": self.flags,
            "preposition": self.preposition,
            "reason": self.reason,
        }
        return d


@dataclass
class EventRecord:
    id: str  # e.g. "ev_1"
    sent_id: Union[int, str]
    verb: VerbRecord
    clause_span: Union[str, List[int]] = ""
    doer: Optional[SlotEntityMention] = None
    receiver: Optional[SlotEntityMention] = None
    other_slots: List[SlotEntityMention] = field(default_factory=list)
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "id": self.id,
            "sent_id": self.sent_id,
            "clause_span": self.clause_span,
            "verb": self.verb.to_dict(),
            "doer": self.doer.to_dict() if self.doer else None,
            "receiver": self.receiver.to_dict() if self.receiver else None,
            "other_slots": [s.to_dict() for s in self.other_slots],
            "confidence": round(self.confidence, 4),
        }
        return d


@dataclass
class DescriptionRecord:
    id: str  # e.g. "desc_1"
    sent_id: Union[int, str]
    mubtada: SlotEntityMention
    khabar: Dict[str, Any]  # {"type": "slot", ...} or {"type": "event_ref", "event_id": "ev_1"}
    clause_span: Union[str, List[int]] = ""
    opener: Optional[Dict[str, str]] = None
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "sent_id": self.sent_id,
            "clause_span": self.clause_span,
            "mubtada": self.mubtada.to_dict(),
            "khabar": self.khabar,
            "opener": self.opener,
            "confidence": round(self.confidence, 4),
        }


@dataclass
class EntityMentionRef:
    sent_id: Union[int, str]
    record_id: str
    grammar_role: str
    meaning_role: str
    surface: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EntityRecord:
    id: str  # e.g. "ent_1"
    head_word: str
    clean_word: str
    definiteness: str = "definite"  # "definite", "indefinite", "construct", "na"
    gender: str = "m"  # "m", "f", "na"
    number: str = "s"  # "s", "d", "p", "na"
    root: Optional[str] = None
    lemma: Optional[str] = None
    mentions: List[EntityMentionRef] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "head_word": self.head_word,
            "clean_word": self.clean_word,
            "definiteness": self.definiteness,
            "gender": self.gender,
            "number": self.number,
            "root": self.root,
            "lemma": self.lemma,
            "mentions": [m.to_dict() for m in self.mentions],
        }


@dataclass
class LinkRecord:
    id: str  # e.g. "link_1"
    from_id: str
    to_id: str
    type: str  # "khabar_of", "and", "so", "then", "relative", "pronoun", "content"
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ParagraphStore:
    id: str
    text: str = ""
    events: List[EventRecord] = field(default_factory=list)
    descriptions: List[DescriptionRecord] = field(default_factory=list)
    entities: List[EntityRecord] = field(default_factory=list)
    links: List[LinkRecord] = field(default_factory=list)
    undecided: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "events": [e.to_dict() for e in self.events],
            "descriptions": [d.to_dict() for d in self.descriptions],
            "entities": [ent.to_dict() for ent in self.entities],
            "links": [l.to_dict() for l in self.links],
            "undecided": self.undecided,
            "metadata": self.metadata,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

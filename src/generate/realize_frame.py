"""
Sentence Realizer from Clause Frames (Task 13 Step W2).

Transforms logical ClauseFrame representations into surface Arabic sentences:
  1. Constituent ordering:
     - Verbal clause (فعلية): فعل -> فاعل / نائب فاعل -> مفعول به -> obliques (جار ومجرور، ظرف، other)
     - Nominal clause (اسمية): مبتدأ -> خبر -> obliques
     - Connectors (حروف الربط والعطف) and Openers (نواسخ وأدوات النفي والشرط) first
     - Fixed internal order of مركبات:
         - إضافي: head (مضاف) -> dependent (مضاف إليه)
         - نعتي: head (منعوت) -> dependent (نعت)
         - جري: preposition (حرف جر) -> dependent (مجرور)
         - عطفي: antecedent -> conjunction -> coordinate
  2. Slot-derived case assignment:
     - Takes syntactic case strictly from the governing slot role:
         - فاعل / نائب فاعل -> nominative (nom)
         - مفعول به / ظرف / حال -> accusative (acc)
         - مبتدأ -> nom (acc under إنّ وأخواتها)
         - خبر -> nom (acc under كان وأخواتها)
         - مجرور بحرف / مضاف إليه -> genitive (gen)
         - نعت / معطوف -> agreement with head/conjunct case
         - فعل مضارع -> indicative (ind), subjunctive (sub) under أدوات النصب, jussive (jus) under أدوات الجزم
  3. Word realization via W1 (`realize_word.py`):
     - Every word synthesized with case endings, nunation, weak-root adjustments, and shamsi/qamari assimilation.
  4. Orthographic clitic attachment and surface formatting:
     - Single-letter proclitics (و، ف، ب، ل، ك، س) attached to the following word.
     - Pronominal enclitics attached to preceding host with tāʾ marbūṭah opening (ة -> ت) and vowel harmony.

Codified in `rules/sentence_realization.yaml` with classical Arabic citations.
"""

from __future__ import annotations

import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import yaml

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
RULES_DIR = PROJECT_DIR / "rules"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from generate.realize_word import (
    ALL_DIACRITICS,
    DIACRITICS_RE,
    RealizedWord,
    realize_word,
    strip_diacritics,
)
from structure.frame import (
    ClauseFrame,
    ConnectorRecord,
    MurakkabRecord,
    OpenerRecord,
    UndecidedRecord,
    WordRecord,
)

logger = logging.getLogger("realize_frame")

PROCLITIC_LETTERS: Set[str] = {"و", "ف", "ب", "ل", "ك", "س", "ال"}
PUNCTUATION_CHARS: Set[str] = {"،", "؛", "؟", "!", ".", ":", "-", "(", ")", "[", "]", "«", "»", "\"", "'"}

MABNI_WORDS: Set[str] = {
    "هذا", "هذه", "هذان", "هاتان", "هؤلاء", "ذلك", "تلك", "أولئك", "ذاك",
    "الذي", "التي", "الذين", "اللاتي", "اللواتي", "اللائي", "ما", "من",
    "هو", "هي", "هما", "هم", "هن", "أنت", "أنتِ", "أنتما", "أنتم", "أنتن",
    "أنا", "نحن", "هنا", "هناك", "هنالك", "حيث", "أين", "كيف", "متى", "كم",
}


def normalize_case_name(c: Optional[str]) -> Optional[str]:
    """Normalizes Arabic/English case strings to standard capitalized forms: Nom, Acc, Gen."""
    if not c:
        return None
    c_low = str(c).strip().lower()
    if c_low in ("nom", "nominative", "مرفوع", "رفع"):
        return "Nom"
    if c_low in ("acc", "accusative", "منصوب", "نصب"):
        return "Acc"
    if c_low in ("gen", "genitive", "مجرور", "جر"):
        return "Gen"
    return None


@dataclass
class RealizedSentence:
    """Represents a fully realized Arabic sentence."""
    unvowelled: str
    vowelled: str
    words: List[RealizedWord]
    clause_strings_unvowelled: List[str]
    clause_strings_vowelled: List[str]
    rule_ids: List[str]
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConstituentUnit:
    """Internal constituent representation holding tokens and syntactic metadata."""
    role: str
    words: List[Dict[str, Any]]
    span_text: str = ""
    murakkab_type: Optional[str] = None
    head_idx: int = 0


class FrameRealizer:
    """
    Synthesizes grammatical Arabic text from ClauseFrames.
    """

    def __init__(self, rules_path: Optional[Path] = None):
        if rules_path is None:
            rules_path = RULES_DIR / "sentence_realization.yaml"
        self.rules_path = rules_path
        self.rules = self._load_rules()
        self.rule_registry = {r["id"]: r for r in self.rules}

    def _load_rules(self) -> List[Dict[str, Any]]:
        if not self.rules_path.exists():
            return []
        with open(self.rules_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, list) else []

    def _verify_rule_id(self, rule_id: str):
        if self.rule_registry:
            assert rule_id in self.rule_registry, (
                f"FrameRealizer emitted uncataloged rule ID: {rule_id}. "
                f"Must exist in sentence_realization.yaml."
            )

    def determine_word_case_from_slot(
        self,
        role: str,
        opener: Optional[OpenerRecord] = None,
        head_case: Optional[str] = None,
        pos: Optional[str] = None,
        aspect: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[str], str]:
        """
        Derives (case, mood, rule_id) for a word strictly from its slot role and governing opener.
        """
        op_class = opener.class_ if opener else "none"
        op_word = opener.word if opener else ""

        # Verbs: mood determination applies ONLY to imperfect verbs (past verbs are mabni)
        if role == "فعل" or pos in ("VERB", "verb"):
            if aspect in ("Perf", "perf"):
                return (None, None, "order_verbal_canonical")
            if op_class in ("jazm_negative", "jazm_tool") or op_word in ("لم", "لما", "لا"):
                rule_id = "mood_verb_jussive"
                self._verify_rule_id(rule_id)
                return (None, "Jus", rule_id)
            elif op_class in ("nasb_negative", "nasb_tool") or op_word in ("أن", "لن", "كي", "حتى"):
                rule_id = "mood_verb_subjunctive"
                self._verify_rule_id(rule_id)
                return (None, "Sub", rule_id)
            else:
                rule_id = "mood_verb_indicative"
                self._verify_rule_id(rule_id)
                return (None, "Ind", rule_id)

        # Nominal arguments: case determination
        if role == "فاعل":
            rule_id = "case_slot_fail"
            self._verify_rule_id(rule_id)
            return ("Nom", None, rule_id)

        if role == "نائب فاعل":
            rule_id = "case_slot_naib_fail"
            self._verify_rule_id(rule_id)
            return ("Nom", None, rule_id)

        if role == "مبتدأ":
            if op_class in ("inna_sister", "inna", "nasikh_inna"):
                rule_id = "case_slot_inna_mubtada"
                self._verify_rule_id(rule_id)
                return ("Acc", None, rule_id)
            elif op_class in ("kana_sister", "kana", "nasikh_kana"):
                rule_id = "case_slot_kana_mubtada"
                self._verify_rule_id(rule_id)
                return ("Nom", None, rule_id)
            else:
                rule_id = "case_slot_mubtada"
                self._verify_rule_id(rule_id)
                return ("Nom", None, rule_id)

        if role == "خبر":
            if op_class in ("kana_sister", "kana", "nasikh_kana"):
                rule_id = "case_slot_kana_khabar"
                self._verify_rule_id(rule_id)
                return ("Acc", None, rule_id)
            elif op_class in ("inna_sister", "inna", "nasikh_inna"):
                rule_id = "case_slot_inna_khabar"
                self._verify_rule_id(rule_id)
                return ("Nom", None, rule_id)
            else:
                rule_id = "case_slot_khabar"
                self._verify_rule_id(rule_id)
                return ("Nom", None, rule_id)

        if role == "مفعول به":
            rule_id = "case_slot_maful"
            self._verify_rule_id(rule_id)
            return ("Acc", None, rule_id)

        if role == "ظرف":
            rule_id = "case_slot_zarf"
            self._verify_rule_id(rule_id)
            return ("Acc", None, rule_id)

        if role == "حال":
            rule_id = "case_slot_hal"
            self._verify_rule_id(rule_id)
            return ("Acc", None, rule_id)

        if role in ("مجرور بحرف", "مجرور"):
            rule_id = "case_slot_jar"
            self._verify_rule_id(rule_id)
            return ("Gen", None, rule_id)

        if role in ("مضاف إليه", "مضاف_إليه"):
            rule_id = "case_slot_idafa"
            self._verify_rule_id(rule_id)
            return ("Gen", None, rule_id)

        if role in ("نعت", "صفة"):
            if head_case:
                return (head_case, None, "order_naat")
            return ("Nom", None, "order_naat")

        if role in ("معطوف", "عطف"):
            if head_case:
                return (head_case, None, "order_atf")
            return ("Nom", None, "order_atf")

        return (None, None, "order_verbal_canonical")

    def order_clause_constituents(
        self,
        frame: ClauseFrame,
        canonical: bool = False,
    ) -> List[ConstituentUnit]:
        """
        Orders constituents of a clause.
        If canonical=True:
          - Connectors & Openers first
          - For verbal: فعل -> فاعل/نائب فاعل -> مفعول به -> obliques
          - For nominal: مبتدأ -> خبر -> obliques
          - Murakkabat internal order: head -> dependent
        If canonical=False:
          - Preserves order from the frame's constituents or word sequence.
        """
        constituents = frame.slots.get("constituents", [])
        if not canonical and constituents:
            units: List[ConstituentUnit] = []
            for c in constituents:
                # If constituent has pre-parsed tokens or span_text
                tokens_data = c.get("tokens_data", [])
                if not tokens_data and "span_text" in c:
                    words_in_span = c["span_text"].split()
                    tokens_data = [{"form": w, "role": c.get("role", "other")} for w in words_in_span]
                units.append(
                    ConstituentUnit(
                        role=c.get("role", "other"),
                        words=tokens_data,
                        span_text=c.get("span_text", ""),
                        murakkab_type=c.get("murakkab_type"),
                    )
                )
            return units

        # Canonical ordering
        ordered_units: List[ConstituentUnit] = []

        # 1. Connector
        if frame.connector:
            ordered_units.append(
                ConstituentUnit(
                    role="رابط",
                    words=[{"form": frame.connector.word, "role": "رابط", "pos": "CCONJ"}],
                    span_text=frame.connector.word,
                )
            )

        # 2. Opener
        if frame.opener:
            ordered_units.append(
                ConstituentUnit(
                    role="أداة",
                    words=[{"form": frame.opener.word, "role": "أداة", "pos": "PART"}],
                    span_text=frame.opener.word,
                )
            )

        # Extract slot contents
        slot_map = defaultdict_slots = {
            "فعل": [], "فاعل": [], "نائب فاعل": [], "مبتدأ": [], "خبر": [],
            "مفعول به": [], "جار ومجرور": [], "ظرف": [], "other": []
        }

        # Populate from frame.slots
        for role_key, val in frame.slots.items():
            if role_key in ("constituents", "connector_attached", "opener_attached"):
                continue
            if isinstance(val, list):
                for item in val:
                    if item:
                        slot_map.setdefault(role_key, []).append(item)
            elif val:
                slot_map.setdefault(role_key, []).append(val)

        # Map to constituent units
        def to_units(role_name: str) -> List[ConstituentUnit]:
            items = slot_map.get(role_name, [])
            res = []
            for it in items:
                if isinstance(it, str):
                    res.append(
                        ConstituentUnit(
                            role=role_name,
                            words=[{"form": w, "role": role_name} for w in it.split()],
                            span_text=it,
                        )
                    )
                elif isinstance(it, dict):
                    words_list = it.get("words", [it])
                    res.append(
                        ConstituentUnit(
                            role=role_name,
                            words=words_list,
                            span_text=it.get("span_text", it.get("surface", "")),
                        )
                    )
            return res

        if frame.type == "فعلية":
            ordered_units.extend(to_units("فعل"))
            ordered_units.extend(to_units("فاعل"))
            ordered_units.extend(to_units("نائب فاعل"))
            ordered_units.extend(to_units("مفعول به"))
            ordered_units.extend(to_units("جار ومجرور"))
            ordered_units.extend(to_units("ظرف"))
            ordered_units.extend(to_units("other"))
            ordered_units.extend(to_units("punct"))
        else:
            ordered_units.extend(to_units("مبتدأ"))
            ordered_units.extend(to_units("خبر"))
            ordered_units.extend(to_units("مفعول به"))
            ordered_units.extend(to_units("جار ومجرور"))
            ordered_units.extend(to_units("ظرف"))
            ordered_units.extend(to_units("other"))
            ordered_units.extend(to_units("punct"))

        return ordered_units

    def realize_word_item(
        self,
        word_info: Dict[str, Any],
        role: str,
        opener: Optional[OpenerRecord] = None,
        head_case: Optional[str] = None,
    ) -> RealizedWord:
        """
        Realizes a single word item using W1 realize_word, with case derived either
        from reader word decision or from syntactic slot role.
        """
        form = word_info.get("form", word_info.get("surface", "")).strip()
        lemma = word_info.get("lemma", form)
        upos = word_info.get("upos", word_info.get("pos", "NOUN"))
        feats = word_info.get("feats", {})
        root = word_info.get("root", "")

        # Punctuation / symbols: return directly
        if upos == "PUNCT" or form in PUNCTUATION_CHARS:
            return RealizedWord(
                unvowelled=form,
                vowelled=form,
                case_ending="",
                method="punctuation",
                stem_unvowelled=form,
                stem_vowelled=form,
                details={"pos": "PUNCT", "case_source": "none"},
            )

        # Numbers
        if upos == "NUM" or form.isdigit():
            return RealizedWord(
                unvowelled=form,
                vowelled=form,
                case_ending="",
                method="numeral",
                stem_unvowelled=form,
                stem_vowelled=form,
                details={"pos": "NUM", "case_source": "none"},
            )

        # 1. Derive slot-based case and mood from slot role and opener
        slot_case, slot_mood, slot_rule_id = self.determine_word_case_from_slot(
            role=role, opener=opener, head_case=head_case, pos=upos, aspect=feats.get("Aspect")
        )

        # 2. Case precedence: Reader word decision first, then slot rule fallback
        raw_word_case = word_info.get("case")
        norm_word_case = normalize_case_name(raw_word_case)

        if norm_word_case is not None:
            chosen_case = norm_word_case
            case_source = "reader_word"
            rule_id = word_info.get("case_rule_id") or "reader_case_decision"
            self._verify_rule_id(rule_id)
        elif slot_case is not None:
            chosen_case = slot_case
            case_source = "slot_rule"
            rule_id = slot_rule_id
        else:
            chosen_case = None
            case_source = "none"
            rule_id = slot_rule_id

        # Mood is derived strictly from verbal slot/aspect/opener governance
        chosen_mood = slot_mood

        # Morphological attributes (independent of gold case/vowels)
        is_smp = (feats.get("Number") == "Plur" and feats.get("Gender") == "Masc" and upos in ("NOUN", "ADJ"))
        is_dual = (feats.get("Number") == "Dual" and upos in ("NOUN", "ADJ"))
        is_diptote = (
            "diptote" in word_info.get("gloss", "").lower()
            or bool(word_info.get("is_diptote"))
        )

        # Pronominal enclitic handling
        enc = None
        if upos == "PRON" and form in ("ه", "ها", "هما", "هم", "هن", "ك", "كم", "ي", "نا"):
            enc = form

        # Number & gender
        num = "p" if feats.get("Number") == "Plur" else ("d" if feats.get("Number") == "Dual" else "s")
        gen = "f" if feats.get("Gender") == "Fem" else "m"

        # Call W1 realizer (no gold vform_hint or gold Case/Mood leaks)
        rw = realize_word(
            root=root if root else None,
            lemma=lemma if lemma else form,
            pos=upos,
            case=chosen_case,
            definiteness=feats.get("Definite"),
            number=num,
            gender=gen,
            aspect=feats.get("Aspect"),
            mood=chosen_mood,
            voice=feats.get("Voice", "act"),
            person=feats.get("Person", "3"),
            enclitic=enc,
            is_sound_plural=is_smp,
            is_dual=is_dual,
            is_diptote=is_diptote,
            vform_hint=None,
        )

        # Track assigned metadata and source
        rw.details["slot_role"] = role
        rw.details["slot_case"] = chosen_case
        rw.details["case_source"] = case_source
        rw.details["rule_id"] = rule_id
        return rw

    def realize_clause(
        self,
        frame: ClauseFrame,
        canonical: bool = False,
        tokens_source: Optional[List[Dict[str, Any]]] = None,
    ) -> RealizedSentence:
        """
        Realizes a single ClauseFrame.
        """
        realized_words: List[RealizedWord] = []
        applied_rules: Set[str] = set()

        # If tokens_source is provided (e.g. from sentence tokens for this clause)
        if tokens_source:
            # Propagate head case for na'at / atf
            head_case_map: Dict[int, str] = {}
            for t in tokens_source:
                c_norm = normalize_case_name(t.get("case"))
                if not c_norm:
                    c_norm, _, _ = self.determine_word_case_from_slot(
                        t.get("role", "other"),
                        opener=frame.opener,
                        pos=t.get("upos"),
                        aspect=t.get("feats", {}).get("Aspect"),
                    )
                if c_norm:
                    head_case_map[t["id"]] = c_norm

            for t in tokens_source:
                r = t.get("role", "other")
                head_id = t.get("head", 0)
                h_case = head_case_map.get(head_id)
                rw = self.realize_word_item(t, role=r, opener=frame.opener, head_case=h_case)
                realized_words.append(rw)
                if rw.details.get("rule_id"):
                    applied_rules.add(rw.details["rule_id"])

        elif frame.words and not canonical:
            # Realize directly from frame.words (preserving sentence sequence from reader)
            head_case_map: Dict[Any, str] = {}
            for i, w in enumerate(frame.words):
                w_case = normalize_case_name(w.case)
                if not w_case:
                    w_case, _, _ = self.determine_word_case_from_slot(w.role, opener=frame.opener)
                if w_case:
                    head_case_map[w.id or (i + 1)] = w_case

            for i, w in enumerate(frame.words):
                w_dict = {
                    "form": w.surface,
                    "surface": w.surface,
                    "role": w.role,
                    "case": w.case,
                    "root": w.root,
                    "pattern": w.pattern,
                    "id": w.id or (i + 1),
                }
                # If word has assigned case, respect it; otherwise use slot-derived case
                w_role = w.role or "other"
                h_case = head_case_map.get(w.id or (i + 1))
                rw = self.realize_word_item(w_dict, role=w_role, opener=frame.opener, head_case=h_case)
                realized_words.append(rw)
                if rw.details.get("rule_id"):
                    applied_rules.add(rw.details["rule_id"])

        else:
            # Order constituents structurally
            units = self.order_clause_constituents(frame, canonical=canonical)
            for unit in units:
                h_case = None
                for w_dict in unit.words:
                    w_role = w_dict.get("role", unit.role)
                    rw = self.realize_word_item(
                        w_dict, role=w_role, opener=frame.opener, head_case=h_case
                    )
                    realized_words.append(rw)
                    if rw.details.get("slot_case"):
                        h_case = rw.details["slot_case"]
                    if rw.details.get("rule_id"):
                        applied_rules.add(rw.details["rule_id"])

        # Format surface strings (unvowelled and vowelled)
        unv_str, vow_str = self.format_surface_tokens(realized_words)

        return RealizedSentence(
            unvowelled=unv_str,
            vowelled=vow_str,
            words=realized_words,
            clause_strings_unvowelled=[unv_str],
            clause_strings_vowelled=[vow_str],
            rule_ids=sorted(applied_rules),
        )

    def realize_sentence(
        self,
        frames: List[ClauseFrame],
        canonical: bool = False,
        tokens_by_clause: Optional[List[List[Dict[str, Any]]]] = None,
    ) -> RealizedSentence:
        """
        Realizes a full sentence from a list of ClauseFrames.
        """
        all_realized_words: List[RealizedWord] = []
        clause_unv_strings: List[str] = []
        clause_vow_strings: List[str] = []
        all_rules: Set[str] = set()

        for c_idx, frame in enumerate(frames):
            c_toks = tokens_by_clause[c_idx] if (tokens_by_clause and c_idx < len(tokens_by_clause)) else None
            c_res = self.realize_clause(frame, canonical=canonical, tokens_source=c_toks)
            all_realized_words.extend(c_res.words)
            clause_unv_strings.append(c_res.unvowelled)
            clause_vow_strings.append(c_res.vowelled)
            all_rules.update(c_res.rule_ids)

        full_unv, full_vow = self.format_surface_tokens(all_realized_words)

        return RealizedSentence(
            unvowelled=full_unv,
            vowelled=full_vow,
            words=all_realized_words,
            clause_strings_unvowelled=clause_unv_strings,
            clause_strings_vowelled=clause_vow_strings,
            rule_ids=sorted(all_rules),
        )

    @staticmethod
    def format_surface_tokens(words: List[RealizedWord]) -> Tuple[str, str]:
        """
        Assembles words into surface sentence text with correct proclitic and enclitic attachments.
        """
        if not words:
            return "", ""

        unv_tokens: List[str] = []
        vow_tokens: List[str] = []

        i = 0
        n = len(words)
        while i < n:
            rw = words[i]
            unv = rw.unvowelled.strip()
            vow = rw.vowelled.strip()

            # Handle single-letter proclitics (e.g. و، ف، ب، ل، ك، س)
            if unv in PROCLITIC_LETTERS and i + 1 < n:
                next_rw = words[i + 1]
                next_unv = next_rw.unvowelled.strip()
                next_vow = next_rw.vowelled.strip()

                # Don't attach to punctuation
                if next_unv not in PUNCTUATION_CHARS:
                    # Attached surface form
                    joint_unv = unv + next_unv
                    # Attach vowelled (e.g. بِ + ٣٠٠ -> بِ٣٠٠ or وَ + قَالَ -> وَقَالَ)
                    joint_vow = vow + next_vow

                    unv_tokens.append(joint_unv)
                    vow_tokens.append(joint_vow)
                    i += 2
                    continue

            # Handle enclitic pronouns attaching to preceding word
            # e.g. شقيقة (rw_prev) + ه (rw_curr) -> شقيقته / شَقِيقَتُهُ
            if (unv in ("ه", "ها", "هما", "هم", "هن", "ك", "كما", "كم", "كن", "ي", "نا") and
                    unv_tokens and unv_tokens[-1] not in PUNCTUATION_CHARS):
                # Check if preceding word is an open noun expecting enclitic
                prev_unv = unv_tokens.pop()
                prev_vow = vow_tokens.pop()

                # Tā' marbūṭah opens to tā' maftūḥah before enclitics (ة -> ت)
                if prev_unv.endswith("ة"):
                    prev_unv = prev_unv[:-1] + "ت"
                # For vowelled form: replace ة with ت before case vowel
                prev_vow = re.sub(r"ة([\u064B-\u0652]*)", r"ت\1", prev_vow)
                if prev_vow.endswith("ة"):
                    prev_vow = prev_vow[:-1] + "ت"

                joint_unv = prev_unv + unv
                joint_vow = prev_vow + vow
                unv_tokens.append(joint_unv)
                vow_tokens.append(joint_vow)
                i += 1
                continue

            unv_tokens.append(unv)
            vow_tokens.append(vow)
            i += 1

        # Join tokens with appropriate spacing around punctuation
        def clean_join(toks: List[str]) -> str:
            line = ""
            for tok in toks:
                if not line:
                    line = tok
                elif tok in (",", "،", "؛", ".", "!", "؟", ":", ")", "]", "»"):
                    line += tok
                elif line.endswith(("(", "[", "«")):
                    line += tok
                else:
                    line += " " + tok
            return line.strip()

        return clean_join(unv_tokens), clean_join(vow_tokens)

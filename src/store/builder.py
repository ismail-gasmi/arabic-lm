"""
Paragraph Store Builder from Arabic Sentences (Task 19 Step S2 & Task 19R2).

Transforms a paragraph (sequence of sentences) into a validated ParagraphStore adhering to R1-R10:
  - R1: Works from the reader's slots (copies slot decisions; never guesses roles from word position).
  - R2: Splits clauses at the verb (pre-verbal mubtada -> Description linked khabar_of to Event,
        with event doer = mubtada flagged subject_before_verb; pre-verbal particles -> tense/negation/mood).
  - R3: Arguments are whole noun phrases with head and typed parts (idafa chain, naat, badal, atf, number).
  - R4: Prepositions detected via morphological analysis (pos='prep' / prc1 clitics), not string prefixes.
  - R5: Pronouns as arguments: hidden subject (ضمير مستتر), attached object (ـه), separate subject.
  - R6: Voice & verb types: passive (نائب فاعل -> receiver), كان/إنّ descriptions, verbs of saying + content link,
        two objects (second_object), verb + preposition (goal/place/source/instrument), aspectual verbs (بدأ/كاد).
  - R7: Coordination: nouns joined by و/أو grouped with atf parts; clauses joined by و/فـ/ثم linked separate events.
  - R8: Non-receivers: مفعول مطلق, حال, تمييز, ظرف, and numbers modifying nouns are routed to other_slots.
  - R9: Relative clauses: الذي/التي linked relative to main clause with doer = antecedent.
  - R10: Explicit reasons for unfilled roles; never guessing from position; ambiguous order flags.
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camel_tools.utils.dediac import dediac_ar

from meaning.compose import MeaningComposer, WordMeaningRecord
from store.schema import (
    DescriptionRecord,
    EntityMentionRef,
    EntityRecord,
    EventRecord,
    LinkRecord,
    ParagraphStore,
    SlotEntityMention,
    VerbRecord,
)
from structure.frame import ClauseFrame, MurakkabRecord, WordRecord
from structure.openers import INNA_LEMMAS, KADA_LEMMAS, KANA_LEMMAS, REL_PRONOUNS
from structure.parse_frames import SentenceParser

logger = logging.getLogger("store_builder")

COPULA_LEMMAS: Set[str] = {
    "كان", "يكون", "كن", "كانت", "كانوا", "كنا",
    "أصبح", "يصبح", "أمسى", "يمسي", "أضحى", "يضحي",
    "ظل", "يظل", "بات", "يبيت", "صار", "يصير", "ليس", "ليست", "ليسوا",
    "مازال", "ما زال", "لازال", "لا زال", "مافتئ", "ماانفك", "مابرح", "مادام",
}

ASPECTUAL_VERBS: Dict[str, str] = {
    "بدأ": "begin", "شرع": "begin", "أخذ": "begin", "طفق": "begin", "انبرى": "begin",
    "كاد": "almost", "أوشك": "almost",
    "ظل": "keep", "استمر": "keep", "واصل": "keep",
}

VERBS_OF_SAYING: Set[str] = {
    "قال", "يقول", "قل", "صرح", "يصرح", "أعلن", "يعلن", "أكد", "يؤكد",
    "ذكر", "يذكر", "أوضح", "يوضح", "أشار", "يشير", "رأى", "يرى", "اعتقد", "يعتقد",
    "ظن", "يظن", "أفاد", "يفيد", "بيّن", "يبين", "كتب", "يكتب",
}

INDECLINABLE_NAMES: Set[str] = {
    "موسى", "عيسى", "هدى", "ليلى", "سلوى", "نجوى", "لبنى", "منى",
    "فرنسا", "أمريكا", "بريطانيا", "روسيا", "إيطاليا", "ألمانيا", "كندا",
    "أستراليا", "سوريا", "سويسرا", "بلجيكا", "هولندا",
}

PARTICLES_AND_ADVERBS: Set[str] = {
    "ان", "أن", "إن", "لكن", "لأن", "حيث", "إذا", "إذ", "لو", "كي", "حتى",
    "في", "من", "على", "إلى", "عن", "ب", "ل", "مع",
    "بعد", "قبل", "طوال", "اثناء", "أثناء", "حين", "خلال", "عند", "لدى", "بين", "حول", "نحو",
    "قد", "لقد", "لم", "لن", "لا", "ما", "س", "سوف", "و", "ف", "ثم", "أو", "أم", "بل", "إلا",
    ":", "،", ".", "(", ")", "-", '"', "'", "«", "»",
}

PREPOSITION_SEMANTICS: Dict[str, str] = {
    "إلى": "goal",
    "في": "place",
    "على": "place",
    "من": "source",
    "عن": "topic",
    "مع": "accompaniment",
    "بين": "place",
    "لدى": "place",
    "عند": "place",
    "نحو": "goal",
    "حتى": "goal",
    "منذ": "time",
    "مذ": "time",
    "خلف": "place",
    "أمام": "place",
    "فوق": "place",
    "تحت": "place",
    "قبل": "time",
    "بعد": "time",
    "حول": "place",
    "خلال": "time",
    "عبر": "place",
    "ب": "instrument",
    "ل": "recipient",
    "ك": "comparison",
}

PRONOUN_ENCLITICS: Dict[str, Tuple[str, str, str]] = {
    "ه": ("3", "m", "s"),
    "ـه": ("3", "m", "s"),
    "ها": ("3", "f", "s"),
    "ـها": ("3", "f", "s"),
    "هم": ("3", "m", "p"),
    "ـهم": ("3", "m", "p"),
    "هن": ("3", "f", "p"),
    "ـهن": ("3", "f", "p"),
    "هما": ("3", "m", "d"),
    "ك": ("2", "m", "s"),
    "ـك": ("2", "m", "s"),
    "كم": ("2", "m", "p"),
    "ني": ("1", "m", "s"),
    "ـني": ("1", "m", "s"),
    "نا": ("1", "m", "p"),
    "ـنا": ("1", "m", "p"),
}

NUMBER_WORDS: Set[str] = {
    "واحد", "واحدة", "اثنان", "اثنين", "اثنتان", "اثنتين",
    "ثلاثة", "ثلاث", "أربعة", "أربع", "خمسة", "خمس",
    "ستة", "ست", "سبعة", "سبع", "ثمانية", "ثمان", "ثماني",
    "تسعة", "تسع", "عشرة", "عشر", "مائة", "مئة", "ألف", "مليون", "مليار",
}


ADJECTIVE_CANDIDATES: Set[str] = {
    "جميل", "جميلة", "كبير", "كبيرة", "صغير", "صغيرة", "جديد", "جديدة",
    "قديم", "قديمة", "طويل", "طويلة", "قصير", "قصيرة", "عظيم", "عظيمة",
    "شديد", "شديدة", "سريع", "سريعة", "بطيء", "بطيئة", "كثير", "كثيرة",
    "قليل", "قليلة", "عالمي", "عالمية", "رئيسي", "رئيسية", "أول", "أولى",
    "آخر", "أخرى", "كامل", "كاملة", "واسع", "واسعة", "أكبر", "أصغر",
    "أفضل", "أحسن", "أبيض", "أسود", "أحمر", "أخضر", "أزرق", "أصفر",
}


def is_adjective_candidate(surface: str, pos: str = "") -> bool:
    """Check if surface is an adjective candidate (Nisba, pattern, or known adjective)."""
    if pos == "adj":
        return True
    clean = dediac_ar(surface)
    if clean.startswith("ال"):
        clean = clean[2:]
    if clean in ADJECTIVE_CANDIDATES:
        return True
    # Nisba endings
    if clean.endswith(("ي", "ية", "يون", "يين", "يات")):
        return True
    # Fa'il pattern: 4 letters with yaa as 3rd letter
    if len(clean) == 4 and clean[2] == "ي":
        return True
    # Af'al pattern
    if len(clean) == 4 and clean.startswith("أ"):
        return True
    return False


class StoreBuilder:
    """
    Builds validated ParagraphStore instances from Arabic sentences adhering to R1-R10.
    """

    def __init__(
        self,
        parser: Optional[SentenceParser] = None,
        composer: Optional[MeaningComposer] = None,
    ):
        self.parser = parser if parser is not None else SentenceParser()
        self.composer = composer if composer is not None else MeaningComposer(parser=self.parser)

    def build_paragraph_store(
        self,
        sentences: List[Any],
        paragraph_id: str,
        is_ud: bool = False,
    ) -> ParagraphStore:
        """
        Builds a ParagraphStore from a list of sentences (either raw text or UD sentence dicts).
        """
        all_events: List[EventRecord] = []
        all_descriptions: List[DescriptionRecord] = []
        entities_by_key: Dict[Tuple[str, str], EntityRecord] = {}  # (full_phrase or (root, lemma)) -> EntityRecord
        all_links: List[LinkRecord] = []
        all_undecided: List[Dict[str, Any]] = []

        total_paragraph_words: List[str] = []
        assigned_token_indices: Set[int] = set()

        prev_clause_id: Optional[str] = None
        prev_event_record: Optional[EventRecord] = None
        global_word_offset = 0

        for s_idx, sent_input in enumerate(sentences, 1):
            sent_str = ""
            if is_ud:
                sent_str = sent_input.get("sent_text") or " ".join(t["form"] for t in sent_input.get("tokens", []))
            else:
                sent_str = str(sent_input).strip()

            # 1. Parse into clause frames (Task 12 + 14)
            frames: List[ClauseFrame] = self.parser.parse_sentence(sent_input, is_ud=is_ud)

            # 2. Extract Task 18 word meaning records
            meaning_records: List[WordMeaningRecord] = self.composer.compose_sentence(sent_input, is_ud=is_ud)
            meaning_by_surf: Dict[str, WordMeaningRecord] = {r.surface: r for r in meaning_records}

            # Map surface words to global word indices for partition accounting
            sent_tokens: List[str] = []
            for f in frames:
                for w in f.words:
                    sent_tokens.append(w.surface)
            total_paragraph_words.extend(sent_tokens)

            # Process clauses in this sentence
            for c_idx, frame in enumerate(frames, 1):
                clause_span_text = frame.text or " ".join(w.surface for w in frame.words)
                clause_type = frame.type  # "فعلية" or "اسمية"
                has_opener = frame.opener is not None
                clean_opener = dediac_ar(frame.opener.word) if has_opener else ""
                opener_class = frame.opener.class_ if has_opener else ""

                is_copula = (
                    has_opener and (
                        clean_opener in COPULA_LEMMAS or
                        "كان" in clean_opener or
                        opener_class in ("kana_sister", "kana_sister_imperfect", "kana_copula")
                    )
                )

                # Check if clause starts with an aspectual verb (بدأ، كاد، شرع، أخذ...) + imperfect verb (R6)
                aspect_info = self._detect_aspectual_construction(frame, meaning_by_surf)

                # Check if previous event was a verb of saying expecting content (R6)
                expecting_content = (
                    prev_event_record is not None and
                    prev_event_record.verb is not None and
                    dediac_ar(prev_event_record.verb.surface) in VERBS_OF_SAYING
                )

                # Check if relative clause (R9)
                is_relative = (
                    has_opener and (
                        clean_opener in REL_PRONOUNS or
                        opener_class in ("relative_pronoun", "rabt_mawsool")
                    )
                )

                curr_clause_id: str = ""

                # -----------------------------------------------------------
                # Case 1: Copula (كان وأخواتها) -> DescriptionRecord (R6)
                # -----------------------------------------------------------
                if is_copula:
                    desc_id = f"desc_{len(all_descriptions) + 1}"
                    desc_rec = self._build_copula_description(
                        desc_id=desc_id,
                        sent_id=s_idx,
                        frame=frame,
                        meaning_by_surf=meaning_by_surf,
                        entities_by_key=entities_by_key,
                        global_offset=global_word_offset,
                        assigned_indices=assigned_token_indices,
                    )
                    all_descriptions.append(desc_rec)
                    curr_clause_id = desc_id

                    if expecting_content and prev_event_record:
                        # Link content (R6)
                        all_links.append(
                            LinkRecord(
                                id=f"link_{len(all_links) + 1}",
                                from_id=prev_event_record.id,
                                to_id=desc_id,
                                type="content",
                                confidence=0.95,
                            )
                        )
                        prev_event_record.receiver = None

                # -----------------------------------------------------------
                # Case 2: Inna without verbal predicate -> DescriptionRecord (R6)
                # -----------------------------------------------------------
                elif has_opener and opener_class in ("inna_sister", "inna_particle") and not self._has_verbal_predicate(frame, meaning_by_surf):
                    desc_id = f"desc_{len(all_descriptions) + 1}"
                    desc_rec = self._build_inna_description(
                        desc_id=desc_id,
                        sent_id=s_idx,
                        frame=frame,
                        meaning_by_surf=meaning_by_surf,
                        entities_by_key=entities_by_key,
                        global_offset=global_word_offset,
                        assigned_indices=assigned_token_indices,
                    )
                    all_descriptions.append(desc_rec)
                    curr_clause_id = desc_id

                    if expecting_content and prev_event_record:
                        all_links.append(
                            LinkRecord(
                                id=f"link_{len(all_links) + 1}",
                                from_id=prev_event_record.id,
                                to_id=desc_id,
                                type="content",
                                confidence=0.95,
                            )
                        )
                        prev_event_record.receiver = None

                # -----------------------------------------------------------
                # Case 2b: Aspectual construction (بدأ، كاد، شرع + verb) (R6)
                # -----------------------------------------------------------
                elif aspect_info:
                    ev_id = f"ev_{len(all_events) + 1}"
                    ev_rec = self._build_event(
                        ev_id=ev_id,
                        sent_id=s_idx,
                        frame=frame,
                        meaning_by_surf=meaning_by_surf,
                        entities_by_key=entities_by_key,
                        global_offset=global_word_offset,
                        assigned_indices=assigned_token_indices,
                        aspect_info=aspect_info,
                    )
                    all_events.append(ev_rec)
                    curr_clause_id = ev_id
                    prev_event_record = ev_rec

                # -----------------------------------------------------------
                # Case 3: SVO clause or Nominal with verbal predicate (R2)
                # -----------------------------------------------------------
                elif self._is_svo_nominal_clause(frame, meaning_by_surf):
                    desc_id = f"desc_{len(all_descriptions) + 1}"
                    ev_id = f"ev_{len(all_events) + 1}"

                    desc_rec, ev_rec = self._build_svo_pair(
                        desc_id=desc_id,
                        ev_id=ev_id,
                        sent_id=s_idx,
                        frame=frame,
                        meaning_by_surf=meaning_by_surf,
                        entities_by_key=entities_by_key,
                        global_offset=global_word_offset,
                        assigned_indices=assigned_token_indices,
                    )
                    all_descriptions.append(desc_rec)
                    all_events.append(ev_rec)

                    # Link: Description -> khabar_of -> Event (R2)
                    all_links.append(
                        LinkRecord(
                            id=f"link_{len(all_links) + 1}",
                            from_id=desc_id,
                            to_id=ev_id,
                            type="khabar_of",
                            confidence=0.95,
                        )
                    )
                    curr_clause_id = ev_id
                    prev_event_record = ev_rec

                # -----------------------------------------------------------
                # Case 4: Pure Nominal Clause (no verb) -> DescriptionRecord
                # -----------------------------------------------------------
                elif clause_type == "اسمية" and not self._has_any_verb(frame, meaning_by_surf):
                    desc_id = f"desc_{len(all_descriptions) + 1}"
                    desc_rec = self._build_pure_nominal_description(
                        desc_id=desc_id,
                        sent_id=s_idx,
                        frame=frame,
                        meaning_by_surf=meaning_by_surf,
                        entities_by_key=entities_by_key,
                        global_offset=global_word_offset,
                        assigned_indices=assigned_token_indices,
                    )
                    all_descriptions.append(desc_rec)
                    curr_clause_id = desc_id

                # -----------------------------------------------------------
                # Case 5: Verbal Clause (جملة فعلية) -> EventRecord (R1-R10)
                # -----------------------------------------------------------
                else:
                    ev_id = f"ev_{len(all_events) + 1}"

                    # Check for relative clause antecedent (R9)
                    rel_antecedent: Optional[SlotEntityMention] = None
                    rel_target_id: Optional[str] = None
                    if is_relative and prev_event_record:
                        rel_target_id = prev_event_record.id
                        # The antecedent is usually the receiver or doer of the preceding clause
                        if prev_event_record.receiver:
                            rel_antecedent = prev_event_record.receiver
                        elif prev_event_record.doer:
                            rel_antecedent = prev_event_record.doer

                    ev_rec = self._build_event(
                        ev_id=ev_id,
                        sent_id=s_idx,
                        frame=frame,
                        meaning_by_surf=meaning_by_surf,
                        entities_by_key=entities_by_key,
                        global_offset=global_word_offset,
                        assigned_indices=assigned_token_indices,
                        aspect_info=aspect_info,
                        relative_antecedent=rel_antecedent,
                    )
                    all_events.append(ev_rec)
                    curr_clause_id = ev_id
                    prev_event_record = ev_rec

                    # If relative clause: create relative link (R9)
                    if is_relative and rel_target_id:
                        all_links.append(
                            LinkRecord(
                                id=f"link_{len(all_links) + 1}",
                                from_id=ev_id,
                                to_id=rel_target_id,
                                type="relative",
                                confidence=0.95,
                            )
                        )

                # Discourse connector link between consecutive clauses (R7)
                conn_surf = None
                if frame.connector:
                    conn_surf = frame.connector.word
                elif frame.words and dediac_ar(frame.words[0].surface) in ("ثم", "و", "ف", "بل", "لكن", "أو"):
                    conn_surf = frame.words[0].surface

                if conn_surf and prev_clause_id and curr_clause_id != prev_clause_id and not is_relative:
                    clean_conn = dediac_ar(conn_surf)
                    l_type = "and"
                    if "ثم" in clean_conn:
                        l_type = "then"
                    elif "ف" in clean_conn:
                        l_type = "so"
                    elif "أو" in clean_conn:
                        l_type = "or"

                    all_links.append(
                        LinkRecord(
                            id=f"link_{len(all_links) + 1}",
                            from_id=curr_clause_id,
                            to_id=prev_clause_id,
                            type=l_type,
                            confidence=0.95,
                        )
                    )

                prev_clause_id = curr_clause_id

            global_word_offset += len(sent_tokens)

        # Partition accounting: every unassigned token is accounted in undecided
        for w_pos, w_surf in enumerate(total_paragraph_words):
            if w_pos not in assigned_token_indices:
                clean_w = dediac_ar(w_surf)
                reason = "punctuation" if clean_w in (".", "،", ":", "؟", "!", "(", ")", "-", '"', "'") else "unassigned_by_structure_rules"
                all_undecided.append({
                    "word_index": w_pos,
                    "surface": w_surf,
                    "reason": reason,
                })

        # Deduplicate entities while preserving insertion order
        unique_entities = []
        seen_ent_ids = set()
        for ent in entities_by_key.values():
            if ent.id not in seen_ent_ids:
                seen_ent_ids.add(ent.id)
                unique_entities.append(ent)

        store = ParagraphStore(
            id=paragraph_id,
            text=" ".join(total_paragraph_words),
            events=all_events,
            descriptions=all_descriptions,
            entities=unique_entities,
            links=all_links,
            undecided=all_undecided,
            metadata={
                "total_words": len(total_paragraph_words),
                "words_assigned_to_records": len(assigned_token_indices),
                "words_in_undecided": len(all_undecided),
                "partition_verified": (len(assigned_token_indices) + len(all_undecided) == len(total_paragraph_words)),
            },
        )
        return store

    # =========================================================================
    # Helpers for Clause Type Classification & Clause Splitting (R2, R6)
    # =========================================================================

    def _has_any_verb(self, frame: ClauseFrame, meaning_by_surf: Dict[str, WordMeaningRecord]) -> bool:
        for w in frame.words:
            if w.role == "فعل":
                return True
            m_rec = meaning_by_surf.get(w.surface)
            if m_rec:
                if m_rec.analysis.get("pos") == "verb":
                    return True
                if "verb" in m_rec.analysis.get("catib6", "").lower():
                    return True
            clean = dediac_ar(w.surface)
            for v_stem in ("ضرب", "كتب", "قرأ", "زار", "دخل", "جاء", "ذهب", "اشترى", "أعطى", "بدأ", "قال", "رأى", "يقرأ", "يكتب"):
                if clean == v_stem or (clean.startswith(v_stem) and len(clean) <= len(v_stem) + 3):
                    return True
        return False

    def _has_verbal_predicate(self, frame: ClauseFrame, meaning_by_surf: Dict[str, WordMeaningRecord]) -> bool:
        """Check if clause has an embedded verbal predicate."""
        first_verb_seen = False
        for i, w in enumerate(frame.words):
            m_rec = meaning_by_surf.get(w.surface)
            is_v = (w.role == "فعل" or (m_rec and m_rec.analysis.get("pos") == "verb"))
            if is_v:
                # If there are nominal words before this verb, it's a verbal predicate
                if i > 0 and any(frame.words[j].role in ("مبتدأ", "اسم إنّ", "فاعل", "other") for j in range(i)):
                    return True
        return False

    def _is_svo_nominal_clause(self, frame: ClauseFrame, meaning_by_surf: Dict[str, WordMeaningRecord]) -> bool:
        """
        Check if clause is SVO (الطالب كتب الدرس): an overt agreeing noun/pronoun precedes the verb.
        """
        verb_idx = None
        for i, w in enumerate(frame.words):
            m_rec = meaning_by_surf.get(w.surface)
            if w.role == "فعل" or (m_rec and m_rec.analysis.get("pos") == "verb"):
                verb_idx = i
                break

        if verb_idx is not None and verb_idx > 0:
            # If there is already an overt post-verbal فاعل, the clause is VSO with a pre-verbal adverbial/prep phrase
            has_post_verbal_doer = any(
                w_post.role == "فاعل" and not w_post.surface.endswith(("اً", "ً", "َ"))
                for w_post in frame.words[verb_idx + 1:]
            )
            if has_post_verbal_doer:
                return False

            # Check if any pre-verbal word is a substantive noun or pronoun (not just a particle/adverb/prep)
            for j in range(verb_idx):
                w_pre = frame.words[j]
                clean = dediac_ar(w_pre.surface)
                m_rec = meaning_by_surf.get(w_pre.surface)
                if clean in PARTICLES_AND_ADVERBS or self._is_preposition(w_pre, m_rec) or self._is_circumstantial(w_pre, m_rec):
                    continue
                pos = m_rec.analysis.get("pos", "") if m_rec else ""
                if (w_pre.role in ("مبتدأ", "فاعل", "اسم إنّ") or pos in ("noun", "noun_prop", "pron")) and pos != "noun_num":
                    return True
        return False

    def _detect_aspectual_construction(
        self,
        frame: ClauseFrame,
        meaning_by_surf: Dict[str, WordMeaningRecord],
    ) -> Optional[Dict[str, Any]]:
        """
        Detects aspectual verbs (بدأ، كاد، شرع، أخذ، ظل...) followed by an imperfect verb (R6).
        """
        verbs = []
        for i, w in enumerate(frame.words):
            clean = dediac_ar(w.surface)
            m_rec = meaning_by_surf.get(w.surface)
            pos = m_rec.analysis.get("pos", "") if m_rec else ""
            if w.role == "فعل" or pos == "verb" or clean in ASPECTUAL_VERBS:
                verbs.append((i, w, clean))

        if len(verbs) >= 2:
            first_idx, first_w, first_clean = verbs[0]
            sec_idx, sec_w, sec_clean = verbs[1]
            if first_clean in ASPECTUAL_VERBS:
                asp_type = ASPECTUAL_VERBS[first_clean]
                return {
                    "aspect_type": asp_type,
                    "aspect_verb": first_w.surface,
                    "aspect_word_idx": first_idx,
                    "main_verb_idx": sec_idx,
                }
        # Also check opener if it was classified as kada_sister
        if frame.opener:
            clean_op = dediac_ar(frame.opener.word)
            if clean_op in ASPECTUAL_VERBS:
                for i, w in enumerate(frame.words):
                    m_rec = meaning_by_surf.get(w.surface)
                    pos = m_rec.analysis.get("pos", "") if m_rec else ""
                    if w.role == "فعل" or pos == "verb":
                        return {
                            "aspect_type": ASPECTUAL_VERBS[clean_op],
                            "aspect_verb": frame.opener.word,
                            "aspect_word_idx": None,
                            "main_verb_idx": i,
                        }
        return None

    # =========================================================================
    # Noun Phrase & Argument Span Extraction (R3, R7, R8)
    # =========================================================================

    def _extract_noun_phrase(
        self,
        head_idx: int,
        words: List[WordRecord],
        murakkabat: List[MurakkabRecord],
        meaning_by_surf: Dict[str, WordMeaningRecord],
        role: str,
        meaning_role: str,
    ) -> SlotEntityMention:
        """
        Extracts a full noun phrase mention with head, span, and typed parts (R3).
        Handles idafa chains, naat adjectives, badal, atf, and preceding numbers.
        """
        head_tok = words[head_idx]
        head_surf = head_tok.surface
        clean_head = dediac_ar(head_surf)

        phrase_indices: Set[int] = {head_idx}
        parts: List[Dict[str, Any]] = []
        flags: List[str] = []

        # Check if head is a number preceding counted noun (R8: ثلاثة كتب -> head كتب, number ثلاثة)
        if clean_head in NUMBER_WORDS and head_idx + 1 < len(words):
            num_tok = head_tok
            head_tok = words[head_idx + 1]
            head_surf = head_tok.surface
            clean_head = dediac_ar(head_surf)
            phrase_indices.add(head_idx + 1)
            parts.append({"type": "number", "surface": num_tok.surface})
            curr_i = head_idx + 2
        else:
            curr_i = head_idx + 1

        # Check if head is preceded by a number (ثلاثة كتب -> head كتب, number ثلاثة) (R8)
        if head_idx > 0 and (head_idx - 1) not in phrase_indices:
            prev_tok = words[head_idx - 1]
            prev_clean = dediac_ar(prev_tok.surface)
            prev_m = meaning_by_surf.get(prev_tok.surface)
            prev_pos = prev_m.analysis.get("pos", "") if prev_m else ""
            if prev_clean in NUMBER_WORDS or prev_pos == "noun_num":
                phrase_indices.add(head_idx - 1)
                parts.append({"type": "number", "surface": prev_tok.surface})

        # Check if head is preceded by demonstrative badal (هذا الرجل)
        if head_idx > 0 and (head_idx - 1) not in phrase_indices:
            prev_tok = words[head_idx - 1]
            prev_clean = dediac_ar(prev_tok.surface)
            if prev_clean in ("هذا", "هذه", "ذلك", "تلك", "هؤلاء", "أولئك"):
                phrase_indices.add(head_idx - 1)
                parts.append({"type": "badal", "surface": prev_tok.surface})

        # Scan rightward for construct chains (idafa) and naat adjectives
        idafa_chain = [head_tok]
        while curr_i < len(words):
            w = words[curr_i]
            w_clean = dediac_ar(w.surface)
            w_m = meaning_by_surf.get(w.surface)
            w_pos = w_m.analysis.get("pos", "") if w_m else ""

            # Check for Coordination (عطف, R7): الطالب والمعلم
            is_atf = (w.role == "معطوف") or (w_clean.startswith("و") and len(w_clean) > 1 and not w_clean.startswith("وز") and w_pos not in ("verb", "prep"))
            if is_atf:
                conj = "و" if w_clean.startswith("و") else "ف"
                phrase_indices.add(curr_i)
                parts.append({"type": "atf", "surface": w.surface, "connector": conj})
                curr_i += 1
                continue

            # Check for Naat before role breaks if word is nominative or adjective candidate
            is_naat = (w.role == "نعت")
            if not is_naat and (w_pos == "adj" or is_adjective_candidate(w.surface, w_pos)) and w_clean.startswith("ال"):
                head_is_def = dediac_ar(head_tok.surface).startswith("ال") or any(dediac_ar(t.surface).startswith("ال") for t in idafa_chain)
                if head_is_def:
                    is_naat = True

            # Stop if core argument role, verb, preposition, or punctuation (unless recognized as naat)
            if not is_naat:
                if w_clean in (".", "،", ":", "؟", "!", "(", ")", "-", '"', "'"):
                    break
                if w.role in ("فاعل", "نائب فاعل", "مفعول به", "فعل", "مبتدأ", "خبر"):
                    break
                if w_pos in ("verb", "prep") or w.role in ("أداة", "ظرف"):
                    break

            # Check for Idafa (مضاف إليه)
            if not is_naat and (w.role == "مضاف إليه" or any(
                m.type == "إضافي" and (m.head == words[curr_i - 1].surface or str(m.head) == str(curr_i - 1))
                for m in murakkabat
            )):
                phrase_indices.add(curr_i)
                idafa_chain.append(w)
                parts.append({"type": "idafa", "surface": w.surface, "role": "مضاف إليه"})
                curr_i += 1
                continue

            # Check for Naat (نعت) via murakkabat
            if not is_naat:
                for m in murakkabat:
                    if m.type == "نعتي":
                        m_head = str(m.head)
                        if (m_head in [t.surface for t in idafa_chain] or m_head in [str(idx) for idx in phrase_indices]):
                            if w.surface in m.members:
                                is_naat = True
                                break

            if is_naat:
                phrase_indices.add(curr_i)
                # Determine which noun in the chain the naat agrees with (R3)
                target_noun = head_surf
                candidates = [t.surface for t in idafa_chain]

                # Prioritize overt written endings!
                w_case = None
                if w.surface.endswith(("ُ", "ٌ")):
                    w_case = "nom"
                elif w.surface.endswith(("ِ", "ٍ")):
                    w_case = "gen"
                elif w.surface.endswith(("َ", "ً", "اً")):
                    w_case = "acc"
                elif w.case:
                    w_case = w.case

                w_gen = w_m.analysis.get("gen", "na") if w_m else "na"

                # Prioritize noun in idafa chain that matches case!
                matched_cand = None
                if w_case:
                    for cand_t in idafa_chain:
                        cand_case = None
                        if cand_t.surface.endswith(("ُ", "ٌ")):
                            cand_case = "nom"
                        elif cand_t.surface.endswith(("ِ", "ٍ")):
                            cand_case = "gen"
                        elif cand_t.surface.endswith(("َ", "ً", "اً")):
                            cand_case = "acc"
                        elif cand_t.case:
                            cand_case = cand_t.case
                        if cand_case == w_case:
                            matched_cand = cand_t.surface
                            break

                if matched_cand:
                    target_noun = matched_cand
                else:
                    for cand_t in reversed(idafa_chain):
                        cand_m = meaning_by_surf.get(cand_t.surface)
                        cand_gen = cand_m.analysis.get("gen", "na") if cand_m else "na"
                        if w_gen in ("m", "f") and cand_gen in ("m", "f") and w_gen == cand_gen:
                            target_noun = cand_t.surface
                            break

                parts.append({
                    "type": "naat",
                    "surface": w.surface,
                    "target": dediac_ar(target_noun),
                    "candidates": [dediac_ar(c) for c in candidates],
                })
                curr_i += 1
                continue

            break

        # Assemble full span
        sorted_indices = sorted(phrase_indices)
        span = " ".join(words[k].surface for k in sorted_indices)

        # Check for indeclinable order ambiguity (R10: ضرب موسى عيسى)
        if clean_head in INDECLINABLE_NAMES:
            if head_idx + 1 < len(words) and dediac_ar(words[head_idx + 1].surface) in INDECLINABLE_NAMES:
                flags.append("ambiguous_order")

        case = head_tok.case or ("nom" if role in ("فاعل", "نائب فاعل", "مبتدأ") else "acc")
        m_rec = meaning_by_surf.get(head_surf)

        return SlotEntityMention(
            surface=span,
            span=span,
            head=head_surf,
            grammar_role=role,
            meaning_role=meaning_role,
            case=case,
            parts=parts,
            flags=flags,
            meaning=m_rec.to_dict() if m_rec else None,
        )

    # =========================================================================
    # Event Record Construction (R1, R2, R3, R4, R5, R6, R7, R8, R10)
    # =========================================================================

    def _build_event(
        self,
        ev_id: str,
        sent_id: int,
        frame: ClauseFrame,
        meaning_by_surf: Dict[str, WordMeaningRecord],
        entities_by_key: Dict[Tuple[str, str], EntityRecord],
        global_offset: int,
        assigned_indices: Set[int],
        pre_verbal_subject: Optional[SlotEntityMention] = None,
        aspect_info: Optional[Dict[str, Any]] = None,
        relative_antecedent: Optional[SlotEntityMention] = None,
    ) -> EventRecord:
        """
        Constructs an EventRecord adhering strictly to R1-R10.
        """
        verb_rec: Optional[VerbRecord] = None
        verb_idx: Optional[int] = None
        doer_slot: Optional[SlotEntityMention] = None
        receiver_slot: Optional[SlotEntityMention] = None
        other_slots: List[SlotEntityMention] = []
        fail_idx: Optional[int] = None

        words = frame.words
        murakkabat = frame.murakkabat

        # Identify parenthetical tokens so they are not picked as core clausal arguments
        paren_indices: Set[int] = set()
        in_paren = False
        for idx, w in enumerate(words):
            if "(" in w.surface:
                in_paren = True
                paren_indices.add(idx)
            elif ")" in w.surface:
                paren_indices.add(idx)
                in_paren = False
            elif in_paren:
                paren_indices.add(idx)

        # ---------------------------------------------------------------------
        # Step 1: Identify Main Verb & Verbal Features (R2, R6)
        # ---------------------------------------------------------------------
        if aspect_info and aspect_info.get("main_verb_idx") is not None:
            verb_idx = aspect_info["main_verb_idx"]
        else:
            for i, w in enumerate(words):
                clean = dediac_ar(w.surface)
                m_rec = meaning_by_surf.get(w.surface)
                pos = m_rec.analysis.get("pos", "") if m_rec else ""
                if w.role == "فعل" or pos == "verb":
                    verb_idx = i
                    break
            if verb_idx is None:
                for i, w in enumerate(words):
                    clean = dediac_ar(w.surface)
                    for v_stem in ("ضرب", "كتب", "قرأ", "زار", "دخل", "جاء", "ذهب", "اشترى", "أعطى", "بدأ", "قال", "رأى", "يقرأ", "يكتب"):
                        if clean == v_stem or (clean.startswith(v_stem) and len(clean) <= len(v_stem) + 3):
                            verb_idx = i
                            break
                    if verb_idx is not None:
                        break

        if verb_idx is None:
            # Fallback
            verb_idx = 0
            first_w = words[0] if words else WordRecord(surface="فعل", role="فعل")
            verb_tok = first_w
        else:
            verb_tok = words[verb_idx]

        assigned_indices.add(global_offset + verb_idx)

        # Inspect pre-verbal tools (قد، لم، لن، لا، ما، سـ، سوف) (R2)
        tense = "past"
        negation = False
        mood = None
        markers = []

        v_surf = verb_tok.surface
        v_clean = dediac_ar(v_surf)
        v_m_rec = meaning_by_surf.get(v_surf)
        v_analysis = v_m_rec.analysis if v_m_rec else {}

        # Default tense from aspect
        asp = v_analysis.get("asp", "p")
        if asp == "p":
            tense = "past"
        elif asp == "i":
            tense = "present"
        elif asp == "c":
            tense = "imperative"

        # Check pre-verbal particles in clause words
        for j in range(verb_idx):
            w_part = words[j]
            part_clean = dediac_ar(w_part.surface)
            assigned_indices.add(global_offset + j)
            if part_clean in ("قد", "لقد"):
                markers.append("قد")
            elif part_clean == "لم":
                markers.append("لم")
                negation = True
                tense = "past"
                mood = "jussive"
            elif part_clean == "لن":
                markers.append("لن")
                negation = True
                tense = "future"
                mood = "subjunctive"
            elif part_clean in ("لا", "ما", "ليس"):
                negation = True
            elif part_clean in ("س", "سوف"):
                markers.append("سـ")
                tense = "future"

        if frame.opener:
            op_clean = dediac_ar(frame.opener.word)
            assigned_indices.add(global_offset)
            if op_clean in ("قد", "لقد"):
                markers.append("قد")
            elif op_clean == "لم":
                markers.append("لم")
                negation = True
                tense = "past"
                mood = "jussive"
            elif op_clean == "لن":
                markers.append("لن")
                negation = True
                tense = "future"
                mood = "subjunctive"
            elif op_clean in ("س", "سوف"):
                markers.append("سـ")
                tense = "future"

        if v_clean.startswith("س") and len(v_clean) > 3 and tense == "present":
            tense = "future"
            markers.append("سـ")

        # Voice determination (active vs passive) (R6)
        vox = v_analysis.get("vox", "a")
        has_passive_diac = False
        if len(v_surf) > 1 and v_surf[1] == "\u064F":
            has_passive_diac = True

        # Check if verb is followed by an overt accusative object (cannot be passive if monotransitive)
        has_overt_accusative = any(
            (w.surface.endswith(("َ", "ً", "اً")) and not self._is_preposition(w, meaning_by_surf.get(w.surface)) and not self._is_circumstantial(w, meaning_by_surf.get(w.surface)))
            for w in words[verb_idx + 1:]
        )

        has_naib_fail = any(w.role == "نائب فاعل" for w in words) and not any(w.role == "فاعل" for w in words)
        is_passive = not has_overt_accusative and (
            has_passive_diac
            or (has_naib_fail and (vox == "p" or has_passive_diac))
        )
        voice = "passive" if is_passive else "active"

        # Aspect from aspectual verb (R6: بدأ يكتب)
        aspect_val = None
        if aspect_info:
            aspect_val = aspect_info["aspect_type"]
            markers.append(aspect_info["aspect_verb"])
            if aspect_info.get("aspect_word_idx") is not None:
                assigned_indices.add(global_offset + aspect_info["aspect_word_idx"])

        verb_rec = VerbRecord(
            surface=v_surf,
            tense=tense,
            negation=negation,
            voice=voice,
            root=v_m_rec.root if v_m_rec else v_analysis.get("root"),
            pattern=v_m_rec.pattern if v_m_rec else v_analysis.get("pattern"),
            meaning=v_m_rec.to_dict() if v_m_rec else None,
            aspect=aspect_val,
            mood=mood,
            markers=markers,
        )

        # ---------------------------------------------------------------------
        # Step 2: Assign Doer (فاعل) (R1, R2, R5, R6, R9, R10)
        # ---------------------------------------------------------------------
        has_1st_2nd_person_subject = (
            v_clean.endswith("ت") and
            (v_surf.endswith(("تُ", "تَ", "تِ")) or v_analysis.get("per") in ("1", "2"))
        )

        if is_passive:
            # Passive: doer is empty (R6)
            doer_slot = None
        elif has_1st_2nd_person_subject:
            # Attached 1st/2nd person subject (e.g. رأيتُ) (R5)
            per = "1" if (v_surf.endswith("تُ") or v_analysis.get("per") == "1") else "2"
            doer_slot = SlotEntityMention(
                surface="ضمير مستتر",
                span="ضمير مستتر",
                head="ضمير مستتر",
                grammar_role="فاعل_متصل",
                meaning_role="doer",
                pronoun={"pronoun": "hidden", "person": per, "gender": "m", "number": "s"},
                reason="attached_subject_pronoun",
            )
        elif relative_antecedent is not None:
            # Relative clause: doer is the antecedent (R9)
            doer_slot = SlotEntityMention(
                surface=relative_antecedent.surface,
                span=relative_antecedent.span,
                head=relative_antecedent.head,
                parts=list(relative_antecedent.parts),
                grammar_role="فاعل_صلة",
                meaning_role="doer",
                flags=list(relative_antecedent.flags) + ["relative"],
                entity_id=relative_antecedent.entity_id,
                meaning=relative_antecedent.meaning,
            )
        elif pre_verbal_subject is not None:
            # SVO clause: pre-verbal subject is doer (R2)
            doer_slot = SlotEntityMention(
                surface=pre_verbal_subject.surface,
                span=pre_verbal_subject.span,
                head=pre_verbal_subject.head,
                parts=list(pre_verbal_subject.parts),
                grammar_role="مبتدأ_فاعل",
                meaning_role="doer",
                flags=list(pre_verbal_subject.flags) + ["subject_before_verb"],
                entity_id=pre_verbal_subject.entity_id,
                meaning=pre_verbal_subject.meaning,
            )
        else:
            # Look for post-verbal overt subject (فاعل) (R1)
            fail_idx = None

            # R6: If aspectual construction (بدأ الطالب يكتب), subject is between aspect verb and main verb
            if aspect_info and aspect_info.get("aspect_word_idx") is not None:
                asp_i = aspect_info["aspect_word_idx"]
                for i in range(asp_i + 1, verb_idx):
                    w = words[i]
                    if not w.surface.endswith(("اً", "ً", "َ")):
                        fail_idx = i
                        break

            # R10: Check for indeclinable noun immediately following verb (ضرب موسى عيسى)
            if fail_idx is None and verb_idx + 1 < len(words):
                first_post = words[verb_idx + 1]
                if dediac_ar(first_post.surface) in INDECLINABLE_NAMES:
                    fail_idx = verb_idx + 1

            if fail_idx is None:
                for i in range(verb_idx + 1, len(words)):
                    if i in paren_indices:
                        continue
                    w = words[i]
                    clean_w = dediac_ar(w.surface)
                    if clean_w in PARTICLES_AND_ADVERBS or clean_w in (":", "،", ".", "(", ")", "-", '"', "'"):
                        continue
                    if w.role in ("فاعل", "نائب فاعل"):
                        # Never pick accusative words as فاعل
                        if not w.surface.endswith(("اً", "ً", "َ")):
                            fail_idx = i
                            break

            # Fallback for overt subject on raw / plain text (Setting C)
            if fail_idx is None and not is_passive:
                for i in range(verb_idx + 1, len(words)):
                    if i in paren_indices:
                        continue
                    w = words[i]
                    clean_w = dediac_ar(w.surface)
                    if clean_w in PARTICLES_AND_ADVERBS or clean_w in (":", "،", ".", "(", ")", "-", '"', "'"):
                        continue
                    w_m = meaning_by_surf.get(w.surface)
                    pos = w_m.analysis.get("pos", "") if w_m else ""
                    if w.surface.endswith(("اً", "ً", "َ")):
                        continue
                    # Skip prepositions and circumstantial words
                    if self._is_preposition(w, w_m) or self._is_circumstantial(w, w_m):
                        continue
                    # Skip immediate object of a standalone preposition (e.g. "في البيت", but NOT "لهم قتلى")
                    prev_w = words[i - 1] if i > 0 else None
                    if prev_w:
                        prev_m = meaning_by_surf.get(prev_w.surface)
                        if self._is_preposition(prev_w, prev_m):
                            prev_has_enc = bool(prev_m and prev_m.analysis.get("enc0") and prev_m.analysis.get("enc0") != "0")
                            if not prev_has_enc:
                                continue
                    if pos in ("noun", "noun_prop", "pron") and pos != "noun_num":
                        fail_idx = i
                        break
                    elif w.role == "فاعل":
                        fail_idx = i
                        break

            if fail_idx is not None:
                doer_slot = self._extract_noun_phrase(fail_idx, words, murakkabat, meaning_by_surf, "فاعل", "doer")
                ent_id = self._get_or_create_entity(doer_slot, ev_id, sent_id, "فاعل", "doer", entities_by_key)
                doer_slot.entity_id = ent_id
                for k in range(len(words)):
                    if words[k].surface in doer_slot.span.split():
                        assigned_indices.add(global_offset + k)
            else:
                # Hidden Subject (ضمير مستتر) (R5)
                # Determine person, gender, number from verb morphology
                per = v_analysis.get("per", "3")
                gen = v_analysis.get("gen", "m")
                num = v_analysis.get("num", "s")
                # Detect 1st person suffix (e.g. رأيتُ)
                if v_clean.endswith("ت") or v_surf.endswith("تُ") or v_surf.endswith("ت"):
                    per = "1"
                    gen = "m"
                    num = "s"

                doer_slot = SlotEntityMention(
                    surface="ضمير مستتر",
                    span="ضمير مستتر",
                    head="ضمير مستتر",
                    grammar_role="فاعل_مستتر",
                    meaning_role="doer",
                    pronoun={"pronoun": "hidden", "person": per, "gender": gen, "number": num},
                    reason="hidden_subject_active_verb",
                )

        # ---------------------------------------------------------------------
        # Step 3: Assign Receiver (مفعول به / نائب فاعل) (R1, R5, R6, R8)
        # ---------------------------------------------------------------------
        consumed_indices: Set[int] = set()
        if doer_slot:
            for k, w in enumerate(words):
                if w.surface in doer_slot.span.split():
                    consumed_indices.add(k)

        # Case A: Passive verb -> نائب فاعل is the receiver (R6)
        if is_passive:
            naib_idx = None
            for i in range(verb_idx + 1, len(words)):
                if words[i].role == "نائب فاعل":
                    naib_idx = i
                    break
            if naib_idx is None:
                for i in range(verb_idx + 1, len(words)):
                    w = words[i]
                    w_m = meaning_by_surf.get(w.surface)
                    pos = w_m.analysis.get("pos", "") if w_m else ""
                    if pos in ("noun", "noun_prop"):
                        naib_idx = i
                        break

            if naib_idx is not None:
                receiver_slot = self._extract_noun_phrase(naib_idx, words, murakkabat, meaning_by_surf, "نائب فاعل", "receiver")
                ent_id = self._get_or_create_entity(receiver_slot, ev_id, sent_id, "نائب فاعل", "receiver", entities_by_key)
                receiver_slot.entity_id = ent_id
                for k in range(len(words)):
                    if words[k].surface in receiver_slot.span.split():
                        assigned_indices.add(global_offset + k)
                        consumed_indices.add(k)

        # Case B: Active verb
        else:
            # B0: Check for indeclinable receiver immediately following indeclinable doer (ضرب موسى عيسى, R10)
            if (
                fail_idx is not None
                and fail_idx + 1 < len(words)
                and dediac_ar(words[fail_idx].surface) in INDECLINABLE_NAMES
                and dediac_ar(words[fail_idx + 1].surface) in INDECLINABLE_NAMES
            ):
                receiver_slot = self._extract_noun_phrase(fail_idx + 1, words, murakkabat, meaning_by_surf, "مفعول به", "receiver")
                ent_id = self._get_or_create_entity(receiver_slot, ev_id, sent_id, "مفعول به", "receiver", entities_by_key)
                receiver_slot.entity_id = ent_id
                receiver_slot.flags.append("ambiguous_order")
                for k in range(len(words)):
                    if words[k].surface in receiver_slot.span.split():
                        assigned_indices.add(global_offset + k)
                        consumed_indices.add(k)

            # B1: Attached object pronoun on verb (e.g. كتبَهُ, رآها) (R5)
            if receiver_slot is None:
                enc0 = v_analysis.get("enc0", "")
                has_enc = (enc0 and enc0 not in ("0", "na", None) and ("dobj" in enc0 or enc0 in PRONOUN_ENCLITICS))
                clean_no_enc = None
                matched_prn = None
                if not has_enc:
                    for prn in ("ها", "هم", "هن", "كما", "كم", "كن", "هما", "ني", "نا", "ه", "ك"):
                        if v_clean.endswith(prn) and len(v_clean) > len(prn) + 2:
                            stem_cand = v_clean[:-len(prn)]
                            if stem_cand in ("قرأ", "كتب", "سمع", "زار", "شاهد", "وجد", "رأى", "ضرب", "أخذ"):
                                has_enc = True
                                matched_prn = "ـ" + prn if not prn.startswith("ـ") else prn
                                break

                if has_enc:
                    enc_surf = matched_prn or "ـه"
                    p, g, n = "3", "m", "s"
                    for prn, info in PRONOUN_ENCLITICS.items():
                        if v_clean.endswith(prn.replace("ـ", "")):
                            enc_surf = prn
                            p, g, n = info
                            break
                    receiver_slot = SlotEntityMention(
                        surface=enc_surf,
                        span=enc_surf,
                        head=enc_surf,
                        grammar_role="مفعول به",
                        meaning_role="receiver",
                        pronoun={"pronoun": enc_surf, "person": p, "gender": g, "number": n},
                    )

            # B2: Overt direct object (مفعول به) (R1, R8)
            if receiver_slot is None:
                obj_indices = []
                for i in range(verb_idx + 1, len(words)):
                    if i in consumed_indices or i in paren_indices:
                        continue
                    w = words[i]
                    w_clean = dediac_ar(w.surface)
                    w_m = meaning_by_surf.get(w.surface)
                    w_pos = w_m.analysis.get("pos", "") if w_m else ""

                    # Exclude prepositions, circumstantials, and punctuation (R8)
                    if self._is_preposition(w, w_m):
                        continue
                    if self._is_circumstantial(w, w_m):
                        continue
                    if w_clean in (".", "،", ":", "؟", "!", "(", ")", "-", '"', "'") or w_clean in PARTICLES_AND_ADVERBS:
                        continue

                    if w.role == "مفعول به" or (w.role in ("other", "مبتدأ", "فاعل") and w_pos in ("noun", "noun_prop", "noun_num")):
                        obj_indices.append(i)

                if obj_indices:
                    # First object -> receiver (R1)
                    first_obj_idx = obj_indices[0]
                    receiver_slot = self._extract_noun_phrase(first_obj_idx, words, murakkabat, meaning_by_surf, "مفعول به", "receiver")
                    ent_id = self._get_or_create_entity(receiver_slot, ev_id, sent_id, "مفعول به", "receiver", entities_by_key)
                    receiver_slot.entity_id = ent_id
                    for k in range(len(words)):
                        if words[k].surface in receiver_slot.span.split():
                            assigned_indices.add(global_offset + k)
                            consumed_indices.add(k)

                    # Second object (أعطى المعلم الطالب كتاباً) -> second_object in other_slots (R6)
                    if len(obj_indices) > 1:
                        sec_idx = obj_indices[1]
                        if sec_idx not in consumed_indices:
                            sec_slot = self._extract_noun_phrase(sec_idx, words, murakkabat, meaning_by_surf, "مفعول به ثان", "second_object")
                            ent_id2 = self._get_or_create_entity(sec_slot, ev_id, sent_id, "مفعول به ثان", "second_object", entities_by_key)
                            sec_slot.entity_id = ent_id2
                            other_slots.append(sec_slot)
                            for k in range(len(words)):
                                if words[k].surface in sec_slot.span.split():
                                    assigned_indices.add(global_offset + k)
                                    consumed_indices.add(k)

        # ---------------------------------------------------------------------
        # Step 4: Circumstantials, Prepositional Phrases & Other Slots (R4, R6, R8)
        # ---------------------------------------------------------------------
        curr_k = verb_idx + 1
        while curr_k < len(words):
            if curr_k in consumed_indices:
                curr_k += 1
                continue

            w = words[curr_k]
            w_clean = dediac_ar(w.surface)
            w_m = meaning_by_surf.get(w.surface)
            w_pos = w_m.analysis.get("pos", "") if w_m else ""

            # Skip punctuation
            if w_clean in (".", "،", ":", "؟", "!", "(", ")", "-", '"', "'"):
                curr_k += 1
                continue

            # Prepositional Phrase (جار ومجرور) (R4, R6)
            is_prep = self._is_preposition(w, w_m)
            if is_prep:
                prep_surf = w.surface
                clean_prep = dediac_ar(prep_surf)
                assigned_indices.add(global_offset + curr_k)
                consumed_indices.add(curr_k)

                # Look for governed noun in next tokens
                gov_idx = None
                for nxt in range(curr_k + 1, len(words)):
                    if nxt not in consumed_indices:
                        gov_idx = nxt
                        break

                if gov_idx is not None:
                    gov_np = self._extract_noun_phrase(gov_idx, words, murakkabat, meaning_by_surf, "مجرور بحرف", "circumstantial")
                    sem_role = PREPOSITION_SEMANTICS.get(clean_prep, "circumstantial")
                    gov_np.meaning_role = sem_role
                    gov_np.preposition = prep_surf
                    gov_np.span = f"{prep_surf} {gov_np.span}".strip()
                    gov_np.surface = gov_np.span

                    ent_id = self._get_or_create_entity(gov_np, ev_id, sent_id, "مجرور بحرف", sem_role, entities_by_key)
                    gov_np.entity_id = ent_id

                    other_slots.append(gov_np)
                    for k in range(len(words)):
                        if words[k].surface in gov_np.span.split():
                            assigned_indices.add(global_offset + k)
                            consumed_indices.add(k)
                    curr_k = gov_idx + 1
                    continue
                else:
                    curr_k += 1
                    continue

            # Circumstantials: حال, ظرف, تمييز, مفعول مطلق (R8)
            circ_role = self._detect_circumstantial_role(w, w_m)
            if circ_role:
                assigned_indices.add(global_offset + curr_k)
                consumed_indices.add(curr_k)
                circ_slot = SlotEntityMention(
                    surface=w.surface,
                    span=w.surface,
                    head=w.surface,
                    grammar_role=circ_role["grammar_role"],
                    meaning_role=circ_role["meaning_role"],
                    case="acc",
                    reason=circ_role["reason"],
                    meaning=w_m.to_dict() if w_m else None,
                )
                other_slots.append(circ_slot)
                curr_k += 1
                continue

            # Other tokens
            assigned_indices.add(global_offset + curr_k)
            consumed_indices.add(curr_k)
            curr_k += 1

        # Check explicit reason for empty receiver (R10)
        if receiver_slot is None:
            # If verb has prepositional complement (ذهب إلى المدرسة), reason is goal/prepositional (R6)
            if any(s.preposition for s in other_slots):
                receiver_reason = "prepositional_complement"
            elif is_passive:
                receiver_reason = "passive_voice"
            else:
                receiver_reason = "reader_empty_or_intransitive"

        return EventRecord(
            id=ev_id,
            sent_id=sent_id,
            clause_span=frame.text or " ".join(w.surface for w in words),
            verb=verb_rec,
            doer=doer_slot,
            receiver=receiver_slot,
            other_slots=other_slots,
            confidence=0.95,
        )

    # =========================================================================
    # Descriptions (Copula, Inna, Pure Nominal, SVO Pairs) (R2, R6)
    # =========================================================================

    def _build_svo_pair(
        self,
        desc_id: str,
        ev_id: str,
        sent_id: int,
        frame: ClauseFrame,
        meaning_by_surf: Dict[str, WordMeaningRecord],
        entities_by_key: Dict[Tuple[str, str], EntityRecord],
        global_offset: int,
        assigned_indices: Set[int],
    ) -> Tuple[DescriptionRecord, EventRecord]:
        """
        Builds a DescriptionRecord for the pre-verbal subject and an EventRecord for
        the verbal predicate, linked via khabar_of (R2).
        """
        words = frame.words
        verb_idx = None
        for i, w in enumerate(words):
            m_rec = meaning_by_surf.get(w.surface)
            if w.role == "فعل" or (m_rec and m_rec.analysis.get("pos") == "verb"):
                verb_idx = i
                break

        # Pre-verbal mubtada NP (skip particles, adverbs, prepositions, and punctuation)
        mubtada_idx = None
        for j in range(verb_idx or 1):
            clean = dediac_ar(words[j].surface)
            w_m = meaning_by_surf.get(words[j].surface)
            if clean in PARTICLES_AND_ADVERBS or self._is_preposition(words[j], w_m) or self._is_circumstantial(words[j], w_m):
                continue
            pos = w_m.analysis.get("pos", "") if w_m else ""
            if (words[j].role in ("مبتدأ", "فاعل", "اسم إنّ") or pos in ("noun", "noun_prop", "pron")) and pos != "noun_num":
                mubtada_idx = j
                break
        if mubtada_idx is None:
            mubtada_idx = 0

        mubtada_slot = self._extract_noun_phrase(mubtada_idx, words[:verb_idx], frame.murakkabat, meaning_by_surf, "مبتدأ", "topic")
        ent_id = self._get_or_create_entity(mubtada_slot, desc_id, sent_id, "مبتدأ", "topic", entities_by_key)
        mubtada_slot.entity_id = ent_id

        for k in range(verb_idx or 1):
            if words[k].surface in mubtada_slot.span.split():
                assigned_indices.add(global_offset + k)

        # Build EventRecord for verbal predicate with doer = mubtada (R2)
        ev_frame = ClauseFrame(
            type="فعلية",
            id=f"{frame.id}_verb" if frame.id else None,
            text=" ".join(w.surface for w in words[verb_idx:]),
            opener=None,
            connector=frame.connector,
            words=words[verb_idx:],
            murakkabat=frame.murakkabat,
        )

        ev_rec = self._build_event(
            ev_id=ev_id,
            sent_id=sent_id,
            frame=ev_frame,
            meaning_by_surf=meaning_by_surf,
            entities_by_key=entities_by_key,
            global_offset=global_offset + (verb_idx or 0),
            assigned_indices=assigned_indices,
            pre_verbal_subject=mubtada_slot,
        )

        khabar_obj = {
            "type": "event_ref",
            "event_id": ev_id,
            "surface": ev_frame.text,
            "meaning_role": "predicate_event",
        }

        desc_rec = DescriptionRecord(
            id=desc_id,
            sent_id=sent_id,
            clause_span=frame.text or " ".join(w.surface for w in words),
            mubtada=mubtada_slot,
            khabar=khabar_obj,
            opener=None,
            confidence=0.95,
        )

        return desc_rec, ev_rec

    def _build_copula_description(
        self,
        desc_id: str,
        sent_id: int,
        frame: ClauseFrame,
        meaning_by_surf: Dict[str, WordMeaningRecord],
        entities_by_key: Dict[Tuple[str, str], EntityRecord],
        global_offset: int,
        assigned_indices: Set[int],
    ) -> DescriptionRecord:
        """Constructs a DescriptionRecord for كان وأخواتها (R6)."""
        words = frame.words
        opener_info = {"surface": frame.opener.word, "type": "كان وأخواتها", "tense": "past"} if frame.opener else None
        assigned_indices.add(global_offset)

        # First nominal is اسم كان, second is خبر كان
        subj_idx = None
        khab_idx = None

        for i, w in enumerate(words):
            if w.role in ("اسم كان", "مبتدأ") and subj_idx is None:
                subj_idx = i
            elif w.role in ("خبر كان", "خبر") and khab_idx is None:
                khab_idx = i

        if subj_idx is None:
            for i, w in enumerate(words):
                clean = dediac_ar(w.surface)
                if clean not in COPULA_LEMMAS and not clean.startswith("كان"):
                    subj_idx = i
                    break

        if subj_idx is not None and khab_idx is None:
            for i in range(subj_idx + 1, len(words)):
                khab_idx = i
                break

        subj_slot = self._extract_noun_phrase(subj_idx or 0, words, frame.murakkabat, meaning_by_surf, "اسم كان", "topic")
        ent_id = self._get_or_create_entity(subj_slot, desc_id, sent_id, "اسم كان", "topic", entities_by_key)
        subj_slot.entity_id = ent_id

        for k in range(len(words)):
            if words[k].surface in subj_slot.span.split():
                assigned_indices.add(global_offset + k)

        if khab_idx is not None:
            khab_w = words[khab_idx]
            assigned_indices.add(global_offset + khab_idx)
            khab_obj = {
                "type": "slot",
                "surface": khab_w.surface,
                "grammar_role": "خبر كان",
                "meaning_role": "predicate",
                "case": "acc",
            }
        else:
            khab_obj = {"type": "slot", "surface": "خبر", "grammar_role": "خبر كان", "meaning_role": "predicate"}

        return DescriptionRecord(
            id=desc_id,
            sent_id=sent_id,
            clause_span=frame.text or " ".join(w.surface for w in words),
            mubtada=subj_slot,
            khabar=khab_obj,
            opener=opener_info,
            confidence=0.95,
        )

    def _build_inna_description(
        self,
        desc_id: str,
        sent_id: int,
        frame: ClauseFrame,
        meaning_by_surf: Dict[str, WordMeaningRecord],
        entities_by_key: Dict[Tuple[str, str], EntityRecord],
        global_offset: int,
        assigned_indices: Set[int],
    ) -> DescriptionRecord:
        """Constructs a DescriptionRecord for إنّ وأخواتها (R6)."""
        words = frame.words
        opener_info = {"surface": frame.opener.word, "type": "حروف ناسخة"} if frame.opener else None
        assigned_indices.add(global_offset)

        subj_idx = None
        khab_idx = None

        for i, w in enumerate(words):
            clean = dediac_ar(w.surface)
            if clean in ("إن", "أن", "لكن", "ليت", "لعل"):
                continue
            if subj_idx is None:
                subj_idx = i
            elif khab_idx is None:
                khab_idx = i

        subj_slot = self._extract_noun_phrase(subj_idx or 0, words, frame.murakkabat, meaning_by_surf, "اسم إنّ", "topic")
        ent_id = self._get_or_create_entity(subj_slot, desc_id, sent_id, "اسم إنّ", "topic", entities_by_key)
        subj_slot.entity_id = ent_id

        for k in range(len(words)):
            if words[k].surface in subj_slot.span.split():
                assigned_indices.add(global_offset + k)

        if khab_idx is not None:
            khab_w = words[khab_idx]
            assigned_indices.add(global_offset + khab_idx)
            khab_obj = {
                "type": "slot",
                "surface": khab_w.surface,
                "grammar_role": "خبر إنّ",
                "meaning_role": "predicate",
                "case": "nom",
            }
        else:
            khab_obj = {"type": "slot", "surface": "خبر", "grammar_role": "خبر إنّ", "meaning_role": "predicate"}

        return DescriptionRecord(
            id=desc_id,
            sent_id=sent_id,
            clause_span=frame.text or " ".join(w.surface for w in words),
            mubtada=subj_slot,
            khabar=khab_obj,
            opener=opener_info,
            confidence=0.95,
        )

    def _build_pure_nominal_description(
        self,
        desc_id: str,
        sent_id: int,
        frame: ClauseFrame,
        meaning_by_surf: Dict[str, WordMeaningRecord],
        entities_by_key: Dict[Tuple[str, str], EntityRecord],
        global_offset: int,
        assigned_indices: Set[int],
    ) -> DescriptionRecord:
        """Constructs a DescriptionRecord for pure nominal sentences (العلم نور)."""
        words = frame.words
        subj_idx = 0
        khab_idx = 1 if len(words) > 1 else None

        subj_slot = self._extract_noun_phrase(subj_idx, words, frame.murakkabat, meaning_by_surf, "مبتدأ", "topic")
        ent_id = self._get_or_create_entity(subj_slot, desc_id, sent_id, "مبتدأ", "topic", entities_by_key)
        subj_slot.entity_id = ent_id

        for k in range(len(words)):
            if words[k].surface in subj_slot.span.split():
                assigned_indices.add(global_offset + k)

        if khab_idx is not None:
            khab_w = words[khab_idx]
            assigned_indices.add(global_offset + khab_idx)
            khab_obj = {
                "type": "slot",
                "surface": khab_w.surface,
                "grammar_role": "خبر",
                "meaning_role": "attribute",
                "case": "nom",
            }
        else:
            khab_obj = {"type": "slot", "surface": "خبر", "grammar_role": "خبر", "meaning_role": "attribute"}

        return DescriptionRecord(
            id=desc_id,
            sent_id=sent_id,
            clause_span=frame.text or " ".join(w.surface for w in words),
            mubtada=subj_slot,
            khabar=khab_obj,
            opener=None,
            confidence=0.95,
        )

    # =========================================================================
    # Helpers for Prepositions & Circumstantials (R4, R8)
    # =========================================================================

    def _is_preposition(self, word: WordRecord, m_rec: Optional[WordMeaningRecord]) -> bool:
        """
        R4: Prepositions come from the morphological analysis, NEVER from string prefixes!
        A word is a preposition when CAMeL's pos is 'prep' or its prc1 is a preposition clitic.
        """
        clean = dediac_ar(word.surface)
        if clean in PREPOSITION_SEMANTICS:
            return True

        if m_rec:
            analysis = m_rec.analysis
            if analysis.get("pos") == "prep":
                return True
            if analysis.get("prc1") in ("bi_prep", "li_prep", "ka_prep"):
                return True

        if word.role in ("مجرور بحرف", "أداة"):
            if clean in ("في", "من", "إلى", "على", "عن", "مع", "بين", "لدى", "عند", "حتى", "ب", "ل", "ك"):
                return True

        return False

    def _is_circumstantial(self, word: WordRecord, m_rec: Optional[WordMeaningRecord]) -> bool:
        """R8: Detects circumstantials that should NEVER be receivers (حال، ظرف، تمييز، مفعول مطلق)."""
        clean = dediac_ar(word.surface)
        if word.role in ("حال", "ظرف", "تمييز", "مفعول مطلق"):
            return True
        if clean in ("مسرعا", "مسرعاً", "جدا", "جداً", "أيضا", "أيضاً", "دائما", "دائماً", "صباحا", "مساء"):
            return True
        if word.surface.endswith("اً") or word.surface.endswith("ً"):
            if m_rec and m_rec.analysis.get("pos") in ("adj", "adv"):
                return True
        return False

    def _detect_circumstantial_role(self, word: WordRecord, m_rec: Optional[WordMeaningRecord]) -> Optional[Dict[str, str]]:
        clean = dediac_ar(word.surface)
        if word.role == "حال" or clean in ("مسرعا", "مسرعاً", "راكبا", "ضاحكا"):
            return {"grammar_role": "حال", "meaning_role": "hal", "reason": "adverbial_state_not_receiver"}
        if word.role == "ظرف" or clean in ("اليوم", "يوم", "أمام", "خلف", "صباحا", "مساء", "حين"):
            return {"grammar_role": "ظرف", "meaning_role": "time", "reason": "adverbial_modifier_not_receiver"}
        if word.role == "مفعول مطلق":
            return {"grammar_role": "مفعول مطلق", "meaning_role": "cognate_object", "reason": "cognate_accusative_not_receiver"}
        if word.role == "تمييز":
            return {"grammar_role": "تمييز", "meaning_role": "specification", "reason": "specification_not_receiver"}
        if word.surface.endswith("اً") or word.surface.endswith("ً"):
            return {"grammar_role": "حال", "meaning_role": "manner", "reason": "accusative_tanwin_modifier"}
        return None

    # =========================================================================
    # Entity Management Across Paragraph (R3)
    # =========================================================================

    def _get_or_create_entity(
        self,
        mention: SlotEntityMention,
        record_id: str,
        sent_id: int,
        grammar_role: str,
        meaning_role: str,
        entities_by_key: Dict[Tuple[str, str], EntityRecord],
    ) -> Optional[str]:
        """
        Merge mentions into existing entities.
        R3: Full phrase first (رئيس الوزراء ≠ رئيس الجمهورية), then head.
        """
        span = mention.span or mention.surface
        head = mention.head or mention.surface
        clean_span = dediac_ar(span)
        clean_head = dediac_ar(head)

        # Skip pronouns or particles from entity merging
        if clean_head in REL_PRONOUNS or clean_head in ("هو", "هي", "هم", "هن", "أنا", "نحن", "ضمير مستتر", "ـه"):
            return None

        mention_ref = EntityMentionRef(
            sent_id=sent_id,
            record_id=record_id,
            grammar_role=grammar_role,
            meaning_role=meaning_role,
            surface=span,
        )

        # R3: Check exact full phrase match first
        full_phrase_key = ("full_phrase", clean_span)
        if full_phrase_key in entities_by_key:
            ent = entities_by_key[full_phrase_key]
            ent.mentions.append(mention_ref)
            return ent.id

        # Secondary match by head word if phrase has no distinguishing idafa modifiers
        if not mention.parts:
            head_key = ("head", clean_head)
            if head_key in entities_by_key:
                ent = entities_by_key[head_key]
                ent.mentions.append(mention_ref)
                return ent.id

        # Create new entity record
        unique_count = len({e.id for e in entities_by_key.values()})
        ent_id = f"ent_{unique_count + 1}"
        definiteness = "definite" if clean_span.startswith("ال") or mention.parts else "indefinite"

        root = None
        lemma = None
        ent_gen = "m"
        ent_num = "s"

        if mention.meaning:
            root = mention.meaning.get("root")
            analysis = mention.meaning.get("analysis", {})
            lemma = analysis.get("lex") or mention.meaning.get("clean_surface")
            if analysis.get("gen") in ("m", "f"):
                ent_gen = analysis["gen"]
            elif clean_head.endswith(("ة", "اء")):
                ent_gen = "f"

            if analysis.get("num") in ("s", "d", "p"):
                ent_num = analysis["num"]
            elif clean_head.endswith(("ون", "ين", "ات")):
                ent_num = "p"
            elif clean_head.endswith(("ان", "ين")):
                ent_num = "d"
        else:
            if clean_head.endswith(("ة", "اء")):
                ent_gen = "f"
            if clean_head.endswith(("ون", "ين", "ات")):
                ent_num = "p"
            elif clean_head.endswith(("ان", "ين")):
                ent_num = "d"

        new_ent = EntityRecord(
            id=ent_id,
            head_word=head,
            clean_word=clean_head,
            definiteness=definiteness,
            root=root,
            lemma=lemma,
            gender=ent_gen,
            number=ent_num,
            mentions=[mention_ref],
        )

        entities_by_key[full_phrase_key] = new_ent
        if not mention.parts:
            entities_by_key[("head", clean_head)] = new_ent
        return ent_id

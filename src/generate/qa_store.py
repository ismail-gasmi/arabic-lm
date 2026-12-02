"""
Frame QA Store: Stored Frame Question Answering and Retrieval.

Implements Task 13 Step W4:
  1. Frame Store indexed by verb root, slot head roots, and all constituent roots.
  2. Question Parser: identifies question particle/pronoun and maps to target slot:
     - من -> فاعل / مبتدأ
     - ماذا / ما -> مفعول به
     - أين -> جار ومجرور / ظرف (مكان)
     - متى -> ظرف (زمان)
     - لماذا / لم -> سبب
     - كيف -> حال / جار ومجرور
     - هل / أ -> yes/no verification
  3. Structured Frame Matcher matching verb root and known slot roots.
  4. Answer Realization via FrameRealizer (W2).
  5. Baselines:
     - Surface word overlap (token Jaccard / count)
     - Root overlap (root Jaccard / count)

Invariants:
  - Answers only single-sentence questions whose information is within one stored frame.
  - Zero cross-sentence reasoning.
  - Peak RAM strictly < 3.5 GB.
"""

from typing import Any, Dict, List, Optional, Set, Tuple, Union
import copy
import re

from structure.frame import ClauseFrame, OpenerRecord, ConnectorRecord, WordRecord, MurakkabRecord
from structure.analyze import get_disambiguator, tokenize_sentence
from generate.realize_word import normalize_root
from generate.realize_frame import FrameRealizer


# Question particle to target syntactic slot mapping
QUESTION_SLOT_MAP: Dict[str, List[str]] = {
    "من": ["فاعل", "مبتدأ", "نائب فاعل"],
    "مَن": ["فاعل", "مبتدأ", "نائب فاعل"],
    "ماذا": ["مفعول به", "مفعول", "خبر"],
    "ما": ["مفعول به", "مفعول", "خبر"],
    "أين": ["جار ومجرور", "ظرف"],
    "اين": ["جار ومجرور", "ظرف"],
    "متى": ["ظرف", "جار ومجرور"],
    "لماذا": ["سبب", "جار ومجرور"],
    "لم": ["سبب"],
    "كيف": ["حال", "جار ومجرور"],
    "هل": ["_yes_no_"],
    "أ": ["_yes_no_"],
    "ء": ["_yes_no_"],
}


class FrameQAStore:
    """
    Indexed repository of ClauseFrames supporting root-based semantic retrieval,
    question answering, and baseline comparisons.
    """

    def __init__(self, realizer: Optional[FrameRealizer] = None):
        self.realizer = realizer or FrameRealizer()
        self.frames: Dict[str, ClauseFrame] = {}
        self.sentence_texts: Dict[str, str] = {}
        self.sentence_words: Dict[str, List[str]] = {}

        # Inverted Indices
        # root -> set of frame_ids
        self.verb_root_index: Dict[str, Set[str]] = {}
        # (slot_name, root) -> set of frame_ids
        self.slot_root_index: Dict[Tuple[str, str], Set[str]] = {}
        # root -> set of frame_ids (any root in sentence)
        self.all_roots_index: Dict[str, Set[str]] = {}
        # surface_word -> set of frame_ids
        self.surface_word_index: Dict[str, Set[str]] = {}

        # Frame metadata cache: frame_id -> Dict of extracted roots
        self.frame_roots: Dict[str, Dict[str, Any]] = {}

    def clear(self):
        """Reset the store and all indices."""
        self.frames.clear()
        self.sentence_texts.clear()
        self.sentence_words.clear()
        self.verb_root_index.clear()
        self.slot_root_index.clear()
        self.all_roots_index.clear()
        self.surface_word_index.clear()
        self.frame_roots.clear()

    @staticmethod
    def extract_word_root(word: str) -> Optional[str]:
        """Extract primary normalized root for a surface word via CAMeL disambiguator."""
        if not word or len(word.strip()) == 0:
            return None
        clean = word.strip()
        # Skip pure punctuation
        if re.match(r"^[،؛؟!؟\.\,\:\;\(\)\[\]\{\}\<\>«»\"\'\-\/\\\—\–\…]+$", clean):
            return None
        mle = get_disambiguator()
        try:
            res = mle.disambiguate([clean])
            if res and res[0].analyses:
                raw_root = res[0].analyses[0].analysis.get("root")
                if raw_root:
                    rads = normalize_root(raw_root)
                    if rads:
                        return ".".join(rads)
        except Exception:
            pass
        return None

    @classmethod
    def extract_frame_roots(cls, frame: ClauseFrame) -> Dict[str, Any]:
        """
        Extract roots from a ClauseFrame:
          - verb_roots: list of roots for verbs
          - slot_roots: dict of slot_name -> list of roots for words in that slot
          - all_roots: set of all roots found
          - surface_words: list of all surface words
        """
        verb_roots: List[str] = []
        slot_roots: Dict[str, List[str]] = {}
        all_roots: Set[str] = set()
        surface_words: List[str] = []

        # 1. Words list in frame
        words = frame.words or []
        for w in words:
            surf = getattr(w, "surface", "") or getattr(w, "word", "") or ""
            if surf:
                surface_words.append(surf)
            root = getattr(w, "root", None)
            if not root and surf:
                root = cls.extract_word_root(surf)
            if root:
                norm = ".".join(normalize_root(root)) if isinstance(root, str) else None
                if norm:
                    all_roots.add(norm)
                    pos = getattr(w, "pos", "") or ""
                    if pos == "VERB" or getattr(w, "upos", "") == "VERB":
                        verb_roots.append(norm)

        # 2. Slots dictionary
        slots = frame.slots or {}
        for slot_name, slot_val in slots.items():
            if slot_name in ("punct", "connector", "opener"):
                continue
            slot_roots[slot_name] = []
            val_list = slot_val if isinstance(slot_val, list) else [slot_val]
            for item in val_list:
                if not item:
                    continue
                if isinstance(item, dict):
                    surf = item.get("surface") or item.get("word") or item.get("form") or ""
                    root = item.get("root")
                elif hasattr(item, "surface"):
                    surf = getattr(item, "surface", "") or getattr(item, "word", "")
                    root = getattr(item, "root", None)
                else:
                    surf = str(item)
                    root = None

                if surf and surf not in surface_words:
                    surface_words.append(surf)
                if not root and surf:
                    root = cls.extract_word_root(surf)
                if root:
                    norm = ".".join(normalize_root(root)) if isinstance(root, str) else None
                    if norm:
                        slot_roots[slot_name].append(norm)
                        all_roots.add(norm)

        # If verb_roots still empty, check verb slot
        if not verb_roots and "فعل" in slot_roots:
            verb_roots.extend(slot_roots["فعل"])

        return {
            "verb_roots": verb_roots,
            "slot_roots": slot_roots,
            "all_roots": all_roots,
            "surface_words": surface_words,
        }

    def add_frame(self, frame_id: str, frame: ClauseFrame, raw_text: Optional[str] = None):
        """Index and store a ClauseFrame."""
        self.frames[frame_id] = frame
        if raw_text:
            self.sentence_texts[frame_id] = raw_text
        else:
            # Reconstruct or realize
            try:
                res = self.realizer.realize_clause(frame)
                self.sentence_texts[frame_id] = res.unvowelled
            except Exception:
                self.sentence_texts[frame_id] = ""

        # Extract roots and tokens
        roots_info = self.extract_frame_roots(frame)
        self.frame_roots[frame_id] = roots_info
        words = roots_info["surface_words"]
        self.sentence_words[frame_id] = words

        # Populate inverted indices
        for vr in roots_info["verb_roots"]:
            self.verb_root_index.setdefault(vr, set()).add(frame_id)

        for slot_name, rlist in roots_info["slot_roots"].items():
            for r in rlist:
                self.slot_root_index.setdefault((slot_name, r), set()).add(frame_id)

        for r in roots_info["all_roots"]:
            self.all_roots_index.setdefault(r, set()).add(frame_id)

        for w in words:
            self.surface_word_index.setdefault(w, set()).add(frame_id)

    # -----------------------------------------------------------------------
    # Question Parsing
    # -----------------------------------------------------------------------

    @classmethod
    def parse_question(cls, question_text: str) -> Dict[str, Any]:
        """
        Parse an input Arabic question:
          - Identifies question word / particle
          - Maps to target syntactic slots
          - Extracts query roots from the remaining words
        """
        tokens = tokenize_sentence(question_text)
        # Filter empty
        clean_tokens = [t.strip() for t in tokens if t.strip()]

        q_word: Optional[str] = None
        target_slots: List[str] = []
        q_idx: int = -1

        for idx, tok in enumerate(clean_tokens):
            bare = tok.replace("؟", "").replace("?", "").strip()
            # Check proclitic و / ف attached to question word (e.g. وهل, فمن, وماذا)
            matched_q = None
            if bare in QUESTION_SLOT_MAP:
                matched_q = bare
            elif len(bare) > 2 and bare[0] in ("و", "ف") and bare[1:] in QUESTION_SLOT_MAP:
                matched_q = bare[1:]

            if matched_q:
                q_word = matched_q
                target_slots = list(QUESTION_SLOT_MAP[matched_q])
                q_idx = idx
                break

        # Extract roots and words for the non-question tokens
        query_words: List[str] = []
        query_roots: Set[str] = set()
        verb_candidates: List[str] = []

        mle = get_disambiguator()
        words_to_analyze = [
            clean_tokens[i] for i in range(len(clean_tokens))
            if i != q_idx and clean_tokens[i] not in ("؟", "?", "،", ".")
        ]

        if words_to_analyze:
            try:
                res = mle.disambiguate(words_to_analyze)
                for d in res:
                    w = d.word
                    query_words.append(w)
                    if d.analyses:
                        top = d.analyses[0].analysis
                        raw_root = top.get("root")
                        pos = top.get("pos", "")
                        if raw_root:
                            rads = normalize_root(raw_root)
                            if rads:
                                r_str = ".".join(rads)
                                query_roots.add(r_str)
                                if pos == "verb":
                                    verb_candidates.append(r_str)
            except Exception:
                for w in words_to_analyze:
                    query_words.append(w)
                    r = cls.extract_word_root(w)
                    if r:
                        query_roots.add(r)

        return {
            "question_text": question_text,
            "question_word": q_word,
            "target_slots": target_slots,
            "query_words": query_words,
            "query_roots": query_roots,
            "verb_candidates": verb_candidates,
        }

    # -----------------------------------------------------------------------
    # Retrieval Methods
    # -----------------------------------------------------------------------

    def retrieve_by_frame_structure(
        self,
        parsed_q: Dict[str, Any],
        top_k: int = 5,
    ) -> List[Tuple[str, float]]:
        """
        Structured Frame Matching:
          Scores stored frames based on:
          1. Verb root match (+3.0)
          2. Known slot root match (+2.0 per root)
          3. General root match (+1.0 per root)
          4. Presence of target slot in candidate (+1.5)
        """
        scores: Dict[str, float] = {}
        verb_candidates = parsed_q.get("verb_candidates", [])
        query_roots = parsed_q.get("query_roots", set())
        target_slots = parsed_q.get("target_slots", [])

        # Candidates from all query roots
        candidate_ids: Set[str] = set()
        for r in query_roots:
            candidate_ids.update(self.all_roots_index.get(r, set()))

        # If no candidates found by root, fall back to all frames
        if not candidate_ids:
            candidate_ids = set(self.frames.keys())

        for fid in candidate_ids:
            info = self.frame_roots.get(fid, {})
            f_verb_roots = info.get("verb_roots", [])
            f_all_roots = info.get("all_roots", set())
            f_slot_roots = info.get("slot_roots", {})

            score = 0.0

            # 1. Verb root match
            if verb_candidates:
                for vr in verb_candidates:
                    if vr in f_verb_roots:
                        score += 3.0
                        break

            # 2. General root overlap
            shared_roots = query_roots.intersection(f_all_roots)
            score += 1.0 * len(shared_roots)

            # 3. Known slot roots match
            for slot_name, rlist in f_slot_roots.items():
                if slot_name not in target_slots:
                    shared_slot_roots = query_roots.intersection(set(rlist))
                    score += 1.5 * len(shared_slot_roots)

            # 4. Target slot presence bonus (must have the slot to answer the question)
            has_target = any(s in f_slot_roots and len(f_slot_roots[s]) > 0 for s in target_slots)
            if has_target:
                score += 1.5

            if score > 0:
                scores[fid] = score

        sorted_res = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_res[:top_k]

    def retrieve_by_surface_overlap(
        self,
        parsed_q: Dict[str, Any],
        top_k: int = 5,
    ) -> List[Tuple[str, float]]:
        """
        Baseline A: Surface word overlap (Jaccard similarity).
        """
        q_words = set(parsed_q.get("query_words", []))
        if not q_words:
            return []

        scores: Dict[str, float] = {}
        candidate_ids: Set[str] = set()
        for w in q_words:
            candidate_ids.update(self.surface_word_index.get(w, set()))

        for fid in candidate_ids:
            f_words = set(self.sentence_words.get(fid, []))
            if not f_words:
                continue
            inter = q_words.intersection(f_words)
            union = q_words.union(f_words)
            jaccard = len(inter) / max(1, len(union))
            # Also add raw intersection count
            scores[fid] = jaccard + 0.1 * len(inter)

        sorted_res = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_res[:top_k]

    def retrieve_by_root_overlap(
        self,
        parsed_q: Dict[str, Any],
        top_k: int = 5,
    ) -> List[Tuple[str, float]]:
        """
        Baseline B: Root overlap (Jaccard similarity over all roots).
        """
        q_roots = set(parsed_q.get("query_roots", []))
        if not q_roots:
            return []

        scores: Dict[str, float] = {}
        candidate_ids: Set[str] = set()
        for r in q_roots:
            candidate_ids.update(self.all_roots_index.get(r, set()))

        for fid in candidate_ids:
            f_roots = self.frame_roots.get(fid, {}).get("all_roots", set())
            if not f_roots:
                continue
            inter = q_roots.intersection(f_roots)
            union = q_roots.union(f_roots)
            jaccard = len(inter) / max(1, len(union))
            scores[fid] = jaccard + 0.1 * len(inter)

        sorted_res = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_res[:top_k]

    def retrieve_by_combined(
        self,
        parsed_q: Dict[str, Any],
        top_k: int = 5,
        w_surface: float = 1.0,
        w_root: float = 1.0,
        w_slot: float = 1.0,
    ) -> List[Tuple[str, float]]:
        """
        Combined Scorer (Task 15 Step V3):
          Score = w_surface * shared_surface_words + w_root * shared_roots + w_slot * matching_slots
          Fixed un-tuned weights: 1.0 / 1.0 / 1.0.
        """
        q_words = set(parsed_q.get("query_words", []))
        q_roots = set(parsed_q.get("query_roots", []))
        target_slots = parsed_q.get("target_slots", [])

        if not q_words and not q_roots:
            return []

        candidate_ids: Set[str] = set()
        for w in q_words:
            candidate_ids.update(self.surface_word_index.get(w, set()))
        for r in q_roots:
            candidate_ids.update(self.all_roots_index.get(r, set()))

        if not candidate_ids:
            candidate_ids = set(self.frames.keys())

        scores: Dict[str, float] = {}
        for fid in candidate_ids:
            f_words = set(self.sentence_words.get(fid, []))
            f_info = self.frame_roots.get(fid, {})
            f_all_roots = f_info.get("all_roots", set())
            f_slot_roots = f_info.get("slot_roots", {})

            # 1. Shared surface words
            s_words = len(q_words.intersection(f_words))

            # 2. Shared morphological roots
            s_roots = len(q_roots.intersection(f_all_roots))

            # 3. Matching slots: shared slot roots across known slots + target slot presence
            m_slots = sum(
                len(q_roots.intersection(set(rlist)))
                for sname, rlist in f_slot_roots.items()
                if sname not in target_slots
            )
            if any(s in f_slot_roots and len(f_slot_roots[s]) > 0 for s in target_slots):
                m_slots += 1

            total_score = (w_surface * s_words) + (w_root * s_roots) + (w_slot * m_slots)
            if total_score > 0:
                scores[fid] = total_score

        sorted_res = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_res[:top_k]

    # -----------------------------------------------------------------------
    # Question Answering Execution
    # -----------------------------------------------------------------------

    def answer_question(
        self,
        question_text: str,
        retrieval_method: str = "frame",
    ) -> Dict[str, Any]:
        """
        Complete question answering pipeline:
          1. Parse question
          2. Retrieve best matching frame
          3. Extract target slot
          4. Realize answer sentence / slot via W2 realizer
        """
        parsed_q = self.parse_question(question_text)

        if retrieval_method == "frame":
            ranked = self.retrieve_by_frame_structure(parsed_q, top_k=1)
        elif retrieval_method == "surface":
            ranked = self.retrieve_by_surface_overlap(parsed_q, top_k=1)
        elif retrieval_method == "root":
            ranked = self.retrieve_by_root_overlap(parsed_q, top_k=1)
        elif retrieval_method == "combined":
            ranked = self.retrieve_by_combined(parsed_q, top_k=1)
        else:
            raise ValueError(f"Unknown retrieval method: {retrieval_method}")

        if not ranked:
            return {
                "question": question_text,
                "retrieved_fid": None,
                "score": 0.0,
                "target_slot": None,
                "answer_phrase": "",
                "answer_sentence": "",
                "method": retrieval_method,
            }

        best_fid, best_score = ranked[0]
        frame = self.frames[best_fid]
        target_slots = parsed_q.get("target_slots", [])

        # Extract answer slot phrase
        answer_phrase = ""
        found_slot_name = None
        extracted_words: List[str] = []

        slots = frame.slots or {}
        for sname in target_slots:
            if sname in slots and slots[sname]:
                found_slot_name = sname
                val = slots[sname]
                val_list = val if isinstance(val, list) else [val]
                for item in val_list:
                    if isinstance(item, dict):
                        surf = item.get("surface") or item.get("word") or item.get("form") or ""
                    elif hasattr(item, "surface"):
                        surf = getattr(item, "surface", "") or getattr(item, "word", "")
                    else:
                        surf = str(item)
                    if surf:
                        extracted_words.append(surf)
                break

        answer_phrase = " ".join(extracted_words)

        # Realize full sentence or answer phrase
        answer_sentence = self.sentence_texts.get(best_fid, "")
        if not answer_sentence:
            try:
                res = self.realizer.realize_clause(frame)
                answer_sentence = res.unvowelled
            except Exception:
                answer_sentence = answer_phrase

        return {
            "question": question_text,
            "retrieved_fid": best_fid,
            "score": best_score,
            "target_slot": found_slot_name,
            "answer_phrase": answer_phrase,
            "answer_sentence": answer_sentence,
            "method": retrieval_method,
        }

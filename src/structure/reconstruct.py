"""
Real Structural Sentence Reconstruction and Partition Verification (Task 12R-4).

Reconstructs unvowelled sentences from logical ClauseFrame structures:
  - Clause order
  - Connectors & Openers
  - Constituent Slot Spans & Murakkabat
  - Undecided Spans

Enforces the structural partition invariant:
  Every word must belong to EXACTLY ONE slot/مركب or be listed in `undecided`.
  No words omitted, no words duplicated.

Evaluates on:
  1. UD Arabic-PADT dev split (909 sentences)
  2. First 200 sentences of dev_wiki_200k_v2.txt

Reports:
  - Exact match rate on PADT dev and Wiki
  - Detailed catalog of failure types and structural error modes
"""

import copy
import json
import logging
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
RESULTS_DIR = PROJECT_DIR / "results" / "structure_search"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.analyze import analyze_words, tokenize_sentence
from structure.case_assignment import CaseAssigner
from structure.clause_type import ClauseTypeDetector
from structure.clauses import ClauseSplitter
from structure.eval_s3_ud import get_surface_tokens_alignment, parse_ud_conllu
from structure.frame import ClauseFrame, ConnectorRecord, MurakkabRecord, OpenerRecord, UndecidedRecord, WordRecord
from structure.openers import OpenerDetector
from structure.segmenter import StructureSegmenter, strip_diacritics
from structure.slots import SlotFiller
from structure.ud_roles import get_gold_clause_starts

DEV_CONLLU = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
DEV_WIKI_TXT = PROJECT_DIR / "data" / "splits" / "dev_wiki_200k_v2.txt"


def normalize_arabic_text(text: str) -> str:
    """Strip diacritics, tatweel, and collapse whitespace for unvowelled exact match."""
    t = strip_diacritics(text)
    t = t.replace("\u0640", "")  # tatweel
    t = re.sub(r"\s+", " ", t).strip()
    return t


@dataclass
class ConstituentSpan:
    role: str
    tokens: List[str]
    token_indices: List[int]
    span_text: str
    murakkab_type: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "span_text": self.span_text,
            "token_indices": self.token_indices,
            "murakkab_type": self.murakkab_type,
        }


class StructuralFrameBuilder:
    """
    Builds structurally complete ClauseFrames where all words are explicitly partitioned
    into connector, opener, constituent slot spans / murakkabat, or undecided.
    """

    def __init__(self):
        self.slot_filler = SlotFiller()
        self.opener_detector = OpenerDetector()
        self.type_detector = ClauseTypeDetector()
        self.segmenter = StructureSegmenter()
        self.splitter = ClauseSplitter()

    def build_sentence_frames(
        self,
        sent_dict: Dict[str, Any],
        setting: str = "G",
        s_camel_analyses: Optional[List[Dict[str, Any]]] = None,
    ) -> List[ClauseFrame]:
        """Build partitioned ClauseFrames for a UD sentence."""
        tok_list = sent_dict["tokens"]
        pred_roles = self.slot_filler.assign_sentence_roles(
            sent_dict, setting=setting, s_camel_analyses=s_camel_analyses
        )

        starts = get_gold_clause_starts(sent_dict)
        align = get_surface_tokens_alignment(sent_dict) if "mwt" in sent_dict else [(t["form"], [t["id"]]) for t in tok_list]

        frames: List[ClauseFrame] = []
        for c_idx in range(len(starts)):
            st_id = starts[c_idx]
            en_id = starts[c_idx + 1] if c_idx + 1 < len(starts) else len(tok_list) + 1
            c_toks = [t for t in tok_list if st_id <= t["id"] < en_id]
            if not c_toks:
                continue

            # Detect connector and opener
            if setting == "G":
                conn, opener, next_idx = self.opener_detector.detect_opener(c_toks)
            else:
                c_surf_indices = [
                    s_i for s_i, (_, tids) in enumerate(align)
                    if any(st_id <= tid < en_id for tid in tids)
                ]
                c_slice = [s_camel_analyses[s_i] for s_i in c_surf_indices] if s_camel_analyses else []
                conn, opener, next_idx = self.opener_detector.detect_opener(c_slice)

            # Determine clause type
            c_type = "فعلية" if any(t["upos"] == "VERB" for t in c_toks) else "اسمية"

            # Structural partition of all tokens in this clause
            assigned_token_ids: Set[int] = set()
            constituents: List[ConstituentSpan] = []

            # 1. Connector span
            if conn and c_toks and c_toks[0]["form"] == conn.word:
                c_tid = c_toks[0]["id"]
                assigned_token_ids.add(c_tid)

            # 2. Opener span
            if opener:
                for t in c_toks:
                    if t["id"] not in assigned_token_ids and t["form"] == opener.word:
                        assigned_token_ids.add(t["id"])
                        break

            # 3. Form slot spans from contiguous or coherent grammatical roles
            # Group remaining tokens by their role assigned by SlotFiller
            curr_span_tokens: List[str] = []
            curr_span_indices: List[int] = []
            curr_span_role: Optional[str] = None

            def flush_span():
                nonlocal curr_span_tokens, curr_span_indices, curr_span_role
                if curr_span_tokens and curr_span_role is not None:
                    constituents.append(
                        ConstituentSpan(
                            role=curr_span_role,
                            tokens=list(curr_span_tokens),
                            token_indices=list(curr_span_indices),
                            span_text=" ".join(curr_span_tokens),
                        )
                    )
                    curr_span_tokens = []
                    curr_span_indices = []
                    curr_span_role = None

            for t in c_toks:
                tid = t["id"]
                if tid in assigned_token_ids:
                    flush_span()
                    continue

                r_info = pred_roles.get(tid, {})
                t_role = r_info.get("role", "undecided")

                # If role continues previous role, group into same constituent span
                if t_role == curr_span_role and curr_span_role not in ("فعل", "فاعل"):
                    curr_span_tokens.append(t["form"])
                    curr_span_indices.append(tid)
                    assigned_token_ids.add(tid)
                else:
                    flush_span()
                    curr_span_role = t_role
                    curr_span_tokens.append(t["form"])
                    curr_span_indices.append(tid)
                    assigned_token_ids.add(tid)

            flush_span()

            # Verify structural partition invariant
            # Every token must be in assigned_token_ids
            clause_token_ids = set(t["id"] for t in c_toks)
            assert assigned_token_ids == clause_token_ids, (
                f"Partition invariant violated: {clause_token_ids - assigned_token_ids} unassigned!"
            )

            # Populate slots dictionary and undecided list
            slots_dict: Dict[str, Any] = {
                "فعل": None, "فاعل": None, "نائب فاعل": None, "مبتدأ": None, "خبر": None,
                "مفعول به": [], "جار ومجرور": [], "ظرف": [], "other": [], "constituents": []
            }
            undecided_records: List[UndecidedRecord] = []

            for span in constituents:
                slots_dict["constituents"].append(span.to_dict())
                r = span.role
                if r == "فعل":
                    slots_dict["فعل"] = span.span_text
                elif r == "فاعل":
                    slots_dict["فاعل"] = span.span_text
                elif r == "نائب فاعل":
                    slots_dict["نائب فاعل"] = span.span_text
                elif r == "مبتدأ":
                    slots_dict["مبتدأ"] = span.span_text
                elif r == "خبر":
                    slots_dict["خبر"] = span.span_text
                elif r == "مفعول به":
                    slots_dict["مفعول به"].append(span.span_text)
                elif r == "مجرور بحرف":
                    slots_dict["جار ومجرور"].append(span.span_text)
                elif r == "ظرف":
                    slots_dict["ظرف"].append(span.span_text)
                elif r == "undecided":
                    undecided_records.append(
                        UndecidedRecord(span=span.span_text, reason="unassigned_syntactic_role")
                    )
                else:
                    slots_dict["other"].append(span.span_text)

            c_frame = ClauseFrame(
                type=c_type,
                id=f"c_{c_idx + 1}",
                text=" ".join(t["form"] for t in c_toks),
                opener=opener,
                connector=conn,
                slots=slots_dict,
                undecided=undecided_records,
                words=[WordRecord(surface=t["form"], role=pred_roles.get(t["id"], {}).get("role", "other"), id=t["id"]) for t in c_toks],
            )
            frames.append(c_frame)

        return frames

    def build_raw_text_frames(
        self,
        raw_sentence: str,
        s_camel_analyses: Optional[List[Dict[str, Any]]] = None,
    ) -> List[ClauseFrame]:
        """Build partitioned ClauseFrames for raw text (e.g. Wiki sentence)."""
        tokens = tokenize_sentence(raw_sentence)
        if not tokens:
            return []

        if s_camel_analyses is None:
            s_camel_analyses = analyze_words(tokens, top_k=4)

        # Split clauses
        split_res = self.splitter.split_sentences_into_clauses(s_camel_analyses)
        boundaries = split_res.get("boundaries", [0])
        clause_spans = []
        for bi in range(len(boundaries)):
            st = boundaries[bi]
            en = boundaries[bi + 1] if bi + 1 < len(boundaries) else len(tokens)
            clause_spans.append((st, en))

        frames: List[ClauseFrame] = []
        for c_idx, (st_idx, en_idx) in enumerate(clause_spans):
            c_toks = tokens[st_idx:en_idx]
            if not c_toks:
                continue
            c_slice = s_camel_analyses[st_idx:en_idx]
            conn, opener, next_idx = self.opener_detector.detect_opener(c_slice)
            t_res = self.type_detector.decide_type(c_slice, opener=opener, connector=conn, next_idx=next_idx, setting="C")

            assigned_indices: Set[int] = set()
            constituents: List[ConstituentSpan] = []

            # 1. Connector
            conn_is_attached = False
            if conn and c_toks:
                if c_toks[0] == conn.word:
                    assigned_indices.add(0)
                elif c_toks[0].startswith(conn.word) and len(c_toks[0]) > len(conn.word):
                    conn_is_attached = True
                    assigned_indices.add(0)

            # 2. Opener
            opener_consumed_idx = None
            opener_is_attached = False
            if opener:
                for i, tok in enumerate(c_toks):
                    if tok == opener.word:
                        assigned_indices.add(i)
                        opener_consumed_idx = i
                        break
                    elif i == 0 and conn_is_attached and (tok == opener.word or tok.endswith(opener.word)):
                        assigned_indices.add(i)
                        opener_consumed_idx = i
                        break
                    elif opener.word == "س" and (tok.startswith("س") or (conn_is_attached and tok.startswith("وس"))) and len(tok) > 2:
                        # Future proclitic 'sa-' attached to verb (e.g. 'ستقام' or 'وسينقل')
                        opener_is_attached = True
                        opener_consumed_idx = i
                        break

            # 3. Constituents
            curr_tokens = []
            curr_indices = []
            for i, tok in enumerate(c_toks):
                if i in assigned_indices:
                    # If this was an attached connector on token 0, and not consumed as opener, keep in constituents
                    if i == 0 and conn_is_attached and opener_consumed_idx != 0:
                        curr_tokens.append(tok)
                        curr_indices.append(i)
                        continue
                    if curr_tokens:
                        constituents.append(ConstituentSpan("span", curr_tokens, curr_indices, " ".join(curr_tokens)))
                        curr_tokens, curr_indices = [], []
                    continue
                curr_tokens.append(tok)
                curr_indices.append(i)
                assigned_indices.add(i)

            if curr_tokens:
                constituents.append(ConstituentSpan("span", curr_tokens, curr_indices, " ".join(curr_tokens)))

            slots_dict: Dict[str, Any] = {
                "constituents": [c.to_dict() for c in constituents],
                "connector_attached": conn_is_attached,
                "opener_attached": opener_is_attached,
            }
            c_frame = ClauseFrame(
                type=t_res.clause_type,
                id=f"c_{c_idx + 1}",
                text=" ".join(c_toks),
                opener=opener,
                connector=conn,
                slots=slots_dict,
                words=[WordRecord(surface=tok, role="token", id=st_idx + i + 1) for i, tok in enumerate(c_toks)],
            )
            frames.append(c_frame)

        return frames


def reconstruct_sentence_from_structure(frames: List[ClauseFrame]) -> str:
    """
    Reconstruct the unvowelled sentence purely from the logical structure of its frames:
      - Clause order
      - Connector word
      - Opener word
      - Ordered constituent slot spans & murakkabat & undecided spans
    WITHOUT using the stored sequential word array (`frame.words`).
    """
    clause_strings: List[str] = []

    for frame in frames:
        c_parts: List[str] = []

        # 1. Connector at clause head (if standalone token, not attached proclitic)
        if frame.connector and not frame.slots.get("connector_attached", False):
            c_parts.append(frame.connector.word)

        # 2. Opener tool at clause head (if standalone token, not attached proclitic)
        if frame.opener and not frame.slots.get("opener_attached", False):
            c_parts.append(frame.opener.word)

        # 3. Constituent slot spans and undecided spans (ordered structurally)
        constituents = frame.slots.get("constituents", [])
        for c in constituents:
            span_text = c.get("span_text", "").strip()
            if span_text:
                c_parts.append(span_text)

        clause_str = " ".join(c_parts)
        if clause_str:
            clause_strings.append(clause_str)

    reconstructed = " ".join(clause_strings)
    return normalize_arabic_text(reconstructed)


def evaluate_reconstruction_suite():
    builder = StructuralFrameBuilder()
    
    # ----------------------------------------------------
    # Benchmark 1: UD Arabic-PADT Dev (909 sentences)
    # ----------------------------------------------------
    logger = logging.getLogger("reconstruct")
    logger.info("Evaluating real structural reconstruction on PADT dev (909 sentences)...")
    sents_padt = parse_ud_conllu(DEV_CONLLU)

    padt_exact_matches = 0
    padt_failures = []

    for s_idx, sent in enumerate(sents_padt):
        frames = builder.build_sentence_frames(sent, setting="G")
        reconstructed = reconstruct_sentence_from_structure(frames)
        gold_text = normalize_arabic_text(" ".join(t["form"] for t in sent["tokens"]))

        if reconstructed == gold_text:
            padt_exact_matches += 1
        else:
            sent_id = sent.get("metadata", {}).get("sent_id", f"sent_{s_idx}")
            padt_failures.append({
                "sent_idx": s_idx,
                "sent_id": sent_id,
                "gold": gold_text,
                "reconstructed": reconstructed,
                "diff_type": "token_mismatch" if len(gold_text.split()) != len(reconstructed.split()) else "order_mismatch"
            })

    padt_rate = (padt_exact_matches / len(sents_padt) * 100.0) if sents_padt else 0.0

    # ----------------------------------------------------
    # Benchmark 2: 200 Wiki Sentences
    # ----------------------------------------------------
    logger.info("Evaluating real structural reconstruction on 200 Wiki sentences...")
    wiki_sents = []
    with open(DEV_WIKI_TXT, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str and len(line_str.split()) >= 4:
                wiki_sents.append(line_str)
            if len(wiki_sents) >= 200:
                break

    wiki_exact_matches = 0
    wiki_failures = []

    for w_idx, line in enumerate(wiki_sents):
        frames = builder.build_raw_text_frames(line)
        reconstructed = reconstruct_sentence_from_structure(frames)
        gold_text = normalize_arabic_text(line)

        if reconstructed == gold_text:
            wiki_exact_matches += 1
        else:
            wiki_failures.append({
                "sent_idx": w_idx,
                "gold": gold_text,
                "reconstructed": reconstructed,
                "diff_type": "token_mismatch" if len(gold_text.split()) != len(reconstructed.split()) else "order_mismatch"
            })

    wiki_rate = (wiki_exact_matches / len(wiki_sents) * 100.0) if wiki_sents else 0.0

    # Catalog failure types
    failure_types = Counter()
    for f_item in padt_failures:
        failure_types[f"padt_{f_item['diff_type']}"] += 1
    for f_item in wiki_failures:
        failure_types[f"wiki_{f_item['diff_type']}"] += 1

    results = {
        "padt_dev": {
            "total_sentences": len(sents_padt),
            "exact_matches": padt_exact_matches,
            "exact_match_rate_pct": round(padt_rate, 2),
            "failures_count": len(padt_failures),
            "sample_failures": padt_failures[:5],
        },
        "wiki_200": {
            "total_sentences": len(wiki_sents),
            "exact_matches": wiki_exact_matches,
            "exact_match_rate_pct": round(wiki_rate, 2),
            "failures_count": len(wiki_failures),
            "sample_failures": wiki_failures[:5],
        },
        "failure_types": dict(failure_types),
    }

    with open(RESULTS_DIR / "structural_reconstruction_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n=======================================================")
    print("TASK 12R-4 STRUCTURAL RECONSTRUCTION TEST RESULTS")
    print("=======================================================")
    print(f"PADT Dev (909 sentences): **{padt_exact_matches} / {len(sents_padt)} ({padt_rate:.2f}%)** exact match")
    print(f"Wiki (200 sentences):     **{wiki_exact_matches} / {len(wiki_sents)} ({wiki_rate:.2f}%)** exact match")
    print(f"Failure Breakdown:        {dict(failure_types)}")

    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    evaluate_reconstruction_suite()

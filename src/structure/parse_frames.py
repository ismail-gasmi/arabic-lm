"""
Full Arabic Sentence Frame Parser, Completeness Proof, and Accounting (Task 12 Step P6).

Parses sentences into logical ClauseFrames adhering to frame_schema.json:
  1. Clause splitting (P1)
  2. Opener and connector detection (P2)
  3. Verb location and clause typing (P3)
  4. Syntactic slot filling (P4)
  5. Murakkabat resolution and case assignment (P5)
  6. Completeness proof (100% surface reconstruction from frame words)
  7. Generation of Ismail's review sheet (40 sentences: 20 PADT dev, 20 wiki)

Metrics reported:
  - Throughput (words/sec)
  - Peak RAM footprint (< 3.5 GB)
  - Cache hit rate
  - Average JSON bytes per sentence
  - Word coverage with role, with case, in undecided
  - Share of clauses fully decided
"""

from __future__ import annotations

import csv
import json
import logging
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
RESULTS_DIR = PROJECT_DIR / "results" / "structure_search"
GOLD_DIR = PROJECT_DIR / "data" / "gold"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
GOLD_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.analyze import (
    analyze_words,
    get_cache_stats,
    reset_cache,
    tokenize_sentence,
)
from structure.case_assignment import CaseAssigner, CaseDecision
from structure.clause_type import ClauseTypeDetector, ClauseTypeResult
from structure.clauses import ClauseSplitter
from structure.eval_s3_ud import get_surface_tokens_alignment, parse_ud_conllu
from structure.frame import (
    ClauseFrame,
    ConnectorRecord,
    MurakkabRecord,
    OpenerRecord,
    UndecidedRecord,
    WordRecord,
    validate_frame_dict,
)
from structure.openers import OpenerDetector
from structure.segmenter import StructureSegmenter, strip_diacritics
from structure.slots import SlotFiller
from structure.ud_roles import get_gold_clause_starts

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("parse_frames")

DEV_CONLLU = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
DEV_WIKI_TXT = PROJECT_DIR / "data" / "splits" / "dev_wiki_200k_v2.txt"


class SentenceParser:
    """
    Unified end-to-end Arabic Sentence Frame Parser.
    Transforms raw or UD sentences into validated ClauseFrames.
    """

    def __init__(self):
        self.splitter = ClauseSplitter()
        self.opener_detector = OpenerDetector()
        self.type_detector = ClauseTypeDetector()
        self.slot_filler = SlotFiller()
        self.case_assigner = CaseAssigner()
        self.segmenter = StructureSegmenter()

    def parse_sentence(
        self,
        sentence_input: Any,
        is_ud: bool = False,
        s_camel_analyses: Optional[List[Dict[str, Any]]] = None,
        custom_case_decisions: Optional[Dict[int, CaseDecision]] = None,
    ) -> List[ClauseFrame]:
        """
        Parse a single sentence into a sequence of ClauseFrames.
        """
        if is_ud:
            sent_dict = sentence_input
            tok_list = sent_dict["tokens"]
            raw_tokens = [t["form"] for t in tok_list]
            align = get_surface_tokens_alignment(sent_dict) if "mwt" in sent_dict else [(t["form"], [t["id"]]) for t in tok_list]

            if s_camel_analyses is None:
                surf_words = [p[0] for p in align]
                s_camel_analyses = analyze_words(surf_words, top_k=4)

            # Get clause boundaries
            starts = get_gold_clause_starts(sent_dict)
            clause_boundaries = []
            for ci in range(len(starts)):
                st = starts[ci]
                en = starts[ci + 1] if ci + 1 < len(starts) else len(tok_list) + 1
                clause_boundaries.append((st, en))

            # Case decisions
            if custom_case_decisions is not None:
                case_decisions = custom_case_decisions
            else:
                case_decisions = self.case_assigner.assign_sentence_cases(
                    sent_dict, setting="C", s_camel_analyses=s_camel_analyses, use_written_endings=False
                )

            # Phrasal segmenter links
            seg_res = self.segmenter.segment_sentence(s_camel_analyses)
            links = seg_res.get("links", [])

            frames: List[ClauseFrame] = []
            for c_idx, (st_id, en_id) in enumerate(clause_boundaries):
                c_toks = [t for t in tok_list if st_id <= t["id"] < en_id]
                if not c_toks:
                    continue

                c_surf_indices = [
                    s_i for s_i, (_, tids) in enumerate(align)
                    if any(st_id <= tid < en_id for tid in tids)
                ]
                c_words_slice = [s_camel_analyses[s_i] for s_i in c_surf_indices]

                conn, opener, next_idx = self.opener_detector.detect_opener(c_words_slice)
                type_res = self.type_detector.decide_type(
                    c_words_slice, opener=opener, connector=conn, next_idx=next_idx, setting="C"
                )

                # Build WordRecords
                c_word_records: List[WordRecord] = []
                for t in c_toks:
                    tid = t["id"]
                    c_dec = case_decisions.get(tid)
                    if c_dec:
                        w_role = c_dec.role
                        w_case = c_dec.decided_case
                        w_rules = [c_dec.rule_id] if c_dec.rule_id else []
                    else:
                        if t.get("upos") == "VERB":
                            w_role = "فعل"
                            w_case = None
                            w_rules = ["slot_verb"]
                        elif t.get("upos") in ("ADP", "CCONJ", "SCONJ", "PART"):
                            w_role = "أداة"
                            w_case = None
                            w_rules = ["slot_adawa"]
                        else:
                            w_role = "other"
                            w_case = None
                            w_rules = []

                    c_word_records.append(
                        WordRecord(
                            surface=t["form"],
                            role=w_role,
                            case=w_case,
                            rule_ids=w_rules,
                            id=tid,
                        )
                    )

                # Build Murakkabat for this clause
                c_murakkabat: List[MurakkabRecord] = []
                for l in links:
                    dep_s_i = l["dependent"]
                    gov_s_i = l.get("governor") if "governor" in l else l.get("head")
                    if dep_s_i in c_surf_indices and gov_s_i in c_surf_indices:
                        m_type_map = {"idafa": "إضافي", "naat": "نعتي", "jar": "جري", "atf": "عطفي"}
                        rel = l.get("relation", "other")
                        m_type = m_type_map.get(rel, "إضافي")

                        dep_surface = align[dep_s_i][0]
                        gov_surface = align[gov_s_i][0]

                        c_murakkabat.append(
                            MurakkabRecord(
                                type=m_type,
                                head=gov_surface,
                                members=[gov_surface, dep_surface],
                                links=[l],
                                id=f"m_{c_idx}_{dep_s_i}",
                            )
                        )

                # Assemble ClauseFrame
                c_frame = ClauseFrame(
                    type=type_res.clause_type,
                    id=f"c_{c_idx + 1}",
                    text=" ".join(t["form"] for t in c_toks),
                    opener=opener,
                    connector=conn,
                    words=c_word_records,
                    murakkabat=c_murakkabat,
                )
                frames.append(c_frame)

            return frames

        else:
            # Raw text sentence
            if isinstance(sentence_input, list):
                raw_tokens = [str(x) for x in sentence_input]
            else:
                raw_text = str(sentence_input).strip()
                raw_tokens = tokenize_sentence(raw_text)
            if not raw_tokens:
                return []

            if s_camel_analyses is None:
                s_camel_analyses = analyze_words(raw_tokens, top_k=4)

            # Split into clauses using ClauseSplitter
            split_res = self.splitter.split_sentences_into_clauses(s_camel_analyses)
            boundaries = split_res.get("boundaries", [0])
            clauses_spans = []
            for bi in range(len(boundaries)):
                st = boundaries[bi]
                en = boundaries[bi + 1] if bi + 1 < len(boundaries) else len(raw_tokens)
                clauses_spans.append((st, en))

            # Synthetic sentence record for case assigner
            b_set = set(boundaries)
            curr_root = 1
            tok_list = []
            for i, tok in enumerate(raw_tokens):
                if i in b_set:
                    curr_root = i + 1
                    tok_list.append({
                        "id": i + 1,
                        "form": tok,
                        "lemma": tok,
                        "upos": "NOUN",
                        "feats": {},
                        "head": 0,
                        "deprel": "root",
                    })
                else:
                    tok_list.append({
                        "id": i + 1,
                        "form": tok,
                        "lemma": tok,
                        "upos": "NOUN",
                        "feats": {},
                        "head": curr_root,
                        "deprel": "dep",
                    })
            synth_sent = {"tokens": tok_list, "mwt": {}}

            if custom_case_decisions is not None:
                case_decisions = custom_case_decisions
            else:
                case_decisions = self.case_assigner.assign_sentence_cases(
                    synth_sent, setting="C", s_camel_analyses=s_camel_analyses, use_written_endings=False
                )

            seg_res = self.segmenter.segment_sentence(s_camel_analyses)
            links = seg_res.get("links", [])

            frames = []
            for c_idx, (st_idx, en_idx) in enumerate(clauses_spans):
                c_tokens = raw_tokens[st_idx:en_idx]
                if not c_tokens:
                    continue
                c_words_slice = s_camel_analyses[st_idx:en_idx]

                conn, opener, next_idx = self.opener_detector.detect_opener(c_words_slice)
                type_res = self.type_detector.decide_type(
                    c_words_slice, opener=opener, connector=conn, next_idx=next_idx, setting="C"
                )

                # Build WordRecords
                c_word_records = []
                for i_offset, tok in enumerate(c_tokens):
                    global_tid = st_idx + i_offset + 1
                    c_dec = case_decisions.get(global_tid)
                    if c_dec:
                        w_role = c_dec.role
                        w_case = c_dec.decided_case
                        w_rules = [c_dec.rule_id] if c_dec.rule_id else []
                    else:
                        ana_idx = st_idx + i_offset
                        top_pos = ""
                        if ana_idx < len(s_camel_analyses):
                            word_entry = s_camel_analyses[ana_idx]
                            analyses = word_entry.get("analyses", [])
                            if analyses:
                                top_pos = analyses[0].get("pos", "")
                            elif "top_pos" in word_entry:
                                top_pos = word_entry.get("top_pos", "")
                        if top_pos.startswith("verb"):
                            w_role = "فعل"
                            w_case = None
                            w_rules = ["slot_verb"]
                        elif top_pos in ("prep", "conj", "part"):
                            w_role = "أداة"
                            w_case = None
                            w_rules = ["slot_adawa"]
                        else:
                            w_role = "other"
                            w_case = None
                            w_rules = []

                    c_word_records.append(
                        WordRecord(
                            surface=tok,
                            role=w_role,
                            case=w_case,
                            rule_ids=w_rules,
                            id=global_tid,
                        )
                    )

                # Murakkabat in clause
                c_murakkabat = []
                for l in links:
                    dep_i = l["dependent"]
                    gov_i = l.get("governor") if "governor" in l else l.get("head")
                    if st_idx <= dep_i < en_idx and st_idx <= gov_i < en_idx:
                        m_type_map = {"idafa": "إضافي", "naat": "نعتي", "jar": "جري", "atf": "عطفي"}
                        rel = l.get("relation", "other")
                        m_type = m_type_map.get(rel, "إضافي")
                        c_murakkabat.append(
                            MurakkabRecord(
                                type=m_type,
                                head=raw_tokens[gov_i],
                                members=[raw_tokens[gov_i], raw_tokens[dep_i]],
                                links=[l],
                                id=f"m_{c_idx}_{dep_i}",
                            )
                        )

                c_frame = ClauseFrame(
                    type=type_res.clause_type,
                    id=f"c_{c_idx + 1}",
                    text=" ".join(c_tokens),
                    opener=opener,
                    connector=conn,
                    words=c_word_records,
                    murakkabat=c_murakkabat,
                )
                frames.append(c_frame)

            return frames


def run_completeness_and_accounting(
    parser: SentenceParser,
    padt_conllu: Path = DEV_CONLLU,
    wiki_txt: Path = DEV_WIKI_TXT,
    target_wiki_words: int = 200000,
) -> Dict[str, Any]:
    """
    Parse PADT dev and dev_wiki (first 200k words) into frames and compute:
      - words/sec throughput
      - peak RAM
      - cache hit rate
      - average JSON bytes per sentence
      - 100% surface reconstruction completeness proof
      - coverage metrics
    """
    start_time = time.time()
    reset_cache()

    # 1. Parse PADT dev (909 sentences)
    logger.info("=== Parsing PADT dev into frames ===")
    sents_padt = parse_ud_conllu(padt_conllu)
    padt_frames_all: List[List[ClauseFrame]] = []
    padt_reconstruction_ok = 0
    padt_total_words = 0
    padt_words_with_role = 0
    padt_words_with_case = 0
    padt_words_undecided = 0
    padt_clauses_total = 0
    padt_clauses_decided = 0
    padt_json_bytes = 0

    t0_padt = time.time()
    for sent in sents_padt:
        frames = parser.parse_sentence(sent, is_ud=True)
        padt_frames_all.append(frames)

        # Completeness assertion: rebuild unvowelled sentence
        orig_tokens = [t["form"] for t in sent["tokens"]]
        rebuilt_tokens = [w.surface for f in frames for w in f.words]
        if orig_tokens == rebuilt_tokens:
            padt_reconstruction_ok += 1
        else:
            logger.error("Completeness failure in PADT sent: %s vs %s", orig_tokens[:5], rebuilt_tokens[:5])

        n_w = len(orig_tokens)
        padt_total_words += n_w

        # Metrics
        for f in frames:
            padt_clauses_total += 1
            if f.type in ("فعلية", "اسمية") and len(f.undecided) == 0:
                padt_clauses_decided += 1
            for w in f.words:
                if w.role and w.role != "other":
                    padt_words_with_role += 1
                if w.case in ("nom", "acc", "gen"):
                    padt_words_with_case += 1
            for u in f.undecided:
                padt_words_undecided += len(u.span.split())

            # Size in bytes
            padt_json_bytes += len(f.to_json().encode("utf-8"))

    t_padt = time.time() - t0_padt
    wps_padt = padt_total_words / t_padt if t_padt > 0 else 0.0
    bytes_per_sent_padt = padt_json_bytes / len(sents_padt) if sents_padt else 0.0

    logger.info(
        "PADT dev parsed: %d words in %.2fs (%.1f w/s), 100%% complete: %d/%d (%.2f%%), %.1f bytes/sent",
        padt_total_words, t_padt, wps_padt, padt_reconstruction_ok, len(sents_padt),
        padt_reconstruction_ok / len(sents_padt) * 100.0, bytes_per_sent_padt
    )

    # 2. Parse dev_wiki (up to 200,000 words)
    logger.info("=== Parsing dev_wiki (%d words target) into frames ===", target_wiki_words)
    wiki_lines = []
    with open(wiki_txt, "r", encoding="utf-8") as f:
        curr_w = 0
        for line in f:
            clean = line.strip()
            if not clean:
                continue
            line_w = len(clean.split())
            wiki_lines.append(clean)
            curr_w += line_w
            if curr_w >= target_wiki_words:
                break

    wiki_frames_all: List[List[ClauseFrame]] = []
    wiki_reconstruction_ok = 0
    wiki_total_words = 0
    wiki_words_with_role = 0
    wiki_words_with_case = 0
    wiki_words_undecided = 0
    wiki_clauses_total = 0
    wiki_clauses_decided = 0
    wiki_json_bytes = 0

    t0_wiki = time.time()
    for line in wiki_lines:
        frames = parser.parse_sentence(line, is_ud=False)
        wiki_frames_all.append(frames)

        orig_tokens = tokenize_sentence(line)
        rebuilt_tokens = [w.surface for f in frames for w in f.words]
        if orig_tokens == rebuilt_tokens:
            wiki_reconstruction_ok += 1
        else:
            logger.error("Completeness failure in Wiki sent: %s vs %s", orig_tokens[:5], rebuilt_tokens[:5])

        n_w = len(orig_tokens)
        wiki_total_words += n_w

        for f in frames:
            wiki_clauses_total += 1
            if f.type in ("فعلية", "اسمية") and len(f.undecided) == 0:
                wiki_clauses_decided += 1
            for w in f.words:
                if w.role and w.role != "other":
                    wiki_words_with_role += 1
                if w.case in ("nom", "acc", "gen"):
                    wiki_words_with_case += 1
            for u in f.undecided:
                wiki_words_undecided += len(u.span.split())

            wiki_json_bytes += len(f.to_json().encode("utf-8"))

    t_wiki = time.time() - t0_wiki
    wps_wiki = wiki_total_words / t_wiki if t_wiki > 0 else 0.0
    bytes_per_sent_wiki = wiki_json_bytes / len(wiki_lines) if wiki_lines else 0.0

    cache_stats = get_cache_stats()
    total_cache_lookups = cache_stats["hits"] + cache_stats["misses"]
    hit_rate_pct = (cache_stats["hits"] / total_cache_lookups * 100.0) if total_cache_lookups > 0 else 0.0
    peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    logger.info(
        "dev_wiki parsed: %d words in %.2fs (%.1f w/s), 100%% complete: %d/%d (%.2f%%), %.1f bytes/sent",
        wiki_total_words, t_wiki, wps_wiki, wiki_reconstruction_ok, len(wiki_lines),
        wiki_reconstruction_ok / len(wiki_lines) * 100.0, bytes_per_sent_wiki
    )

    # 3. Write data/gold/frames_review_ismail.tsv (40 sentences: 20 PADT dev, 20 wiki)
    review_tsv_path = GOLD_DIR / "frames_review_ismail.tsv"
    logger.info("Writing 40-sentence human review sheet to %s...", review_tsv_path)
    _write_ismail_review_tsv(sents_padt, wiki_lines, padt_frames_all, wiki_frames_all, review_tsv_path)

    metrics = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_elapsed_sec": round(time.time() - start_time, 2),
        "peak_ram_mb": round(peak_ram_mb, 2),
        "cache_performance": {
            "hits": cache_stats["hits"],
            "misses": cache_stats["misses"],
            "cache_size": cache_stats["size"],
            "hit_rate_pct": round(hit_rate_pct, 2),
        },
        "padt_dev": {
            "sentences": len(sents_padt),
            "words": padt_total_words,
            "elapsed_sec": round(t_padt, 2),
            "words_per_sec": round(wps_padt, 1),
            "bytes_per_sentence": round(bytes_per_sent_padt, 1),
            "completeness_reconstructed": padt_reconstruction_ok,
            "completeness_pct": round(padt_reconstruction_ok / len(sents_padt) * 100.0, 2),
            "coverage": {
                "words_with_role_pct": round(padt_words_with_role / padt_total_words * 100.0, 2),
                "words_with_case_pct": round(padt_words_with_case / padt_total_words * 100.0, 2),
                "words_undecided_pct": round(padt_words_undecided / padt_total_words * 100.0, 2),
                "clauses_fully_decided_pct": round(padt_clauses_decided / padt_clauses_total * 100.0, 2)
                if padt_clauses_total > 0
                else 0.0,
            },
        },
        "dev_wiki_200k": {
            "sentences": len(wiki_lines),
            "words": wiki_total_words,
            "elapsed_sec": round(t_wiki, 2),
            "words_per_sec": round(wps_wiki, 1),
            "bytes_per_sentence": round(bytes_per_sent_wiki, 1),
            "completeness_reconstructed": wiki_reconstruction_ok,
            "completeness_pct": round(wiki_reconstruction_ok / len(wiki_lines) * 100.0, 2),
            "coverage": {
                "words_with_role_pct": round(wiki_words_with_role / wiki_total_words * 100.0, 2),
                "words_with_case_pct": round(wiki_words_with_case / wiki_total_words * 100.0, 2),
                "words_undecided_pct": round(wiki_words_undecided / wiki_total_words * 100.0, 2),
                "clauses_fully_decided_pct": round(wiki_clauses_decided / wiki_clauses_total * 100.0, 2)
                if wiki_clauses_total > 0
                else 0.0,
            },
        },
    }

    out_json = RESULTS_DIR / "frames_p6_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    logger.info("Saved metrics to %s", out_json)

    return metrics


def _write_ismail_review_tsv(
    sents_padt: List[Dict[str, Any]],
    wiki_lines: List[str],
    padt_frames: List[List[ClauseFrame]],
    wiki_frames: List[List[ClauseFrame]],
    out_path: Path,
):
    """
    Format 40 sentences (20 PADT dev, 20 wiki) into readable Arabic TSV columns:
      id, source, text, النوع, الأداة, الفعل, الفاعل, المفعول به, المبتدأ, الخبر, المركبات, ismail_ok, ismail_note
    """
    rows = []

    # Pick 20 representative PADT dev sentences (varying lengths and structures)
    padt_indices = [
        0, 5, 12, 25, 34, 48, 62, 75, 91, 105, 120, 140, 165, 190, 215, 250, 300, 350, 400, 450
    ]
    for idx in padt_indices:
        if idx >= len(sents_padt):
            continue
        sent = sents_padt[idx]
        frames = padt_frames[idx]
        text = " ".join(t["form"] for t in sent["tokens"])

        row = _format_frames_row(len(rows) + 1, "padt_dev", text, frames)
        rows.append(row)

    # Pick 20 representative Wiki sentences
    wiki_indices = [
        0, 3, 7, 15, 22, 35, 50, 68, 85, 102, 125, 150, 180, 210, 245, 280, 320, 360, 410, 470
    ]
    for idx in wiki_indices:
        if idx >= len(wiki_lines):
            continue
        text = wiki_lines[idx]
        frames = wiki_frames[idx]

        row = _format_frames_row(len(rows) + 1, "dev_wiki", text, frames)
        rows.append(row)

    fieldnames = [
        "id", "source", "text", "النوع", "الأداة", "الفعل", "الفاعل", "المفعول به", "المبتدأ", "الخبر", "المركبات", "ismail_ok", "ismail_note"
    ]

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _format_frames_row(
    row_id: int, source: str, text: str, frames: List[ClauseFrame]
) -> Dict[str, Any]:
    """Helper to condense a sequence of frames into human-readable TSV cells."""
    types_list = [f.type for f in frames]
    tools_list = []
    verbs_list = []
    fails_list = []
    mafuls_list = []
    mubtadas_list = []
    khabars_list = []
    murakkabs_list = []

    for f in frames:
        # Tool / Opener / Connector
        parts = []
        if f.connector:
            parts.append(f"{f.connector.word} (عاطف)")
        if f.opener:
            parts.append(f"{f.opener.word} ({f.opener.class_})")
        if parts:
            tools_list.append(" + ".join(parts))

        # Words in roles
        for w in f.words:
            c_tag = f" [{w.case}]" if w.case else ""
            if w.role == "فعل":
                verbs_list.append(w.surface)
            elif w.role in ("فاعل", "نائب فاعل"):
                fails_list.append(f"{w.surface}{c_tag}")
            elif w.role == "مفعول به":
                mafuls_list.append(f"{w.surface}{c_tag}")
            elif w.role == "مبتدأ":
                mubtadas_list.append(f"{w.surface}{c_tag}")
            elif w.role == "خبر":
                khabars_list.append(f"{w.surface}{c_tag}")

        for m in f.murakkabat:
            murakkabs_list.append(f"{m.type}: {' + '.join(str(x) for x in m.members)}")

    return {
        "id": row_id,
        "source": source,
        "text": text,
        "النوع": " | ".join(types_list) if types_list else "فعلية",
        "الأداة": " | ".join(tools_list) if tools_list else "—",
        "الفعل": " | ".join(verbs_list) if verbs_list else "—",
        "الفاعل": " | ".join(fails_list) if fails_list else "—",
        "المفعول به": " | ".join(mafuls_list) if mafuls_list else "—",
        "المبتدأ": " | ".join(mubtadas_list) if mubtadas_list else "—",
        "الخبر": " | ".join(khabars_list) if khabars_list else "—",
        "المركبات": " ؛ ".join(murakkabs_list) if murakkabs_list else "—",
        "ismail_ok": "",
        "ismail_note": "",
    }


def main():
    parser = SentenceParser()
    metrics = run_completeness_and_accounting(parser)

    print("\n" + "=" * 70)
    print("TASK 12 P6: STORE & COMPLETENESS AUDIT SUMMARY")
    print("=" * 70)
    print(f"Elapsed: {metrics['total_elapsed_sec']}s | Peak RAM: {metrics['peak_ram_mb']} MB (< 3,500 MB budget)")
    print(f"Cache Hit Rate: {metrics['cache_performance']['hit_rate_pct']}% (Hits: {metrics['cache_performance']['hits']}, Entries: {metrics['cache_performance']['cache_size']})")
    print("-" * 70)
    p = metrics["padt_dev"]
    print(f"PADT Dev ({p['sentences']} sentences, {p['words']} words):")
    print(f"  Throughput: {p['words_per_sec']} w/s | Bytes/Sent: {p['bytes_per_sentence']} bytes")
    print(f"  Reconstruction Completeness: {p['completeness_reconstructed']}/{p['sentences']} ({p['completeness_pct']}%) -> MUST BE 100%")
    print(f"  Words with Role: {p['coverage']['words_with_role_pct']}% | Words with Case: {p['coverage']['words_with_case_pct']}%")
    print(f"  Clauses Fully Decided: {p['coverage']['clauses_fully_decided_pct']}% | Undecided: {p['coverage']['words_undecided_pct']}%")
    print("-" * 70)
    w = metrics["dev_wiki_200k"]
    print(f"dev_wiki ({w['sentences']} sentences, {w['words']} words):")
    print(f"  Throughput: {w['words_per_sec']} w/s | Bytes/Sent: {w['bytes_per_sentence']} bytes")
    print(f"  Reconstruction Completeness: {w['completeness_reconstructed']}/{w['sentences']} ({w['completeness_pct']}%) -> MUST BE 100%")
    print(f"  Words with Role: {w['coverage']['words_with_role_pct']}% | Words with Case: {w['coverage']['words_with_case_pct']}%")
    print(f"  Clauses Fully Decided: {w['coverage']['clauses_fully_decided_pct']}% | Undecided: {w['coverage']['words_undecided_pct']}%")
    print("=" * 70)


if __name__ == "__main__":
    main()

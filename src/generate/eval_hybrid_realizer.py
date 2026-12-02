"""
Task 15 Step V2: Put the Hybrid Reader into the Writer and the Diacritizer.

Re-runs:
  1. Round Trip B on PADT dev (909 sentences):
     - Rules-only reader (13-W2R2 baseline)
     - Hybrid reader on all words (100% coverage)
     - Hybrid reader only above confidence 0.7
     Measures: case-ending coverage & accuracy, grammatical case coverage & accuracy,
     and DER / WER with and without case endings.

  2. Diacritizer Benchmark on Fadel val set (2,500 sentences, ~104k-120k words):
     - Rules-only reader
     - Hybrid reader on all words
     - Hybrid reader only above confidence 0.7
     Measures: word coverage, DER with/without case endings, WER with/without case endings.

Outputs:
  - projects/arabic-lm/results/generate/hybrid_realizer_dev_eval.json
  - reports/2026-11-22_15-V2.md
"""

from __future__ import annotations

import copy
import json
import logging
import pickle
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from generate.eval_frame_realizer import (
    clear_fadel_line,
    extract_case_ending_from_vform,
    get_diacritics_classes,
    load_fadel_constants,
    norm_diacritics,
)
from generate.eval_word_realizer import (
    compute_cluster_bootstrap_ci,
    parse_vocalized_conllu,
)
from generate.realize_frame import FrameRealizer, normalize_case_name
from generate.realize_word import strip_diacritics
from structure.analyze import analyze_words, tokenize_sentence
from structure.case_assignment import CaseAssigner, CaseDecision
from structure.clause_type import ClauseTypeDetector
from structure.eval_hybrid_case import (
    HIGH_PRECISION_RULES,
    extract_token_features,
)
from structure.eval_s3_ud import get_surface_tokens_alignment, parse_ud_conllu
from structure.openers import OpenerDetector
from structure.parse_frames import SentenceParser
from structure.slots import SlotFiller

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_hybrid_realizer")

DEV_CONLLU = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
FADEL_VAL_TXT = PROJECT_DIR / "data" / "external" / "fadel" / "dataset" / "val.txt"
CACHE_MODEL_PKL = PROJECT_DIR / "data" / "cache" / "hybrid_case_model.pkl"
RESULTS_JSON = PROJECT_DIR / "results" / "generate" / "hybrid_realizer_dev_eval.json"
RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)


def get_git_commit_hash() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Hybrid Case Decision Generator
# ---------------------------------------------------------------------------

def compute_hybrid_case_decisions(
    sent_dict: Dict[str, Any],
    analyses: List[Dict[str, Any]],
    tok_to_surf: Dict[int, int],
    mode: str,
    case_assigner: CaseAssigner,
    slot_filler: SlotFiller,
    opener_detector: OpenerDetector,
    clause_detector: ClauseTypeDetector,
    clf: Any,
    vec: Any,
    classes: List[str],
) -> Dict[int, CaseDecision]:
    """
    Computes case decisions for tokens in sent_dict under mode:
      - 'rules_only': standard Setting C rules from CaseAssigner
      - 'hybrid_all': high-precision rules + classifier on all other case-bearing words
      - 'hybrid_conf_0.7': high-precision rules + classifier only when prob >= 0.7
    """
    rule_decs = case_assigner.assign_sentence_cases(
        sent_dict, setting="C", s_camel_analyses=analyses, use_written_endings=False
    )
    if mode == "rules_only":
        return rule_decs

    roles = slot_filler.assign_sentence_roles(
        sent_dict, setting="C", s_camel_analyses=analyses
    )
    conn, opener, next_idx = opener_detector.detect_opener(analyses)
    c_res = clause_detector.decide_type(
        analyses, opener=opener, connector=conn, next_idx=next_idx, setting="C"
    )

    opener_info = {"opener_type": opener.opener_class if opener else "none"}
    clause_info = {"type": c_res.clause_type if c_res else "unknown"}

    hybrid_decs: Dict[int, CaseDecision] = {}

    for i, t in enumerate(sent_dict["tokens"]):
        tid = t["id"]
        dec = rule_decs.get(tid)
        rule_id = dec.rule_id if dec else "none"
        rule_c = dec.decided_case.lower() if dec and dec.decided_case else None
        role = dec.role if dec else (roles.get(tid, {}).get("role", "other"))

        s_i = tok_to_surf.get(tid, 0)
        a = analyses[s_i]["analyses"][0] if (analyses and s_i < len(analyses) and analyses[s_i].get("analyses")) else {}
        pos = a.get("pos", "unk")
        is_case_bearing = pos in ("noun", "adj", "noun_prop", "num", "noun_quant", "adv")

        # 1. High precision rule (>= 85%) -> keep rule decision
        if rule_id in HIGH_PRECISION_RULES and rule_c is not None:
            hybrid_decs[tid] = CaseDecision(
                token_id=tid,
                surface=t["form"],
                role=role,
                decided_case=rule_c.capitalize(),
                rule_id=rule_id,
            )
        elif is_case_bearing:
            # 2. Extract features and predict using classifier
            feats = extract_token_features(
                sent_dict, i, tok_to_surf, analyses, roles, rule_decs, opener_info, clause_info
            )
            x_vec = vec.transform([feats])
            probs = clf.predict_proba(x_vec)[0]
            best_idx = int(np.argmax(probs))
            pred_case = str(classes[best_idx]).capitalize()
            conf = float(probs[best_idx])

            if mode == "hybrid_all" or conf >= 0.7:
                rule_name = "hybrid_clf" if mode == "hybrid_all" else f"hybrid_clf_conf_{conf:.2f}"
                hybrid_decs[tid] = CaseDecision(
                    token_id=tid,
                    surface=t["form"],
                    role=role,
                    decided_case=pred_case,
                    rule_id=rule_name,
                )
            else:
                # Unconfident (< 0.7) -> undecided
                hybrid_decs[tid] = CaseDecision(
                    token_id=tid,
                    surface=t["form"],
                    role=role,
                    decided_case=None,
                    rule_id="hybrid_unconfident",
                )
        else:
            # Non-case-bearing token (particle, verb, etc.)
            if dec:
                hybrid_decs[tid] = dec

    return hybrid_decs


# ---------------------------------------------------------------------------
# Round Trip B Evaluator on PADT Dev
# ---------------------------------------------------------------------------

def run_round_trip_b_mode(
    dev_sents: List[Dict[str, Any]],
    mode: str,
    realizer: FrameRealizer,
    parser: SentenceParser,
    case_assigner: CaseAssigner,
    slot_filler: SlotFiller,
    opener_detector: OpenerDetector,
    clause_detector: ClauseTypeDetector,
    clf: Any,
    vec: Any,
    classes: List[str],
    arabic_letters: List[str],
    diacritic_classes: List[str],
) -> Dict[str, Any]:
    """
    Evaluates Round Trip B on PADT dev with the specified case_mode.
    """
    logger.info(f"Running Round Trip B on PADT dev under mode: '{mode}'...")

    total_tokens = 0
    total_case_bearing = 0
    total_case_decided = 0
    case_matches = 0

    total_gram_bearing = 0
    total_gram_decided = 0
    total_gram_matches = 0

    unv_matches = 0
    vow_norm_matches = 0
    vow_strict_matches = 0

    # Accumulators for DER / WER on PADT dev
    padt_der_equal_case = 0
    padt_der_not_equal_case = 0
    padt_der_equal_nocase = 0
    padt_der_not_equal_nocase = 0

    padt_wer_equal_case = 0
    padt_wer_not_equal_case = 0
    padt_wer_equal_nocase = 0
    padt_wer_not_equal_nocase = 0

    sentence_stats = []

    for s_idx, sent in enumerate(dev_sents):
        tokens = sent["tokens"]
        align = get_surface_tokens_alignment(sent) if "mwt" in sent else [(t["form"], [t["id"]]) for t in tokens]
        surf_words = [p[0] for p in align]
        s_camel_analyses = analyze_words(surf_words, top_k=4)

        tok_to_surf = {}
        for s_i, (_, tids) in enumerate(align):
            for tid in tids:
                tok_to_surf[tid] = s_i

        # Compute case decisions for this mode
        custom_cases = compute_hybrid_case_decisions(
            sent, s_camel_analyses, tok_to_surf, mode,
            case_assigner, slot_filler, opener_detector, clause_detector,
            clf, vec, classes,
        )

        # Parse sentence into frames
        frames = parser.parse_sentence(
            sent, is_ud=True, s_camel_analyses=s_camel_analyses,
            custom_case_decisions=custom_cases,
        )

        # Prepare tokens_by_clause
        s_tokens_by_clause = []
        for f in frames:
            c_toks = []
            for w in f.words:
                tid = w.id
                t = tokens[tid - 1]
                s_i = tok_to_surf.get(tid, 0)
                c_an = s_camel_analyses[s_i] if s_i < len(s_camel_analyses) else {}
                top = c_an.get("analyses", [{}])[0] if c_an.get("analyses") else {}

                t_form = t["form"]
                if t_form in ("ب", "ل", "ك", "و", "ف") or t.get("upos") in ("ADP", "CCONJ"):
                    tok_upos = t.get("upos", "ADP")
                elif t_form in ("ه", "ها", "هما", "هم", "هن", "ك", "كم", "ي", "نا") or t.get("upos") == "PRON":
                    tok_upos = "PRON"
                else:
                    tok_upos = top.get("pos", "noun").upper()

                is_def = (top.get("stt") == "d" or t_form.startswith("ال"))
                tok_def = "Def" if is_def else ("Cons" if top.get("stt") == "c" else "Ind")

                c_toks.append({
                    "id": tid,
                    "form": t_form,
                    "surface": t_form,
                    "stem": t_form,
                    "lemma": t_form,
                    "upos": tok_upos,
                    "feats": {
                        "Aspect": "Imp" if top.get("asp") == "i" else ("Perf" if top.get("asp") == "p" else None),
                        "Gender": "Fem" if top.get("gen") == "f" else "Masc",
                        "Number": "Plur" if top.get("num") == "p" else ("Dual" if top.get("num") == "d" else "Sing"),
                        "Definite": tok_def,
                    },
                    "role": w.role,
                    "case": w.case,
                })
            s_tokens_by_clause.append(c_toks)

        realized = realizer.realize_sentence(frames, canonical=False, tokens_by_clause=s_tokens_by_clause)

        s_unv_m = 0
        s_vow_norm_m = 0
        s_case_m = 0
        s_case_bearing = 0
        s_case_decided = 0
        s_gram_m = 0
        s_gram_bearing = 0
        s_gram_decided = 0
        s_tok_count = 0

        n_tok = min(len(tokens), len(realized.words))
        for t_idx in range(n_tok):
            gold_tok = tokens[t_idx]
            rw = realized.words[t_idx]
            vform = gold_tok.get("vform", "").strip()
            total_tokens += 1
            s_tok_count += 1

            # Unvowelled exact match
            if norm_diacritics(rw.unvowelled) == norm_diacritics(gold_tok["form"]):
                unv_matches += 1
                s_unv_m += 1

            # Vowelled match
            if vform:
                if rw.vowelled == vform:
                    vow_strict_matches += 1
                if norm_diacritics(rw.vowelled) == norm_diacritics(vform):
                    vow_norm_matches += 1
                    s_vow_norm_m += 1

            # Surface case ending
            gold_feats = gold_tok.get("feats", {})
            gold_upos = gold_tok.get("upos", "")
            gold_case = extract_case_ending_from_vform(vform, gold_feats, gold_upos)
            pred_case = extract_case_ending_from_vform(rw.vowelled, gold_feats, gold_upos)
            if gold_case:
                total_case_bearing += 1
                s_case_bearing += 1
                if pred_case != "":
                    total_case_decided += 1
                    s_case_decided += 1
                    if pred_case == gold_case:
                        case_matches += 1
                        s_case_m += 1

            # Grammatical case
            case_src = rw.details.get("case_source", "none")
            gold_gram = gold_feats.get("Case")
            pred_gram = rw.details.get("slot_case") or rw.details.get("case")
            if gold_gram:
                total_gram_bearing += 1
                s_gram_bearing += 1
                if pred_gram and case_src != "none":
                    total_gram_decided += 1
                    s_gram_decided += 1
                    if pred_gram.lower() == gold_gram.lower():
                        total_gram_matches += 1
                        s_gram_m += 1

        sentence_stats.append({
            "num_tokens": s_tok_count,
            "unv_matches": s_unv_m,
            "vow_norm_matches": s_vow_norm_m,
            "case_bearing": s_case_bearing,
            "case_decided": s_case_decided,
            "case_matches": s_case_m,
            "gram_bearing": s_gram_bearing,
            "gram_decided": s_gram_decided,
            "gram_matches": s_gram_m,
        })

        # Calculate sentence-level DER / WER for PADT dev
        gold_voc_sent = " ".join(t.get("vform") or t["form"] for t in tokens)
        pred_voc_sent = " ".join(rw.vowelled for rw in realized.words)
        clean_gold = clear_fadel_line(gold_voc_sent, arabic_letters, diacritic_classes)
        clean_pred = clear_fadel_line(pred_voc_sent, arabic_letters, diacritic_classes)

        gc_case = get_diacritics_classes(clean_gold, True, arabic_letters, diacritic_classes)
        pc_case = get_diacritics_classes(clean_pred, True, arabic_letters, diacritic_classes)
        gc_nocase = get_diacritics_classes(clean_gold, False, arabic_letters, diacritic_classes)
        pc_nocase = get_diacritics_classes(clean_pred, False, arabic_letters, diacritic_classes)

        n_char = min(len(gc_case), len(pc_case))
        for ci in range(n_char):
            padt_der_equal_case += (gc_case[ci] == pc_case[ci])
            padt_der_not_equal_case += (gc_case[ci] != pc_case[ci])
            padt_der_equal_nocase += (gc_nocase[ci] == pc_nocase[ci])
            padt_der_not_equal_nocase += (gc_nocase[ci] != pc_nocase[ci])

        g_words = clean_gold.split()
        p_words = clean_pred.split()
        n_w = min(len(g_words), len(p_words))
        for wi in range(n_w):
            gw_cls = get_diacritics_classes(g_words[wi], True, arabic_letters, diacritic_classes)
            pw_cls = get_diacritics_classes(p_words[wi], True, arabic_letters, diacritic_classes)
            gw_no = get_diacritics_classes(g_words[wi], False, arabic_letters, diacritic_classes)
            pw_no = get_diacritics_classes(p_words[wi], False, arabic_letters, diacritic_classes)

            if gw_cls and pw_cls and len(gw_cls) == len(pw_cls):
                w_match = (gw_cls == pw_cls)
                padt_wer_equal_case += w_match
                padt_wer_not_equal_case += not w_match

                w_no_match = (gw_no == pw_no)
                padt_wer_equal_nocase += w_no_match
                padt_wer_not_equal_nocase += not w_no_match
            else:
                padt_wer_not_equal_case += 1
                padt_wer_not_equal_nocase += 1

    # CIs
    case_dec_est, case_dec_ci_low, case_dec_ci_high = compute_cluster_bootstrap_ci(
        sentence_stats, "case_matches", "case_decided", n_bootstrap=1000, seed=7
    )
    cov_est, cov_ci_low, cov_ci_high = compute_cluster_bootstrap_ci(
        sentence_stats, "case_decided", "case_bearing", n_bootstrap=1000, seed=7
    )
    gram_acc_est, gram_acc_ci_low, gram_acc_ci_high = compute_cluster_bootstrap_ci(
        sentence_stats, "gram_matches", "gram_decided", n_bootstrap=1000, seed=7
    )
    gram_cov_est, gram_cov_ci_low, gram_cov_ci_high = compute_cluster_bootstrap_ci(
        sentence_stats, "gram_decided", "gram_bearing", n_bootstrap=1000, seed=7
    )
    gram_all_est, gram_all_ci_low, gram_all_ci_high = compute_cluster_bootstrap_ci(
        sentence_stats, "gram_matches", "gram_bearing", n_bootstrap=1000, seed=7
    )

    padt_der_case = round(padt_der_not_equal_case / max(1, padt_der_equal_case + padt_der_not_equal_case) * 100.0, 2)
    padt_der_nocase = round(padt_der_not_equal_nocase / max(1, padt_der_equal_nocase + padt_der_not_equal_nocase) * 100.0, 2)
    padt_wer_case = round(padt_wer_not_equal_case / max(1, padt_wer_equal_case + padt_wer_not_equal_case) * 100.0, 2)
    padt_wer_nocase = round(padt_wer_not_equal_nocase / max(1, padt_wer_equal_nocase + padt_wer_not_equal_nocase) * 100.0, 2)

    return {
        "mode": mode,
        "num_sentences": len(dev_sents),
        "total_tokens": total_tokens,
        "case_ending_coverage_pct": round(cov_est, 2),
        "case_ending_coverage_ci95": [round(cov_ci_low, 2), round(cov_ci_high, 2)],
        "case_ending_accuracy_decided_pct": round(case_dec_est, 2),
        "case_ending_accuracy_decided_ci95": [round(case_dec_ci_low, 2), round(case_dec_ci_high, 2)],
        "grammatical_case_coverage_pct": round(gram_cov_est, 2),
        "grammatical_case_coverage_ci95": [round(gram_cov_ci_low, 2), round(gram_cov_ci_high, 2)],
        "grammatical_case_accuracy_decided_pct": round(gram_acc_est, 2),
        "grammatical_case_accuracy_decided_ci95": [round(gram_acc_ci_low, 2), round(gram_acc_ci_high, 2)],
        "grammatical_case_accuracy_all_pct": round(gram_all_est, 2),
        "grammatical_case_accuracy_all_ci95": [round(gram_all_ci_low, 2), round(gram_all_ci_high, 2)],
        "unvowelled_exact_match_pct": round(unv_matches / max(1, total_tokens) * 100.0, 2),
        "vowelled_exact_match_normalized_pct": round(vow_norm_matches / max(1, total_tokens) * 100.0, 2),
        "der_with_case_pct": padt_der_case,
        "der_without_case_pct": padt_der_nocase,
        "wer_with_case_pct": padt_wer_case,
        "wer_without_case_pct": padt_wer_nocase,
    }


# ---------------------------------------------------------------------------
# Diacritizer Benchmark on Fadel Val
# ---------------------------------------------------------------------------

def run_fadel_diacritizer_mode(
    gold_lines: List[str],
    mode: str,
    realizer: FrameRealizer,
    parser: SentenceParser,
    case_assigner: CaseAssigner,
    slot_filler: SlotFiller,
    opener_detector: OpenerDetector,
    clause_detector: ClauseTypeDetector,
    clf: Any,
    vec: Any,
    classes: List[str],
    arabic_letters: List[str],
    diacritic_classes: List[str],
) -> Dict[str, Any]:
    """
    Evaluates end-to-end diacritization on Fadel val set under specified mode.
    """
    logger.info(f"Running Diacritizer on {len(gold_lines)} Fadel val sentences under mode: '{mode}'...")

    total_words = 0
    words_vowelled = 0

    der_equal_case = 0
    der_not_equal_case = 0
    der_equal_nocase = 0
    der_not_equal_nocase = 0

    wer_equal_case = 0
    wer_not_equal_case = 0
    wer_equal_nocase = 0
    wer_not_equal_nocase = 0

    for l_idx, gold_line in enumerate(gold_lines):
        clean_gold = clear_fadel_line(gold_line, arabic_letters, diacritic_classes)
        raw_input = strip_diacritics(clean_gold)

        # Parse with reader into frames
        raw_tokens = tokenize_sentence(raw_input)
        if not raw_tokens:
            continue

        s_camel_analyses = analyze_words(raw_tokens, top_k=4)

        # Build synthetic sentence
        tok_list = []
        for i, tok in enumerate(raw_tokens):
            tok_list.append({
                "id": i + 1,
                "form": tok,
                "lemma": tok,
                "upos": "NOUN",
                "feats": {},
                "head": 0,
                "deprel": "root",
            })
        synth_sent = {"tokens": tok_list, "mwt": {}}
        tok_to_surf = {i + 1: i for i in range(len(raw_tokens))}

        custom_cases = compute_hybrid_case_decisions(
            synth_sent, s_camel_analyses, tok_to_surf, mode,
            case_assigner, slot_filler, opener_detector, clause_detector,
            clf, vec, classes,
        )

        frames = parser.parse_sentence(
            raw_input, is_ud=False, s_camel_analyses=s_camel_analyses,
            custom_case_decisions=custom_cases,
        )

        realized = realizer.realize_sentence(frames, canonical=False)
        pred_line = realized.vowelled
        clean_pred = clear_fadel_line(pred_line, arabic_letters, diacritic_classes)

        pred_words = clean_pred.split()
        for w in pred_words:
            total_words += 1
            if any(c in diacritic_classes for c in w):
                words_vowelled += 1

        # Char level DER
        gc_case = get_diacritics_classes(clean_gold, True, arabic_letters, diacritic_classes)
        pc_case = get_diacritics_classes(clean_pred, True, arabic_letters, diacritic_classes)
        gc_nocase = get_diacritics_classes(clean_gold, False, arabic_letters, diacritic_classes)
        pc_nocase = get_diacritics_classes(clean_pred, False, arabic_letters, diacritic_classes)

        n_char = min(len(gc_case), len(pc_case))
        for ci in range(n_char):
            der_equal_case += (gc_case[ci] == pc_case[ci])
            der_not_equal_case += (gc_case[ci] != pc_case[ci])
            der_equal_nocase += (gc_nocase[ci] == pc_nocase[ci])
            der_not_equal_nocase += (gc_nocase[ci] != pc_nocase[ci])

        # Word level WER
        gw_list = clean_gold.split()
        pw_list = clean_pred.split()
        n_w = min(len(gw_list), len(pw_list))
        for wi in range(n_w):
            gw = gw_list[wi]
            pw = pw_list[wi]
            gw_cls_case = get_diacritics_classes(gw, True, arabic_letters, diacritic_classes)
            pw_cls_case = get_diacritics_classes(pw, True, arabic_letters, diacritic_classes)
            gw_cls_nocase = get_diacritics_classes(gw, False, arabic_letters, diacritic_classes)
            pw_cls_nocase = get_diacritics_classes(pw, False, arabic_letters, diacritic_classes)

            if gw_cls_case and pw_cls_case and len(gw_cls_case) == len(pw_cls_case):
                w_match_case = (gw_cls_case == pw_cls_case)
                wer_equal_case += w_match_case
                wer_not_equal_case += not w_match_case

                w_match_nocase = (gw_cls_nocase == pw_cls_nocase)
                wer_equal_nocase += w_match_nocase
                wer_not_equal_nocase += not w_match_nocase
            else:
                wer_not_equal_case += 1
                wer_not_equal_nocase += 1

        if (l_idx + 1) % 500 == 0:
            logger.info(f"Processed {l_idx + 1} / {len(gold_lines)} Fadel sentences under '{mode}'...")

    der_with_case = round(der_not_equal_case / max(1, der_equal_case + der_not_equal_case) * 100.0, 2)
    der_without_case = round(der_not_equal_nocase / max(1, der_equal_nocase + der_not_equal_nocase) * 100.0, 2)
    wer_with_case = round(wer_not_equal_case / max(1, wer_equal_case + wer_not_equal_case) * 100.0, 2)
    wer_without_case = round(wer_not_equal_nocase / max(1, wer_equal_nocase + wer_not_equal_nocase) * 100.0, 2)
    coverage = round(words_vowelled / max(1, total_words) * 100.0, 2)

    return {
        "mode": mode,
        "num_sentences": len(gold_lines),
        "total_words": total_words,
        "words_vowelled": words_vowelled,
        "word_coverage_pct": coverage,
        "der_with_case_pct": der_with_case,
        "der_without_case_pct": der_without_case,
        "wer_with_case_pct": wer_with_case,
        "wer_without_case_pct": wer_without_case,
    }


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    logger.info("==================================================================")
    logger.info("TASK 15 STEP V2: HYBRID READER INTO WRITER & DIACRITIZER")
    logger.info("==================================================================")

    # 1. Load Hybrid Classifier Model
    if not CACHE_MODEL_PKL.exists():
        logger.info("Cache not found, training hybrid model...")
        from structure.eval_tashkeela_cases import train_q2_hybrid_classifier
        clf, vec = train_q2_hybrid_classifier()
        CACHE_MODEL_PKL.parent.mkdir(parents=True, exist_ok=True)
        with open(CACHE_MODEL_PKL, "wb") as f:
            pickle.dump({"clf": clf, "vec": vec}, f)
    else:
        logger.info(f"Loading hybrid model from cache: {CACHE_MODEL_PKL}")
        with open(CACHE_MODEL_PKL, "rb") as f:
            saved = pickle.load(f)
        clf = saved["clf"]
        vec = saved["vec"]

    classes = list(clf.classes_)
    logger.info("Hybrid classifier loaded. Classes: %s", classes)

    # 2. Initialize Components
    parser = SentenceParser()
    realizer = FrameRealizer()
    case_assigner = CaseAssigner()
    slot_filler = SlotFiller()
    opener_detector = OpenerDetector()
    clause_detector = ClauseTypeDetector()
    arabic_letters, diacritic_classes = load_fadel_constants()

    modes = ["rules_only", "hybrid_all", "hybrid_conf_0.7"]

    # 3. Evaluate Round Trip B on PADT dev
    logger.info(f"Loading PADT dev from {DEV_CONLLU}...")
    dev_sents = parse_vocalized_conllu(DEV_CONLLU)
    logger.info(f"Loaded {len(dev_sents)} dev sentences.")

    rt_b_results = {}
    for m in modes:
        rt_b_results[m] = run_round_trip_b_mode(
            dev_sents, m, realizer, parser, case_assigner, slot_filler,
            opener_detector, clause_detector, clf, vec, classes,
            arabic_letters, diacritic_classes,
        )

    # 4. Evaluate Diacritizer Benchmark on Fadel val
    logger.info(f"Loading Fadel val benchmark from {FADEL_VAL_TXT}...")
    with open(FADEL_VAL_TXT, "r", encoding="utf-8") as f:
        gold_lines = [line.strip() for line in f if line.strip()][:2500]
    logger.info(f"Loaded {len(gold_lines)} lines from Fadel val.")

    diac_results = {}
    for m in modes:
        diac_results[m] = run_fadel_diacritizer_mode(
            gold_lines, m, realizer, parser, case_assigner, slot_filler,
            opener_detector, clause_detector, clf, vec, classes,
            arabic_letters, diacritic_classes,
        )

    # 5. Measure Resources
    elapsed = time.time() - t0
    rusage = resource.getrusage(resource.RUSAGE_SELF)
    peak_rss_mb = round(rusage.ru_maxrss / 1024.0, 2)
    git_hash = get_git_commit_hash()

    final_payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "task": "Task 15 Step V2: Hybrid Reader into Writer and Diacritizer",
        "git_commit_hash": git_hash,
        "round_trip_b_padt_dev": rt_b_results,
        "diacritizer_fadel_val": diac_results,
        "resources": {
            "elapsed_seconds": round(elapsed, 2),
            "peak_rss_mb": peak_rss_mb,
            "memory_ceiling_mb": 3500.0,
            "compliant": peak_rss_mb < 3500.0,
        },
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved complete evaluation to {RESULTS_JSON}")

    # 6. Print Comparison Table
    print_comparison_table(rt_b_results, diac_results)


def print_comparison_table(rt_b: Dict[str, Any], diac: Dict[str, Any]):
    print("\n" + "=" * 100)
    print("TASK 15 STEP V2: THREE-WAY HYBRID READER COMPARISON")
    print("=" * 100)
    print("\n### 1. Round Trip B on PADT dev (909 sentences)")
    print("| Metric | (1) Rules-Only (Old) | (2) Hybrid (All Words) | (3) Hybrid (Confidence $\\ge 0.7$) |")
    print("| :--- | :---: | :---: | :---: |")
    print(f"| **Grammatical Case Coverage** | {rt_b['rules_only']['grammatical_case_coverage_pct']:.2f}% | **{rt_b['hybrid_all']['grammatical_case_coverage_pct']:.2f}%** | {rt_b['hybrid_conf_0.7']['grammatical_case_coverage_pct']:.2f}% |")
    print(f"| **Grammatical Case Acc (Decided)** | {rt_b['rules_only']['grammatical_case_accuracy_decided_pct']:.2f}% | {rt_b['hybrid_all']['grammatical_case_accuracy_decided_pct']:.2f}% | **{rt_b['hybrid_conf_0.7']['grammatical_case_accuracy_decided_pct']:.2f}%** |")
    print(f"| **Grammatical Case Acc (All Tokens)** | {rt_b['rules_only']['grammatical_case_accuracy_all_pct']:.2f}% | **{rt_b['hybrid_all']['grammatical_case_accuracy_all_pct']:.2f}%** | {rt_b['hybrid_conf_0.7']['grammatical_case_accuracy_all_pct']:.2f}% |")
    print(f"| **Surface Case Ending Coverage** | {rt_b['rules_only']['case_ending_coverage_pct']:.2f}% | **{rt_b['hybrid_all']['case_ending_coverage_pct']:.2f}%** | {rt_b['hybrid_conf_0.7']['case_ending_coverage_pct']:.2f}% |")
    print(f"| **Surface Case Ending Acc (Decided)** | {rt_b['rules_only']['case_ending_accuracy_decided_pct']:.2f}% | {rt_b['hybrid_all']['case_ending_accuracy_decided_pct']:.2f}% | **{rt_b['hybrid_conf_0.7']['case_ending_accuracy_decided_pct']:.2f}%** |")
    print(f"| **PADT DER (with case endings)** | {rt_b['rules_only']['der_with_case_pct']:.2f}% | {rt_b['hybrid_all']['der_with_case_pct']:.2f}% | {rt_b['hybrid_conf_0.7']['der_with_case_pct']:.2f}% |")
    print(f"| **PADT DER (without case endings)** | {rt_b['rules_only']['der_without_case_pct']:.2f}% | {rt_b['hybrid_all']['der_without_case_pct']:.2f}% | {rt_b['hybrid_conf_0.7']['der_without_case_pct']:.2f}% |")
    print(f"| **PADT WER (with case endings)** | {rt_b['rules_only']['wer_with_case_pct']:.2f}% | {rt_b['hybrid_all']['wer_with_case_pct']:.2f}% | {rt_b['hybrid_conf_0.7']['wer_with_case_pct']:.2f}% |")
    print(f"| **PADT WER (without case endings)** | {rt_b['rules_only']['wer_without_case_pct']:.2f}% | {rt_b['hybrid_all']['wer_without_case_pct']:.2f}% | {rt_b['hybrid_conf_0.7']['wer_without_case_pct']:.2f}% |")

    print("\n### 2. Diacritizer Benchmark on Fadel val (2,500 sentences)")
    print("| Metric | (1) Rules-Only (Old) | (2) Hybrid (All Words) | (3) Hybrid (Confidence $\\ge 0.7$) |")
    print("| :--- | :---: | :---: | :---: |")
    print(f"| **Word Coverage (% vowelled)** | {diac['rules_only']['word_coverage_pct']:.2f}% | **{diac['hybrid_all']['word_coverage_pct']:.2f}%** | {diac['hybrid_conf_0.7']['word_coverage_pct']:.2f}% |")
    print(f"| **DER (with case endings)** | {diac['rules_only']['der_with_case_pct']:.2f}% | {diac['hybrid_all']['der_with_case_pct']:.2f}% | {diac['hybrid_conf_0.7']['der_with_case_pct']:.2f}% |")
    print(f"| **DER (without case endings)** | {diac['rules_only']['der_without_case_pct']:.2f}% | {diac['hybrid_all']['der_without_case_pct']:.2f}% | {diac['hybrid_conf_0.7']['der_without_case_pct']:.2f}% |")
    print(f"| **WER (with case endings)** | {diac['rules_only']['wer_with_case_pct']:.2f}% | {diac['hybrid_all']['wer_with_case_pct']:.2f}% | {diac['hybrid_conf_0.7']['wer_with_case_pct']:.2f}% |")
    print(f"| **WER (without case endings)** | {diac['rules_only']['wer_without_case_pct']:.2f}% | {diac['hybrid_all']['wer_without_case_pct']:.2f}% | {diac['hybrid_conf_0.7']['wer_without_case_pct']:.2f}% |")
    print("=" * 100 + "\n")


if __name__ == "__main__":
    main()

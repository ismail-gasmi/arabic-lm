"""
Analyze 50 Model vs Reader Disagreements for Task 17R.

Categorizes whether the reader's "loss" was due to:
1. Case->ending mapping bug (e.g. Diptote, Dual/Plural with yaa/alif, Maqsur/Manqus, Enclitic attachment).
2. Pure syntactic case error (the reader predicted the wrong case, e.g. genitive instead of nominative).
3. Inappropriate application of case to indeclinable/mabni or verbal forms.
"""

from __future__ import annotations

import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = Path("/home/smello/ezmo")

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Import Fadel helpers
FADEL_DIR = PROJECT_DIR / "data" / "external" / "fadel"
HELPERS_DIR = FADEL_DIR / "helpers"
if str(HELPERS_DIR) not in sys.path:
    sys.path.insert(0, str(HELPERS_DIR))

from diacritize.char_model import CharDiacritizer, load_canonical_vocabs
from diacritization_stat import clear_line, get_diacritics_classes
from generate.eval_full_diacritizer import apply_case_ending, apply_mood_ending
from generate.eval_word_realizer import strip_diacritics
from structure.analyze import analyze_words, get_disambiguator
from structure.case_assignment import CaseAssigner
from structure.clause_type import ClauseTypeDetector
from structure.eval_hybrid_case import HIGH_PRECISION_RULES, extract_token_features
from structure.openers import OpenerDetector
from structure.segmenter import StructureSegmenter
from structure.slots import SlotFiller

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("analyze_17r")

FADEL_VAL_TXT = FADEL_DIR / "dataset" / "val.txt"
CACHE_MODEL_PKL = PROJECT_DIR / "data" / "cache" / "hybrid_case_model.pkl"
CKPT_PATH = PROJECT_DIR / "results" / "checkpoints" / "d1" / "char_diacritizer_s101" / "checkpoint_best.pt"
OUT_JSON = PROJECT_DIR / "results" / "generate" / "disagreement_analysis_50.json"


def extract_last_diac(word: str, arabic_letters: List[str], diac_classes: List[str]) -> str:
    classes = get_diacritics_classes(word, True, arabic_letters, diac_classes, "Fadel")
    if not classes:
        return "none"
    c_idx = classes[-1]
    return diac_classes[c_idx] if c_idx < len(diac_classes) else "none"


def classify_word_type(word: str, top_analysis: Dict[str, Any]) -> str:
    pos = top_analysis.get("pos", "unk")
    enc0 = top_analysis.get("enc0", "0")
    prc0 = top_analysis.get("prc0", "0")
    lemma = top_analysis.get("lex", "")
    
    if enc0 not in ("0", "na", None, ""):
        return "pronoun-attached"
    if pos in ("pron", "pron_dem", "pron_rel", "part", "prep", "conj"):
        return "mabni (indeclinable)"
    if word.endswith(("ين", "ون", "ان")):
        return "dual / sound plural (yaa/alif)"
    if word.endswith(("ى", "ا", "ي")) and pos in ("noun", "adj"):
        return "maqsur / manqus"
    if top_analysis.get("diptote") == "y" or pos == "noun_prop":
        return "diptote (mamnu' min al-sarf)"
    if pos == "verb":
        return "verb (mood bearing)"
    return "triptote noun/adj (mu'rab)"


def determine_error_cause(
    word_type: str,
    reader_case: str,
    reader_written: str,
    gold_written: str,
    top_analysis: Dict[str, Any],
    gold_diac_name: str,
    reader_diac_name: str,
) -> Tuple[str, str]:
    """
    Determines whether the error is due to:
    (A) Case->ending mapping bug
    (B) Case error (syntactic reader mistake)
    (C) Inappropriate application on indeclinable/verb
    """
    # Check if gold diacritic matches the expected regular mapping for reader_case
    case_vowel_map = {
        "nom": ["\u064F", "\u064C"],  # damma, dammatan
        "acc": ["\u064E", "\u064B"],  # fatha, fathatan
        "gen": ["\u0650", "\u064D"],  # kasra, kasratan
    }
    
    # Check word types
    if word_type in ("mabni (indeclinable)", "verb (mood bearing)"):
        return "Inappropriate POS application", "Reader applied nominal case to non-declinable/verb token"
    
    if word_type == "diptote (mamnu' min al-sarf)":
        if reader_case == "gen" and ("\u064E" in gold_written):  # diptote genitive takes fatha!
            return "Mapping bug: Diptote", "Diptote takes fatha in genitive; reader wrote kasra"
        
    if word_type == "dual / sound plural (yaa/alif)":
        return "Mapping bug: Dual/Sound Plural", "Word inflects via letters (yaa/alif/waw), not short vowel on final nun"
        
    if word_type == "maqsur / manqus":
        return "Mapping bug: Maqsur/Manqus", "Final vowel is estimated/silent; reader appended short vowel"

    if word_type == "pronoun-attached":
        return "Mapping bug: Pronoun-attached", "Case vowel should attach to stem before enclitic, not enclitic end"

    # If regular noun: check if reader's case was just wrong
    expected_vowels = case_vowel_map.get(reader_case, [])
    has_expected = any(v in gold_written for v in expected_vowels)
    if not has_expected:
        return "Syntactic case error", f"Reader predicted {reader_case}, but gold has different case vowel"
    else:
        # Expected vowel was in gold, but maybe tanwin vs single vowel mismatch
        return "Mapping bug: Definiteness/Tanwin", "Case was correct, but tanwin vs single vowel was mismatched"


def main():
    logger.info("Initializing components for 50 disagreement analysis...")
    char_vocab, diac_vocab = load_canonical_vocabs(HELPERS_DIR / "constants")
    arabic_letters = char_vocab.arabic_letters
    diac_classes = diac_vocab.classes

    device = torch.device("cpu")
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model = CharDiacritizer(
        vocab_size=len(char_vocab),
        num_classes=len(diac_vocab),
        embed_dim=ckpt.get("config", {}).get("embed_dim", 128),
        hidden_size=ckpt.get("config", {}).get("hidden_size", 256),
        num_layers=ckpt.get("config", {}).get("num_layers", 2),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with open(CACHE_MODEL_PKL, "rb") as f:
        saved = pickle.load(f)
    clf = saved["clf"]
    vec = saved["vec"]
    classes_names = list(clf.classes_)

    mle = get_disambiguator()
    case_assigner = CaseAssigner()
    slot_filler = SlotFiller()
    opener_detector = OpenerDetector()
    clause_detector = ClauseTypeDetector()
    segmenter = StructureSegmenter()

    with open(FADEL_VAL_TXT, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    disagreements_50: List[Dict[str, Any]] = []

    for l_idx, gold_line in enumerate(lines):
        if len(disagreements_50) >= 50:
            break

        cg = clear_line(gold_line, arabic_letters, diac_classes)
        raw = strip_diacritics(cg)
        words_raw = raw.split()
        gold_words = cg.split()

        if not words_raw or len(words_raw) != len(gold_words):
            continue

        pred_line_m = model.predict_line(raw, char_vocab, diac_vocab, device=device)
        pred_words_m = pred_line_m.split()
        if len(pred_words_m) != len(words_raw):
            pred_words_m = [model.predict_line(w, char_vocab, diac_vocab, device=device) for w in words_raw]

        analyses = analyze_words(words_raw, top_k=4)
        dis = mle.disambiguate(words_raw)

        tok_list = [
            {"id": i + 1, "form": tok, "lemma": tok, "upos": "NOUN", "feats": {}, "head": 0, "deprel": "root"}
            for i, tok in enumerate(words_raw)
        ]
        synth_sent = {"tokens": tok_list, "mwt": {}}
        tok_to_surf = {i + 1: i for i in range(len(words_raw))}

        roles = slot_filler.assign_sentence_roles(synth_sent, setting="C", s_camel_analyses=analyses)
        conn, opener, next_idx = opener_detector.detect_opener(analyses)
        c_res = clause_detector.decide_type(analyses, opener=opener, connector=conn, next_idx=next_idx, setting="C")
        rule_decs = case_assigner.assign_sentence_cases(synth_sent, setting="C", s_camel_analyses=analyses, use_written_endings=False)

        opener_info = {"opener_type": opener.opener_class if opener else "none"}
        clause_info = {"type": c_res.clause_type if c_res else "unknown"}

        for i, w in enumerate(words_raw):
            if len(disagreements_50) >= 50:
                break

            gw = gold_words[i]
            pw_m = pred_words_m[i]

            top = dis[i].analyses[0].analysis if (i < len(dis) and dis[i].analyses and dis[i].analyses[0].analysis) else (analyses[i]["analyses"][0] if (analyses and i < len(analyses) and analyses[i].get("analyses")) else {})
            pos = top.get("pos", "unk")
            is_case_bearing = pos in ("noun", "adj", "noun_prop", "num", "noun_quant", "adv")

            tid = i + 1
            dec = rule_decs.get(tid)
            rule_id = dec.rule_id if dec else "none"
            rule_c = dec.decided_case.lower() if dec and dec.decided_case else None
            role = dec.role if dec else (roles.get(tid, {}).get("role", "other"))

            reader_dec_case: Optional[str] = None
            reader_conf: float = 0.0

            if rule_id in HIGH_PRECISION_RULES and rule_c is not None:
                reader_dec_case = rule_c
                reader_conf = 0.95
            elif is_case_bearing:
                feats = extract_token_features(synth_sent, i, tok_to_surf, analyses, roles, rule_decs, opener_info, clause_info)
                x_vec = vec.transform([feats])
                probs = clf.predict_proba(x_vec)[0]
                best_idx = int(np.argmax(probs))
                pred_c = str(classes_names[best_idx]).lower()
                conf = float(probs[best_idx])
                reader_dec_case = pred_c
                reader_conf = conf

            if not reader_dec_case or reader_conf < 0.7:
                continue

            pw_reader_hyp = apply_case_ending(w, pw_m, top, reader_dec_case, diac_classes)

            gold_case_class = get_diacritics_classes(gw, True, arabic_letters, diac_classes, "Fadel")
            model_case_class = get_diacritics_classes(pw_m, True, arabic_letters, diac_classes, "Fadel")
            reader_case_class = get_diacritics_classes(pw_reader_hyp, True, arabic_letters, diac_classes, "Fadel")

            g_c = gold_case_class[-1] if gold_case_class else 0
            m_c = model_case_class[-1] if model_case_class else 0
            r_c = reader_case_class[-1] if reader_case_class else 0

            # Only look at disagreements where model was right and reader was wrong!
            if m_c != r_c and m_c == g_c:
                word_type = classify_word_type(w, top)
                gold_diac_name = diac_classes[g_c] if g_c < len(diac_classes) else "none"
                reader_diac_name = diac_classes[r_c] if r_c < len(diac_classes) else "none"
                err_category, err_explanation = determine_error_cause(
                    word_type, reader_dec_case, pw_reader_hyp, gw, top, gold_diac_name, reader_diac_name
                )

                disagreements_50.append({
                    "idx": len(disagreements_50) + 1,
                    "sentence_idx": l_idx,
                    "raw_word": w,
                    "word_type": word_type,
                    "reader_case": reader_dec_case,
                    "reader_confidence": round(reader_conf, 2),
                    "reader_written": pw_reader_hyp,
                    "model_written": pw_m,
                    "gold_written": gw,
                    "error_category": err_category,
                    "explanation": err_explanation,
                })

    logger.info("Found %d model-wins disagreements.", len(disagreements_50))

    # Category counts
    cat_counts: Dict[str, int] = {}
    for d in disagreements_50:
        cat_counts[d["error_category"]] = cat_counts.get(d["error_category"], 0) + 1

    summary = {
        "total_analyzed": len(disagreements_50),
        "category_counts": cat_counts,
        "disagreements": disagreements_50,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("Category breakdown: %s", cat_counts)
    print("\n=== CATEGORY BREAKDOWN (50 DISAGREEMENTS) ===")
    for cat, cnt in sorted(cat_counts.items(), key=lambda x: -x[1]):
        pct = (cnt / len(disagreements_50)) * 100.0
        print(f"  - {cat}: {cnt} ({pct:.1f}%)")


if __name__ == "__main__":
    main()

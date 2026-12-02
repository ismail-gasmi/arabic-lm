"""
Task 14 Step Q3: Case Endings on Tashkeela (Fadel val Benchmark).

Evaluates the Q2 Hybrid Case Classifier on the Fadel et al. (2019) Tashkeela validation set:
  - Input: Fadel val set (2,500 sentences) with ALL harakat stripped (pure unvowelled text).
  - Target: Written final haraka on the original vocalized tokens (damma/fatha/kasra families, tanwin included).
  - Skips: Mabni words, maqsour, pronominal suffixes, unvocalized words (no final mark), and punctuation.
  - Scores:
      1. Rules-only baseline (Setting C, 12-P5) per case (nom, acc, gen, overall)
      2. Q2 Hybrid (rules >= 85% + LogisticRegression trained on train[:-4000]) per case
      3. Confidence curve at thresholds [0.5, 0.7, 0.9]
  - Compares directly against Task 12-P5 results (results/structure_search/cases_fadel_val.json).
  - Outputs:
      - results/structure_search/hybrid_cases_fadel_val.json
      - reports/2026-11-20_14-Q3.md
"""

from __future__ import annotations

import copy
import json
import logging
import re
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.analyze import analyze_words, tokenize_sentence
from structure.case_assignment import (
    CaseAssigner,
    CaseDecision,
    MABNI_WORDS,
    strip_diacritics,
)
from structure.clause_type import ClauseTypeDetector
from structure.eval_cases import check_vocalized_case_ending_multi
from structure.eval_hybrid_case import (
    HIGH_PRECISION_RULES,
    extract_token_features,
)
from structure.eval_s3_ud import get_surface_tokens_alignment, parse_ud_conllu
from structure.openers import OpenerDetector
from structure.slots import SlotFiller
from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_tashkeela_cases")

TRAIN_CONLLU = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-train.conllu"
FADEL_VAL_TXT = PROJECT_DIR / "data" / "external" / "fadel" / "dataset" / "val.txt"
P5_FADEL_JSON = PROJECT_DIR / "results" / "structure_search" / "cases_fadel_val.json"
RESULTS_JSON = PROJECT_DIR / "results" / "structure_search" / "hybrid_cases_fadel_val.json"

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


def extract_gold_written_case(voc_word: str, analysis: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """
    Extract gold case from written final mark on voc_word.
    Returns 'nom', 'acc', 'gen', or None if not checkable / no final mark.
    """
    clean_punct = re.sub(r'^[«\"\'\(\[\{\<\>«»\.\,\:\;\-\/\\\—\–\…]+', '', voc_word)
    clean_punct = re.sub(r'[،؛؟!؟\.\,\:\;\)\]\}\>»\"\'\-\/\\\—\–\…]+$', '', clean_punct).strip()
    if not clean_punct:
        return None

    unvowelled = remove_marks(clean_punct)
    if unvowelled in MABNI_WORDS:
        return None

    if analysis and analysis.get("enc0") not in ("0", "na", None, ""):
        return None

    if unvowelled.endswith("ى") or (unvowelled.endswith("ا") and not unvowelled.endswith("اء")):
        return None

    # Dual and sound plural
    if unvowelled.endswith("ون") or unvowelled.endswith("ان"):
        return "nom"
    if unvowelled.endswith("ين"):
        return "oblique"  # acc or gen

    m = re.search(r'([\u0621-\u064A])([\u064B-\u0652\u0670]*)$', clean_punct)
    if not m:
        return None

    harakat = m.group(2)
    has_damma = ('\u064F' in harakat) or ('\u064C' in harakat)
    has_fatha = ('\u064E' in harakat) or ('\u064B' in harakat)
    has_kasra = ('\u0650' in harakat) or ('\u064D' in harakat)

    if has_damma:
        return "nom"
    if has_fatha or clean_punct.endswith("اً") or clean_punct.endswith("ا\u064B"):
        return "acc"
    if has_kasra:
        # Sound fem plural in acc (ينصب بالكسرة)
        if unvowelled.endswith("ات") and analysis and analysis.get("num") == "p" and analysis.get("gen") == "f":
            return "gen_or_acc"
        return "gen"

    return None


def train_q2_hybrid_classifier() -> Tuple[LogisticRegression, DictVectorizer]:
    """Train the exact Q2 hybrid classifier on PADT train[:-4000]."""
    logger.info("Training Q2 hybrid classifier on PADT train[:-4000]...")
    all_train_sents = parse_ud_conllu(TRAIN_CONLLU)
    train_subset = all_train_sents[:-4000]

    slot_filler = SlotFiller()
    case_assigner = CaseAssigner()
    clause_detector = ClauseTypeDetector()
    opener_detector = OpenerDetector()

    X_train_dicts: List[Dict[str, Any]] = []
    y_train: List[str] = []

    for s in train_subset:
        align = get_surface_tokens_alignment(s)
        surf_words = [pair[0] for pair in align]
        analyses = analyze_words(surf_words, top_k=4)

        tok_to_surf = {}
        for s_i, (surf, tids) in enumerate(align):
            for tid in tids:
                tok_to_surf[tid] = s_i

        safe_sent = copy.deepcopy(s)
        for t in safe_sent["tokens"]:
            if "Case" in t["feats"]:
                del t["feats"]["Case"]

        rule_decs = case_assigner.assign_sentence_cases(
            safe_sent, setting="C", s_camel_analyses=analyses, use_written_endings=False
        )
        roles = slot_filler.assign_sentence_roles(safe_sent, setting="C", s_camel_analyses=analyses)
        conn, opener, next_idx = opener_detector.detect_opener(analyses)
        c_res = clause_detector.decide_type(analyses, opener=opener, connector=conn, next_idx=next_idx, setting="C")

        clause_info = {"type": c_res.clause_type if c_res else "unknown"}
        opener_info = {"opener_type": opener.opener_class if opener else "none"}

        for i, t in enumerate(s["tokens"]):
            gold_c = (t.get("feats", {}).get("Case") or "").lower()
            if gold_c not in ("nom", "acc", "gen"):
                continue

            feats = extract_token_features(
                s, i, tok_to_surf, analyses, roles, rule_decs, opener_info, clause_info
            )
            X_train_dicts.append(feats)
            y_train.append(gold_c)

    vec = DictVectorizer(sparse=True)
    X_train = vec.fit_transform(X_train_dicts)
    clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
    clf.fit(X_train, y_train)
    logger.info("Q2 Classifier fitted on %d samples. Classes: %s", len(y_train), clf.classes_)
    return clf, vec


def run_tashkeela_evaluation(max_sentences: int = 2500) -> Dict[str, Any]:
    logger.info("==================================================================")
    logger.info("TASK 14 STEP Q3: CASE ENDINGS ON TASHKEELA (FADEL VAL)")
    logger.info("==================================================================")
    t0 = time.time()

    clf, vec = train_q2_hybrid_classifier()
    classes = list(clf.classes_)

    slot_filler = SlotFiller()
    case_assigner = CaseAssigner()
    clause_detector = ClauseTypeDetector()
    opener_detector = OpenerDetector()

    logger.info("Loading Fadel val benchmark (%s)...", FADEL_VAL_TXT)
    with open(FADEL_VAL_TXT, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()][:max_sentences]
    logger.info("Loaded %d lines from Fadel val.", len(lines))

    # Parse and tokenize
    parsed_sents = []
    for line in lines:
        tokens_voc = tokenize_sentence(line)
        if not tokens_voc:
            continue
        clean_tokens = [strip_diacritics(tok) for tok in tokens_voc]
        pairs = [(tokens_voc[i], clean_tokens[i]) for i in range(len(tokens_voc)) if clean_tokens[i]]
        if pairs:
            parsed_sents.append(pairs)

    total_words = sum(len(p) for p in parsed_sents)
    logger.info("Parsed %d sentences (%d words). Pre-analyzing with CAMeL...", len(parsed_sents), total_words)

    # Tracking metrics
    rules_stats = {
        "decided": {"nom": 0, "acc": 0, "gen": 0, "all": 0},
        "correct": {"nom": 0, "acc": 0, "gen": 0, "all": 0},
        "checkable": {"nom": 0, "acc": 0, "gen": 0, "all": 0},
    }

    hybrid_stats = {
        "decided": {"nom": 0, "acc": 0, "gen": 0, "all": 0},
        "correct": {"nom": 0, "acc": 0, "gen": 0, "all": 0},
        "checkable": {"nom": 0, "acc": 0, "gen": 0, "all": 0},
    }

    conf_stats = {
        0.5: {"decided": 0, "correct": 0, "checkable": 0},
        0.7: {"decided": 0, "correct": 0, "checkable": 0},
        0.9: {"decided": 0, "correct": 0, "checkable": 0},
    }

    total_case_bearing = 0
    total_checkable_overall = 0

    for s_idx, pairs in enumerate(parsed_sents):
        n_w = len(pairs)
        clean_words = [p[1] for p in pairs]
        analyses = analyze_words(clean_words, top_k=4)

        # Construct synthetic sentence for rule assigner
        tok_list = []
        for i, (voc, clean) in enumerate(pairs):
            tok_list.append({
                "id": i + 1,
                "form": clean,
                "lemma": clean,
                "upos": "NOUN",
                "feats": {},
                "head": 0,
                "deprel": "root",
            })

        synth_sent = {"tokens": tok_list, "mwt": {}}

        rule_decs = case_assigner.assign_sentence_cases(
            synth_sent, setting="C", s_camel_analyses=analyses, use_written_endings=False
        )
        roles = slot_filler.assign_sentence_roles(
            synth_sent, setting="C", s_camel_analyses=analyses
        )
        conn, opener, next_idx = opener_detector.detect_opener(analyses)
        c_res = clause_detector.decide_type(
            analyses, opener=opener, connector=conn, next_idx=next_idx, setting="C"
        )
        clause_info = {"type": c_res.clause_type if c_res else "unknown"}
        opener_info = {"opener_type": opener.opener_class if opener else "none"}

        tok_to_surf = {i + 1: i for i in range(n_w)}

        for i in range(n_w):
            voc_w, clean_w = pairs[i]
            top_a = analyses[i]["analyses"][0] if analyses[i].get("analyses") else {}
            pos = top_a.get("pos", "unk")
            is_case_bearing = pos in ("noun", "adj", "noun_prop", "num", "noun_quant", "adv")
            if is_case_bearing:
                total_case_bearing += 1

            gold_c = extract_gold_written_case(voc_w, top_a)
            if gold_c is not None:
                total_checkable_overall += 1

            tok_id = i + 1
            dec = rule_decs.get(tok_id)
            rule_c = dec.decided_case.lower() if dec else None
            rule_id = dec.rule_id if dec else "none"

            # 1. Rules-only tracking
            if rule_c is not None and is_case_bearing:
                rules_stats["decided"][rule_c] += 1
                rules_stats["decided"]["all"] += 1
                if gold_c is not None:
                    rules_stats["checkable"][rule_c] += 1
                    rules_stats["checkable"]["all"] += 1

                    stat, _ = check_vocalized_case_ending_multi(voc_w, target_case=rule_c, analysis=top_a)
                    if stat == "correct":
                        rules_stats["correct"][rule_c] += 1
                        rules_stats["correct"]["all"] += 1

            # 2. Hybrid decision logic
            is_high_prec = rule_id in HIGH_PRECISION_RULES
            final_case = None
            conf = 1.0

            if is_high_prec and rule_c is not None:
                final_case = rule_c
                conf = 0.95
            elif is_case_bearing:
                feats = extract_token_features(
                    synth_sent, i, tok_to_surf, analyses, roles, rule_decs, opener_info, clause_info
                )
                x_vec = vec.transform([feats])
                probs = clf.predict_proba(x_vec)[0]
                best_idx = int(np.argmax(probs))
                final_case = classes[best_idx]
                conf = float(probs[best_idx])

            if final_case is not None and is_case_bearing:
                hybrid_stats["decided"][final_case] += 1
                hybrid_stats["decided"]["all"] += 1

                if gold_c is not None:
                    hybrid_stats["checkable"][final_case] += 1
                    hybrid_stats["checkable"]["all"] += 1

                    stat, _ = check_vocalized_case_ending_multi(voc_w, target_case=final_case, analysis=top_a)
                    is_correct = (stat == "correct")

                    if is_correct:
                        hybrid_stats["correct"][final_case] += 1
                        hybrid_stats["correct"]["all"] += 1

                    for th in (0.5, 0.7, 0.9):
                        if conf >= th:
                            conf_stats[th]["decided"] += 1
                            conf_stats[th]["checkable"] += 1
                            if is_correct:
                                conf_stats[th]["correct"] += 1

        if (s_idx + 1) % 500 == 0:
            logger.info("Processed %d / %d Fadel val sentences.", s_idx + 1, len(parsed_sents))

    def pct(c, d):
        return round((c / max(1, d)) * 100.0, 2)

    # Compile results
    rules_res = {
        "coverage_all_pct": pct(rules_stats["decided"]["all"], total_words),
        "coverage_case_pct": pct(rules_stats["decided"]["all"], total_case_bearing),
        "accuracy_checkable_pct": pct(rules_stats["correct"]["all"], rules_stats["checkable"]["all"]),
        "nom_accuracy_pct": pct(rules_stats["correct"]["nom"], rules_stats["checkable"]["nom"]),
        "acc_accuracy_pct": pct(rules_stats["correct"]["acc"], rules_stats["checkable"]["acc"]),
        "gen_accuracy_pct": pct(rules_stats["correct"]["gen"], rules_stats["checkable"]["gen"]),
        "counts": rules_stats,
    }

    hybrid_res = {
        "coverage_all_pct": pct(hybrid_stats["decided"]["all"], total_words),
        "coverage_case_pct": pct(hybrid_stats["decided"]["all"], total_case_bearing),
        "accuracy_checkable_pct": pct(hybrid_stats["correct"]["all"], hybrid_stats["checkable"]["all"]),
        "nom_accuracy_pct": pct(hybrid_stats["correct"]["nom"], hybrid_stats["checkable"]["nom"]),
        "acc_accuracy_pct": pct(hybrid_stats["correct"]["acc"], hybrid_stats["checkable"]["acc"]),
        "gen_accuracy_pct": pct(hybrid_stats["correct"]["gen"], hybrid_stats["checkable"]["gen"]),
        "counts": hybrid_stats,
    }

    curve_res = {
        str(th): {
            "threshold": th,
            "coverage_case_pct": pct(conf_stats[th]["decided"], total_case_bearing),
            "accuracy_pct": pct(conf_stats[th]["correct"], conf_stats[th]["checkable"]),
            "checkable_count": conf_stats[th]["checkable"],
            "correct_count": conf_stats[th]["correct"],
        }
        for th in (0.5, 0.7, 0.9)
    }

    # Reference numbers from Task 12-P5
    p5_ref = {}
    if P5_FADEL_JSON.exists():
        with open(P5_FADEL_JSON, "r", encoding="utf-8") as f:
            p5_ref = json.load(f)

    total_time = time.time() - t0
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "task": "Task 14 Step Q3: Case Endings on Tashkeela (Fadel val Benchmark)",
        "git_commit_hash": get_git_commit_hash(),
        "dataset": "Fadel et al. (2019) Tashkeela Benchmark (dataset/val.txt)",
        "total_sentences": len(parsed_sents),
        "total_words": total_words,
        "total_case_bearing_words": total_case_bearing,
        "total_checkable_words": total_checkable_overall,
        "rules_only": rules_res,
        "hybrid": hybrid_res,
        "confidence_curve": curve_res,
        "p5_fadel_val_reference": p5_ref.get("run1_all_hidden", {}),
        "resources": {
            "elapsed_sec": round(total_time, 2),
            "peak_rss_mb": round(peak_rss_mb, 2),
            "memory_ceiling_mb": 3500.0,
            "compliant": peak_rss_mb < 3500.0,
        },
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info("Results saved to %s", RESULTS_JSON)

    return output


if __name__ == "__main__":
    run_tashkeela_evaluation()

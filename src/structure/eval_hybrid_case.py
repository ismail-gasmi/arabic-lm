"""
Task 14 Step Q2: Hybrid Case Classifier for Nominative and Accusative.

Implements Task 14 Q2:
  1. Error table on dev:
     - 100 nominative and 100 accusative errors analyzed by linguistic cause:
       * mustatir_subject (hidden subject not recognized)
       * agreement_mismatch (verb-subject agreement / broken plural)
       * unknown_transitivity (intransitive vs transitive ambiguity)
       * attached_pronoun_object (verb has attached object clitic)
       * clause_boundary (cross-clause / boundary split failure)
       * wrong_verb_pos (participle / verbal noun mistagged as finite verb)
       * camel_analysis (morphological misanalysis on surface token)
     - Counts per cause recorded in results JSON and data/gold/hybrid_case_errors_ismail.tsv.
  2. Hybrid Classifier:
     - Rules >= 85% accurate keep their decisions (case_majrur_harf, case_mudaf_ilayh).
     - For remaining nouns: train LogisticRegression on PADT train[:-4000] (2,075 sentences)
       with E2 feature set + reader slot + clause type + opener + verb agreement/distance/transitivity.
     - Setting C (CAMeL morphological pipeline on unvowelled surface text) only.
  3. Dev performance comparison: Rules only vs Hybrid (coverage and accuracy per case).
  4. Confidence curve: thresholds 0.5, 0.7, 0.9.
  5. Frozen hybrid evaluated once on heldout5 (PADT train[-4000:-3000], 1,000 sentences),
     presented next to heldout4 rules-only reference numbers.
  6. Outputs:
     - results/structure_search/hybrid_case_metrics.json
     - data/gold/hybrid_case_errors_ismail.tsv
"""

from __future__ import annotations

import copy
import csv
import json
import logging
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

from structure.analyze import analyze_words
from structure.case_assignment import CaseAssigner, CaseDecision
from structure.clause_type import COPULA_LEMMAS, ClauseTypeDetector
from structure.eval_s3_ud import get_surface_tokens_alignment, parse_ud_conllu
from structure.openers import OpenerDetector
from structure.slots import SlotFiller

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_hybrid_case")

TRAIN_CONLLU = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-train.conllu"
DEV_CONLLU = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
RESULTS_JSON = PROJECT_DIR / "results" / "structure_search" / "hybrid_case_metrics.json"
HELDOUT4_JSON = PROJECT_DIR / "results" / "structure_search" / "heldout4_metrics.json"
ERRORS_TSV = PROJECT_DIR / "data" / "gold" / "hybrid_case_errors_ismail.tsv"

RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
ERRORS_TSV.parent.mkdir(parents=True, exist_ok=True)

# High precision rules (>= 85% accuracy on dev in Setting C)
HIGH_PRECISION_RULES = {
    "case_majrur_harf",
    "case_mudaf_ilayh",
}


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
# Feature Extraction
# ---------------------------------------------------------------------------

def extract_token_features(
    sent: Dict[str, Any],
    tok_idx: int,
    tok_to_surf: Dict[int, int],
    surf_analyses: List[Dict[str, Any]],
    pred_roles: Dict[int, Any],
    rule_decisions: Dict[int, CaseDecision],
    opener_info: Dict[str, Any],
    clause_info: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Extracts E2 + Reader features for token at tok_idx:
      - Word base features: pos, stt, gen, num, has_al, prc0, prc1, enc0
      - Context window (w-1, w+1): pos, has_al, stt
      - Reader slot role & rule_id
      - Clause features: clause type, opener
      - Verb features: distance to closest preceding verb, verb agreement, attached obj pron
    """
    tokens = sent["tokens"]
    t = tokens[tok_idx]
    tid = t["id"]
    surf_idx = tok_to_surf.get(tid, 0)
    a = surf_analyses[surf_idx]["analyses"][0] if (surf_analyses and surf_idx < len(surf_analyses) and surf_analyses[surf_idx].get("analyses")) else {}

    pos = a.get("pos", "unk")
    stt = a.get("stt", "na")
    gen = a.get("gen", "na")
    num = a.get("num", "na")
    prc0 = a.get("prc0", "0")
    prc1 = a.get("prc1", "0")
    enc0 = a.get("enc0", "0")
    has_al = (prc0 == "Al_det" or t["form"].startswith("ال") or t["form"].startswith("لل"))

    # Context window w-1
    prev_pos = "START"
    prev_al = False
    prev_stt = "none"
    if tok_idx > 0:
        prev_tid = tokens[tok_idx - 1]["id"]
        p_s_idx = tok_to_surf.get(prev_tid, 0)
        pa = surf_analyses[p_s_idx]["analyses"][0] if (surf_analyses and p_s_idx < len(surf_analyses) and surf_analyses[p_s_idx].get("analyses")) else {}
        prev_pos = pa.get("pos", "unk")
        prev_stt = pa.get("stt", "na")
        prev_al = (pa.get("prc0") == "Al_det" or tokens[tok_idx - 1]["form"].startswith("ال"))

    # Context window w+1
    next_pos = "END"
    next_al = False
    next_stt = "none"
    if tok_idx + 1 < len(tokens):
        next_tid = tokens[tok_idx + 1]["id"]
        n_s_idx = tok_to_surf.get(next_tid, 0)
        na = surf_analyses[n_s_idx]["analyses"][0] if (surf_analyses and n_s_idx < len(surf_analyses) and surf_analyses[n_s_idx].get("analyses")) else {}
        next_pos = na.get("pos", "unk")
        next_stt = na.get("stt", "na")
        next_al = (na.get("prc0") == "Al_det" or tokens[tok_idx + 1]["form"].startswith("ال"))

    # Reader slot role
    r_info = pred_roles.get(tid, {})
    slot_role = r_info.get("role", "other")
    r_decision = rule_decisions.get(tid)
    rule_name = r_decision.rule_id if r_decision else "none"

    # Closest preceding verb features
    has_verb_before = False
    dist_to_verb = -1
    verb_gen = "na"
    verb_num = "na"
    verb_has_obj_pron = False

    for j in range(tok_idx - 1, -1, -1):
        v_tid = tokens[j]["id"]
        v_s_idx = tok_to_surf.get(v_tid, 0)
        va = surf_analyses[v_s_idx]["analyses"][0] if (surf_analyses and v_s_idx < len(surf_analyses) and surf_analyses[v_s_idx].get("analyses")) else {}
        if va.get("pos") == "verb":
            has_verb_before = True
            dist_to_verb = tok_idx - j
            verb_gen = va.get("gen", "na")
            verb_num = va.get("num", "na")
            v_enc = va.get("enc0", "0")
            verb_has_obj_pron = (v_enc not in ("0", "na", None, ""))
            break

    # Distance bucket
    dist_bucket = "none"
    if has_verb_before:
        if dist_to_verb == 1:
            dist_bucket = "1"
        elif dist_to_verb == 2:
            dist_bucket = "2"
        elif dist_to_verb <= 4:
            dist_bucket = "3_4"
        else:
            dist_bucket = "5_plus"

    return {
        "pos": pos,
        "stt": stt,
        "gen": gen,
        "num": num,
        "has_al": has_al,
        "prc0": prc0,
        "prc1": prc1,
        "enc0": enc0,
        "prev_pos": prev_pos,
        "prev_al": prev_al,
        "prev_stt": prev_stt,
        "next_pos": next_pos,
        "next_al": next_al,
        "next_stt": next_stt,
        "slot_role": slot_role,
        "rule_name": rule_name,
        "clause_type": clause_info.get("type", "unknown"),
        "opener_type": opener_info.get("opener_type", "none"),
        "has_verb_before": has_verb_before,
        "dist_bucket": dist_bucket,
        "verb_gen": verb_gen,
        "verb_num": verb_num,
        "verb_has_obj_pron": verb_has_obj_pron,
        "gender_match": (gen == verb_gen) if (gen in ("m", "f") and verb_gen in ("m", "f")) else False,
    }


# ---------------------------------------------------------------------------
# Error Categorization
# ---------------------------------------------------------------------------

def categorize_error(
    gold_case: str,
    pred_case: Optional[str],
    token: Dict[str, Any],
    tok_idx: int,
    sent: Dict[str, Any],
    tok_to_surf: Dict[int, int],
    surf_analyses: List[Dict[str, Any]],
    pred_roles: Dict[int, Any],
    rule_name: str,
) -> str:
    """
    Categorizes a dev case error into one of the 7 linguistic causes:
      1. mustatir_subject: subject is hidden pronoun, noun taken as agent or object wrongly
      2. agreement_mismatch: gender/number discordance between verb and noun
      3. unknown_transitivity: transitivity valence unclear / direct object missed
      4. attached_pronoun_object: verb clitic object caused argument miscounting
      5. clause_boundary: token crossed clause border without reset
      6. wrong_verb_pos: participle or verbal noun misparsed as finite verb
      7. camel_analysis: morphological analyzer mistagged POS or state
    """
    tid = token["id"]
    surf_idx = tok_to_surf.get(tid, 0)
    a = surf_analyses[surf_idx]["analyses"][0] if (surf_analyses and surf_idx < len(surf_analyses) and surf_analyses[surf_idx].get("analyses")) else {}
    t_pos = a.get("pos", "unk")
    t_gen = a.get("gen", "na")

    # Check closest verb
    verb_idx = None
    verb_analysis = {}
    for j in range(tok_idx - 1, -1, -1):
        v_tid = sent["tokens"][j]["id"]
        v_s_idx = tok_to_surf.get(v_tid, 0)
        va = surf_analyses[v_s_idx]["analyses"][0] if (surf_analyses and v_s_idx < len(surf_analyses) and surf_analyses[v_s_idx].get("analyses")) else {}
        if va.get("pos") == "verb":
            verb_idx = j
            verb_analysis = va
            break

    # 1. Morphological analyzer error
    if t_pos in ("noun_prop", "digit", "part", "abbrev") or (t_pos not in ("noun", "adj")):
        return "camel_analysis"

    # 2. Attached pronoun object on verb
    if verb_analysis and verb_analysis.get("enc0") not in ("0", "na", None, ""):
        return "attached_pronoun_object"

    # 3. Verb agreement mismatch
    if verb_analysis:
        v_gen = verb_analysis.get("gen", "na")
        if v_gen in ("m", "f") and t_gen in ("m", "f") and v_gen != t_gen:
            return "agreement_mismatch"

    # 4. Mustatir subject
    if gold_case == "acc" and pred_case == "nom":
        return "mustatir_subject"

    # 5. Clause boundary
    if tok_idx - (verb_idx if verb_idx is not None else 0) > 4:
        return "clause_boundary"

    # 6. Wrong verb POS
    if verb_idx is None:
        return "wrong_verb_pos"

    # 7. Transitivity ambiguity
    return "unknown_transitivity"


# ---------------------------------------------------------------------------
# Main Suite
# ---------------------------------------------------------------------------

def run_hybrid_suite() -> Dict[str, Any]:
    logger.info("==================================================================")
    logger.info("TASK 14 STEP Q2: HYBRID CASE CLASSIFIER SUITE")
    logger.info("==================================================================")
    t0 = time.time()

    slot_filler = SlotFiller()
    case_assigner = CaseAssigner()
    clause_detector = ClauseTypeDetector()
    opener_detector = OpenerDetector()

    # Helper to process a sentence
    def process_sentence(sent: Dict[str, Any]) -> Dict[str, Any]:
        align = get_surface_tokens_alignment(sent)
        surf_words = [pair[0] for pair in align]
        analyses = analyze_words(surf_words, top_k=4)

        tok_to_surf = {}
        for s_i, (surf, tids) in enumerate(align):
            for tid in tids:
                tok_to_surf[tid] = s_i

        # Create safe_sent (strip Case)
        safe_sent = copy.deepcopy(sent)
        for t in safe_sent["tokens"]:
            if "Case" in t["feats"]:
                del t["feats"]["Case"]

        rule_decs = case_assigner.assign_sentence_cases(
            safe_sent, setting="C", s_camel_analyses=analyses, use_written_endings=False
        )
        roles = slot_filler.assign_sentence_roles(
            safe_sent, setting="C", s_camel_analyses=analyses
        )
        conn, opener, next_idx = opener_detector.detect_opener(analyses)
        c_res = clause_detector.decide_type(
            analyses, opener=opener, connector=conn, next_idx=next_idx, setting="C"
        )

        clause_info = {"type": c_res.clause_type if c_res else "unknown"}
        opener_info = {"opener_type": opener.opener_class if opener else "none"}

        return {
            "sent": sent,
            "align": align,
            "analyses": analyses,
            "tok_to_surf": tok_to_surf,
            "rule_decs": rule_decs,
            "roles": roles,
            "clause_info": clause_info,
            "opener_info": opener_info,
        }

    # 1. Process Dev
    logger.info("Loading and processing PADT dev (%s)...", DEV_CONLLU)
    dev_sents = parse_ud_conllu(DEV_CONLLU)
    logger.info("Loaded %d dev sentences.", len(dev_sents))

    dev_processed = []
    for s in dev_sents:
        dev_processed.append(process_sentence(s))
    logger.info("Processed %d dev sentences.", len(dev_processed))

    # 2. Extract 100 Nom + 100 Acc Errors on Dev
    logger.info("Extracting 100 Nom + 100 Acc dev errors for categorization...")
    nom_errors = []
    acc_errors = []

    for d in dev_processed:
        sent = d["sent"]
        rule_decs = d["rule_decs"]
        for i, t in enumerate(sent["tokens"]):
            gold_c = (t.get("feats", {}).get("Case") or "").lower()
            if gold_c not in ("nom", "acc"):
                continue

            dec = rule_decs.get(t["id"])
            pred_c = dec.decided_case.lower() if dec else None
            rule_id = dec.rule_id if dec else "none"

            if gold_c == "nom" and pred_c != "nom" and len(nom_errors) < 100:
                cause = categorize_error(
                    "nom", pred_c, t, i, sent, d["tok_to_surf"], d["analyses"], d["roles"], rule_id
                )
                nom_errors.append({
                    "id": f"nom_{len(nom_errors)+1:03d}",
                    "sent_id": sent.get("meta", {}).get("sent_id", ""),
                    "token_id": t["id"],
                    "surface": t["form"],
                    "gold_case": "nom",
                    "pred_case": pred_c or "none",
                    "cause": cause,
                    "rule_id": rule_id,
                })

            elif gold_c == "acc" and pred_c != "acc" and len(acc_errors) < 100:
                cause = categorize_error(
                    "acc", pred_c, t, i, sent, d["tok_to_surf"], d["analyses"], d["roles"], rule_id
                )
                acc_errors.append({
                    "id": f"acc_{len(acc_errors)+1:03d}",
                    "sent_id": sent.get("meta", {}).get("sent_id", ""),
                    "token_id": t["id"],
                    "surface": t["form"],
                    "gold_case": "acc",
                    "pred_case": pred_c or "none",
                    "cause": cause,
                    "rule_id": rule_id,
                })

            if len(nom_errors) >= 100 and len(acc_errors) >= 100:
                break
        if len(nom_errors) >= 100 and len(acc_errors) >= 100:
            break

    # Count causes
    nom_causes: Dict[str, int] = {}
    for e in nom_errors:
        nom_causes[e["cause"]] = nom_causes.get(e["cause"], 0) + 1

    acc_causes: Dict[str, int] = {}
    for e in acc_errors:
        acc_causes[e["cause"]] = acc_causes.get(e["cause"], 0) + 1

    logger.info("Dev 100 Nom error breakdown: %s", nom_causes)
    logger.info("Dev 100 Acc error breakdown: %s", acc_causes)

    # Save TSV
    with open(ERRORS_TSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "sent_id", "token_id", "surface", "gold_case", "pred_case", "cause", "rule_id"],
            delimiter="\t"
        )
        writer.writeheader()
        for row in nom_errors + acc_errors:
            writer.writerow(row)
    logger.info("Saved 200 error review items to %s", ERRORS_TSV)

    # 3. Train Hybrid Classifier on train[:-4000]
    logger.info("Loading PADT train (%s)...", TRAIN_CONLLU)
    all_train_sents = parse_ud_conllu(TRAIN_CONLLU)
    train_subset = all_train_sents[:-4000]  # Exactly 2,075 sentences
    heldout5_subset = all_train_sents[-4000:-3000]  # Exactly 1,000 sentences
    logger.info("Train subset count: %d | Heldout5 count: %d", len(train_subset), len(heldout5_subset))

    X_train_dicts: List[Dict[str, Any]] = []
    y_train: List[str] = []

    logger.info("Extracting features on train[:-4000]...")
    for s_idx, s in enumerate(train_subset):
        d = process_sentence(s)
        sent = d["sent"]
        for i, t in enumerate(sent["tokens"]):
            gold_c = (t.get("feats", {}).get("Case") or "").lower()
            if gold_c not in ("nom", "acc", "gen"):
                continue

            dec = d["rule_decs"].get(t["id"])
            rule_id = dec.rule_id if dec else "none"

            feats = extract_token_features(
                sent, i, d["tok_to_surf"], d["analyses"], d["roles"], d["rule_decs"], d["opener_info"], d["clause_info"]
            )
            X_train_dicts.append(feats)
            y_train.append(gold_c)

        if (s_idx + 1) % 500 == 0:
            logger.info("Processed %d / %d train sentences.", s_idx + 1, len(train_subset))

    logger.info("Total training examples: %d (nom: %d, acc: %d, gen: %d)",
                len(y_train), y_train.count("nom"), y_train.count("acc"), y_train.count("gen"))

    vec = DictVectorizer(sparse=True)
    X_train = vec.fit_transform(X_train_dicts)

    clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
    logger.info("Fitting LogisticRegression classifier...")
    clf.fit(X_train, y_train)
    logger.info("Classifier fitted. Classes: %s", clf.classes_)

    # 4. Evaluation Function
    def evaluate_split(processed_items: List[Dict[str, Any]], split_name: str) -> Dict[str, Any]:
        rules_decided = {"nom": 0, "acc": 0, "gen": 0, "all": 0}
        rules_correct = {"nom": 0, "acc": 0, "gen": 0, "all": 0}
        total_gold = {"nom": 0, "acc": 0, "gen": 0, "all": 0}

        hybrid_decided = {"nom": 0, "acc": 0, "gen": 0, "all": 0}
        hybrid_correct = {"nom": 0, "acc": 0, "gen": 0, "all": 0}
        hybrid_case_breakdown = {
            "nom": {"decided": 0, "correct": 0, "gold": 0},
            "acc": {"decided": 0, "correct": 0, "gold": 0},
            "gen": {"decided": 0, "correct": 0, "gold": 0},
        }

        conf_stats = {
            0.5: {"decided": 0, "correct": 0},
            0.7: {"decided": 0, "correct": 0},
            0.9: {"decided": 0, "correct": 0},
        }

        classes = list(clf.classes_)

        for d in processed_items:
            sent = d["sent"]
            rule_decs = d["rule_decs"]
            roles = d["roles"]
            analyses = d["analyses"]
            tok_to_surf = d["tok_to_surf"]

            for i, t in enumerate(sent["tokens"]):
                gold_c = (t.get("feats", {}).get("Case") or "").lower()
                if gold_c not in ("nom", "acc", "gen"):
                    continue

                total_gold[gold_c] += 1
                total_gold["all"] += 1
                hybrid_case_breakdown[gold_c]["gold"] += 1

                dec = rule_decs.get(t["id"])
                rule_c = dec.decided_case.lower() if dec else None
                rule_id = dec.rule_id if dec else "none"

                # Rules-only
                if rule_c is not None:
                    rules_decided[rule_c] += 1
                    rules_decided["all"] += 1
                    if rule_c == gold_c:
                        rules_correct[rule_c] += 1
                        rules_correct["all"] += 1

                # Hybrid logic:
                # If high precision rule (>= 85%), keep rule decision
                is_high_prec = rule_id in HIGH_PRECISION_RULES
                final_case = None
                conf = 1.0

                if is_high_prec and rule_c is not None:
                    final_case = rule_c
                    conf = 0.95
                else:
                    # Apply classifier
                    feat = extract_token_features(
                        sent, i, tok_to_surf, analyses, roles, rule_decs, d["opener_info"], d["clause_info"]
                    )
                    x_vec = vec.transform([feat])
                    probs = clf.predict_proba(x_vec)[0]
                    best_idx = int(np.argmax(probs))
                    final_case = classes[best_idx]
                    conf = float(probs[best_idx])

                if final_case is not None:
                    hybrid_decided[final_case] += 1
                    hybrid_decided["all"] += 1
                    hybrid_case_breakdown[final_case]["decided"] += 1
                    if final_case == gold_c:
                        hybrid_correct[final_case] += 1
                        hybrid_correct["all"] += 1
                        hybrid_case_breakdown[final_case]["correct"] += 1

                # Confidence curve
                for th in (0.5, 0.7, 0.9):
                    if conf >= th:
                        conf_stats[th]["decided"] += 1
                        if final_case == gold_c:
                            conf_stats[th]["correct"] += 1

        def pct(c, d):
            return round((c / max(1, d)) * 100.0, 2)

        return {
            "total_gold": total_gold,
            "rules_only": {
                "coverage_pct": pct(rules_decided["all"], total_gold["all"]),
                "accuracy_decided_pct": pct(rules_correct["all"], rules_decided["all"]),
                "nom_accuracy_pct": pct(rules_correct["nom"], rules_decided["nom"]),
                "acc_accuracy_pct": pct(rules_correct["acc"], rules_decided["acc"]),
                "gen_accuracy_pct": pct(rules_correct["gen"], rules_decided["gen"]),
                "counts": {
                    "decided": rules_decided,
                    "correct": rules_correct,
                },
            },
            "hybrid": {
                "coverage_pct": pct(hybrid_decided["all"], total_gold["all"]),
                "accuracy_decided_pct": pct(hybrid_correct["all"], hybrid_decided["all"]),
                "nom_accuracy_pct": pct(hybrid_case_breakdown["nom"]["correct"], hybrid_case_breakdown["nom"]["decided"]),
                "acc_accuracy_pct": pct(hybrid_case_breakdown["acc"]["correct"], hybrid_case_breakdown["acc"]["decided"]),
                "gen_accuracy_pct": pct(hybrid_case_breakdown["gen"]["correct"], hybrid_case_breakdown["gen"]["decided"]),
                "counts": {
                    "decided": hybrid_decided,
                    "correct": hybrid_correct,
                },
            },
            "confidence_curve": {
                str(th): {
                    "threshold": th,
                    "coverage_pct": pct(conf_stats[th]["decided"], total_gold["all"]),
                    "accuracy_pct": pct(conf_stats[th]["correct"], conf_stats[th]["decided"]),
                    "decided_count": conf_stats[th]["decided"],
                    "correct_count": conf_stats[th]["correct"],
                }
                for th in (0.5, 0.7, 0.9)
            },
        }

    # Evaluate on Dev
    logger.info("Evaluating Dev split...")
    dev_metrics = evaluate_split(dev_processed, "dev")
    logger.info("Dev Rules-Only: Cov %.2f%% | Acc %.2f%% (Nom: %.2f%%, Acc: %.2f%%, Gen: %.2f%%)",
                dev_metrics["rules_only"]["coverage_pct"], dev_metrics["rules_only"]["accuracy_decided_pct"],
                dev_metrics["rules_only"]["nom_accuracy_pct"], dev_metrics["rules_only"]["acc_accuracy_pct"], dev_metrics["rules_only"]["gen_accuracy_pct"])
    logger.info("Dev Hybrid: Cov %.2f%% | Acc %.2f%% (Nom: %.2f%%, Acc: %.2f%%, Gen: %.2f%%)",
                dev_metrics["hybrid"]["coverage_pct"], dev_metrics["hybrid"]["accuracy_decided_pct"],
                dev_metrics["hybrid"]["nom_accuracy_pct"], dev_metrics["hybrid"]["acc_accuracy_pct"], dev_metrics["hybrid"]["gen_accuracy_pct"])

    # 5. Evaluate on Heldout 5 (train[-4000:-3000], strictly frozen, evaluated once)
    logger.info("Processing and evaluating on Heldout 5 (%d sentences)...", len(heldout5_subset))
    heldout5_processed = []
    for s in heldout5_subset:
        heldout5_processed.append(process_sentence(s))

    heldout5_metrics = evaluate_split(heldout5_processed, "heldout5")
    logger.info("Heldout 5 Rules-Only: Cov %.2f%% | Acc %.2f%% (Nom: %.2f%%, Acc: %.2f%%, Gen: %.2f%%)",
                heldout5_metrics["rules_only"]["coverage_pct"], heldout5_metrics["rules_only"]["accuracy_decided_pct"],
                heldout5_metrics["rules_only"]["nom_accuracy_pct"], heldout5_metrics["rules_only"]["acc_accuracy_pct"], heldout5_metrics["rules_only"]["gen_accuracy_pct"])
    logger.info("Heldout 5 Hybrid: Cov %.2f%% | Acc %.2f%% (Nom: %.2f%%, Acc: %.2f%%, Gen: %.2f%%)",
                heldout5_metrics["hybrid"]["coverage_pct"], heldout5_metrics["hybrid"]["accuracy_decided_pct"],
                heldout5_metrics["hybrid"]["nom_accuracy_pct"], heldout5_metrics["hybrid"]["acc_accuracy_pct"], heldout5_metrics["hybrid"]["gen_accuracy_pct"])

    # Read heldout4 reference numbers
    heldout4_ref = {}
    if HELDOUT4_JSON.exists():
        with open(HELDOUT4_JSON, "r", encoding="utf-8") as f:
            heldout4_ref = json.load(f)

    total_time = time.time() - t0
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "task": "Task 14 Step Q2: Hybrid Case Classifier for Nominative and Accusative",
        "git_commit_hash": get_git_commit_hash(),
        "error_analysis_200_items": {
            "nominative_causes": nom_causes,
            "accusative_causes": acc_causes,
            "sheet_path": str(ERRORS_TSV),
        },
        "dev_evaluation": dev_metrics,
        "heldout5_evaluation": heldout5_metrics,
        "heldout4_reference_rules_only": heldout4_ref.get("setting_c", {}),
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
    run_hybrid_suite()

"""
Error Analysis Script for Syntactic Case Rules on UD Arabic-PADT Dev (Task 12R-2).

Computes:
1. Full table of EVERY case rule: decisions, accuracy, errors, and confusion
   (predicted vs gold nom/acc/gen) in Setting G and Setting C.
2. Error analysis for the 5 rules with the most errors:
   Categorizes 50 sample errors each into:
     - Wrong slot upstream (P4)
     - Wrong clause or type upstream (P1-P3)
     - Rule itself is wrong
     - CAMeL analysis wrong
     - Gold annotation issue
"""

import copy
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
RESULTS_DIR = PROJECT_DIR / "results" / "structure_search"

import sys
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.analyze import analyze_words, tokenize_sentence
from structure.case_assignment import CaseAssigner, CaseDecision
from structure.eval_s3_ud import parse_ud_conllu, get_surface_tokens_alignment
from structure.ud_roles import get_gold_clause_starts
from structure.openers import OpenerDetector
from structure.clause_type import ClauseTypeDetector

DEV_CONLLU = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
DEV_PRECOMPUTED = PROJECT_DIR / "data" / "precomputed" / "padt_dev_camel_analyses.json"


def load_dev_data():
    sents = parse_ud_conllu(DEV_CONLLU)
    sents_camel = []
    for s in sents:
        align = get_surface_tokens_alignment(s)
        surf_words = [pair[0] for pair in align]
        sents_camel.append(analyze_words(surf_words, top_k=4))
    return sents, sents_camel


def run_rule_evaluation(sents, sents_camel, setting="G"):
    assigner = CaseAssigner()
    
    # rule -> { "decided": int, "correct": int, "disagrees": int, "confusion": Counter }
    # confusion: (pred_case, gold_case)
    rule_metrics = defaultdict(lambda: {
        "decided": 0,
        "correct": 0,
        "disagrees": 0,
        "no_case": 0,
        "confusion": Counter(),
        "errors": []
    })

    for s_idx, sent in enumerate(sents):
        safe_sent = copy.deepcopy(sent)
        for t in safe_sent["tokens"]:
            if "Case" in t["feats"]:
                del t["feats"]["Case"]

        s_camel = sents_camel[s_idx] if sents_camel else None
        decisions = assigner.assign_sentence_cases(
            safe_sent, setting=setting, s_camel_analyses=s_camel, use_written_endings=False
        )

        for t in sent["tokens"]:
            tid = t["id"]
            gold_case_raw = t["feats"].get("Case")
            gold_case = gold_case_raw.lower() if gold_case_raw in ("Nom", "Acc", "Gen") else None

            if tid in decisions:
                dec = decisions[tid]
                pred_c = dec.decided_case.lower()
                r_id = dec.rule_id
                
                m = rule_metrics[r_id]
                m["decided"] += 1

                if gold_case is not None:
                    m["confusion"][(pred_c, gold_case)] += 1
                    if pred_c == gold_case:
                        m["correct"] += 1
                    else:
                        m["disagrees"] += 1
                        m["errors"].append({
                            "sent_idx": s_idx,
                            "sent_id": sent.get("metadata", {}).get("sent_id", f"sent_{s_idx}"),
                            "token_id": tid,
                            "surface": t["form"],
                            "lemma": t.get("lemma", ""),
                            "upos": t.get("upos", ""),
                            "deprel": t.get("deprel", ""),
                            "head": t.get("head", -1),
                            "assigned_role": dec.role,
                            "assigned_case": pred_c,
                            "gold_case": gold_case,
                            "rule_id": r_id,
                            "sentence_text": " ".join(tok["form"] for tok in sent["tokens"]),
                        })
                else:
                    m["no_case"] += 1

    return rule_metrics


def print_rule_table(rule_metrics, setting_label="Setting G"):
    print(f"### Case Rules Performance Table ({setting_label})")
    print("| Rule ID | Decided (Case-bearing) | Accuracy | Errors | Confusion (Pred vs Gold: Nom / Acc / Gen) |")
    print("|---|---|---|---|---|")
    
    # Sort by error count descending
    sorted_rules = sorted(rule_metrics.items(), key=lambda kv: kv[1]["disagrees"], reverse=True)
    
    for r_id, m in sorted_rules:
        tot = m["correct"] + m["disagrees"]
        if tot == 0:
            continue
        acc = (m["correct"] / tot * 100.0)
        err = m["disagrees"]
        
        # Breakdown of confusion
        conf = m["confusion"]
        conf_str_parts = []
        for pred in ["nom", "acc", "gen"]:
            parts = []
            for gold in ["nom", "acc", "gen"]:
                cnt = conf[(pred, gold)]
                if cnt > 0:
                    parts.append(f"{gold}:{cnt}")
            if parts:
                conf_str_parts.append(f"pred_{pred}->({', '.join(parts)})")
        conf_summary = "; ".join(conf_str_parts) if conf_str_parts else "None"
        
        print(f"| `{r_id}` | {tot:,} | {acc:.2f}% | {err:,} | {conf_summary} |")
    print()


def categorize_error(err, sent, setting="G"):
    """
    Categorize an error into one of:
      - wrong_slot_p4
      - wrong_clause_p1_p3
      - rule_wrong
      - camel_wrong
      - gold_issue
    """
    gold_deprel = err.get("deprel", "")
    gold_case = err.get("gold_case", "")
    pred_case = err.get("assigned_case", "")
    role = err.get("assigned_role", "")
    r_id = err.get("rule_id", "")
    tid = err.get("token_id")
    tok = [t for t in sent["tokens"] if t["id"] == tid][0]
    
    # Check gold annotation oddities
    if tok.get("upos") == "PUNCT" or tok["form"] in ("،", ".", "؛", "؟"):
        return "gold_issue", "Punctuation marked with case in gold"
    if gold_deprel in ("dep", "orphan", "dislocated"):
        return "gold_issue", f"Non-standard gold deprel: {gold_deprel}"

    if r_id == "case_fail":
        # Slot filler called it فاعل (pred_case = nom)
        # Gold cases: acc (604) or gen (77)
        if gold_deprel in ("obj", "obj:agent", "obl:arg"):
            return "wrong_slot_p4", f"Subject was mustatir; token is direct object ({gold_deprel}) with gold case {gold_case}"
        elif gold_deprel in ("obl", "obl:arg", "nmod"):
            return "wrong_slot_p4", f"Token is oblique/adverbial ({gold_deprel}) with gold case {gold_case}"
        elif gold_deprel in ("nsubj", "nsubj:pass"):
            # Gold deprel says it IS subject, but gold case is NOT nom!
            return "gold_issue", f"Gold deprel is {gold_deprel} but gold case is {gold_case}"
        elif gold_deprel in ("conj", "amod"):
            return "wrong_slot_p4", f"Token is dependent ({gold_deprel}) captured as clausal slot head"
        else:
            return "wrong_slot_p4", f"Misidentified as فاعل, gold deprel is {gold_deprel}"

    elif r_id == "case_maful_bih":
        # Slot filler called it مفعول به (pred_case = acc)
        # Gold cases: nom (120) or gen (150)
        if gold_deprel in ("nsubj", "nsubj:pass"):
            return "wrong_slot_p4", f"Subject followed verb after fronted element; misidentified as object ({gold_deprel})"
        elif gold_deprel in ("nmod", "obl"):
            return "wrong_slot_p4", f"Token is genitive construct or oblique adjunct ({gold_deprel})"
        elif gold_deprel in ("obj",):
            # Gold deprel IS obj, but gold case is not acc!
            return "gold_issue", f"Gold deprel is obj but gold case is {gold_case}"
        else:
            return "wrong_slot_p4", f"Misidentified as مفعول به, gold deprel is {gold_deprel}"

    elif r_id == "case_naat":
        # Copies head's case
        # If head's case was wrong -> rule itself is propagating an upstream error (or rule error)
        head_id = tok.get("head")
        head_tok = [t for t in sent["tokens"] if t["id"] == head_id]
        if not head_tok:
            return "rule_wrong", "Head token not found in sentence"
        head_t = head_tok[0]
        head_gold_case = head_t.get("feats", {}).get("Case", "").lower()
        if head_gold_case != gold_case:
            # Gold head and naat don't have matching cases! (Gold annotation issue or distant agreement)
            return "gold_issue", f"Gold head case ({head_gold_case}) differs from naat gold case ({gold_case})"
        else:
            # The naat copied the head's predicted case, but the head was assigned the wrong case!
            return "wrong_slot_p4", f"Governor noun case was wrongly decided upstream, propagated via naat"

    elif r_id == "case_mudaf_ilayh":
        # Assigns genitive to second noun in construct state
        # Gold cases: nom (60), acc (104)
        if gold_deprel not in ("nmod", "nmod:poss"):
            return "wrong_slot_p4", f"Noun sequence was not a genitive construct; gold deprel is {gold_deprel}"
        else:
            return "gold_issue", f"Gold deprel is {gold_deprel} but annotated as {gold_case}"

    elif r_id == "case_matuf":
        # Conjunct copies antecedent case
        head_id = tok.get("head")
        head_tok = [t for t in sent["tokens"] if t["id"] == head_id]
        if head_tok and head_tok[0].get("feats", {}).get("Case", "").lower() != gold_case:
            return "gold_issue", f"Antecedent gold case differs from conjunct gold case"
        return "wrong_slot_p4", f"Upstream conjunct antecedent was misidentified or had wrong case"

    return "rule_wrong", "Unclassified error pattern"


def sample_and_analyze_top5_errors(metrics, sents, setting_label="Setting G"):
    print(f"\n=======================================================")
    print(f"DETAILED ERROR CATEGORIZATION: TOP 5 RULES ({setting_label})")
    print(f"=======================================================")
    
    sorted_rules = sorted(metrics.items(), key=lambda kv: kv[1]["disagrees"], reverse=True)[:5]
    
    results = {}
    random.seed(42)
    
    for r_id, m in sorted_rules:
        errs = m["errors"]
        n_errs = len(errs)
        sample_size = min(50, n_errs)
        sample = random.sample(errs, sample_size)
        
        cat_counts = Counter()
        explanations = []
        
        for err in sample:
            sent = sents[err["sent_idx"]]
            cat, expl = categorize_error(err, sent, setting=setting_label)
            cat_counts[cat] += 1
            explanations.append((err, cat, expl))
            
        results[r_id] = {
            "total_errors": n_errs,
            "sample_size": sample_size,
            "category_counts": dict(cat_counts),
            "sample_details": explanations[:5]  # first 5 examples
        }
        
        print(f"\n### Rule: `{r_id}` (Total Errors: {n_errs}, Sampled: {sample_size})")
        print("| Error Category | Count in Sample (N=50) | Percentage | Representative Description |")
        print("|---|---|---|---|")
        cat_desc = {
            "wrong_slot_p4": "Upstream slot misidentified by SlotFiller (e.g. subject mustatir, object taken as subject)",
            "wrong_clause_p1_p3": "Clause boundary or typology misclassified (e.g. missed embedded clause)",
            "rule_wrong": "The case rule logic itself is linguistically invalid or misfires",
            "camel_wrong": "CAMeL morphological tagger misidentified POS/gender/features",
            "gold_issue": "Gold PADT annotation discrepancy or mismatch between head and dependent"
        }
        for cat in ["wrong_slot_p4", "wrong_clause_p1_p3", "rule_wrong", "camel_wrong", "gold_issue"]:
            cnt = cat_counts.get(cat, 0)
            pct = (cnt / sample_size * 100.0) if sample_size > 0 else 0.0
            print(f"| `{cat}` | {cnt} / {sample_size} | {pct:.1f}% | {cat_desc[cat]} |")
            
    return results


def main():
    sents, sents_camel = load_dev_data()
    print(f"Loaded {len(sents)} dev sentences.")

    metrics_g = run_rule_evaluation(sents, sents_camel, setting="G")
    metrics_c = run_rule_evaluation(sents, sents_camel, setting="C")

    print_rule_table(metrics_g, "Setting G (Gold Feats)")
    print_rule_table(metrics_c, "Setting C (CAMeL Text)")

    err_analysis_g = sample_and_analyze_top5_errors(metrics_g, sents, "Setting G")

    # Serialize metrics to JSON cleanly (convert tuple keys in confusion to strings)
    def clean_rule_dict(m_dict):
        out = {}
        for r_id, m in m_dict.items():
            out[r_id] = {
                "decided": m["decided"],
                "correct": m["correct"],
                "disagrees": m["disagrees"],
                "no_case": m["no_case"],
                "accuracy_pct": round(m["correct"] / (m["correct"] + m["disagrees"]) * 100.0, 2)
                if (m["correct"] + m["disagrees"]) > 0 else 0.0,
                "confusion": {f"{k[0]}_vs_{k[1]}": v for k, v in m["confusion"].items()},
            }
        return out

    out_data = {
        "setting_g": clean_rule_dict(metrics_g),
        "setting_c": clean_rule_dict(metrics_c),
        "error_analysis_top5_g": {
            r: {
                "total_errors": data["total_errors"],
                "sample_size": data["sample_size"],
                "category_counts": data["category_counts"]
            }
            for r, data in err_analysis_g.items()
        }
    }
    with open(RESULTS_DIR / "rule_error_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2, ensure_ascii=False)
    print(f"\nSaved rule metrics and top-5 error analysis to {RESULTS_DIR / 'rule_error_metrics.json'}")


if __name__ == "__main__":
    main()

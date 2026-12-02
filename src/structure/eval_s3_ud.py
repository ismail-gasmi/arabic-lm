"""
Evaluation Suite for S3: Grammatical Structure on UD Arabic-PADT.

Evaluates the grammatical segmenter in two settings:
  (G) Gold word features (UD UPOS, Definite, Gender, Number; Case strictly removed)
  (C) CAMeL morphological features on surface text (whole pipeline)

Computes:
  1. Dependency links:
     - Jar links: Precision, Recall, F1 against UD `case` dependencies
     - Idafa links: Precision, Recall, F1 against UD pure idafa (nmod with Case=Gen and no ADP child)
       as well as all nmod:gen links; counts idafa, idafa_chain, zarf_idafa.
     - Naat links: Precision, Recall, F1 against UD `amod` dependencies
  2. Three-way Case Decision Table for every rule category (jar, idafa, naat, zarf, all):
     - Decided & Gold agrees (correct)
     - Decided & Gold disagrees (inflected case mismatch: Nom/Acc vs Gen)
     - Decided & Gold has no Case (pronouns, foreign names, numerals, indeclinables)
     - Accuracy reported both ways:
       (a) Excluding no-case words (traditional / S7 style: agrees / (agrees + disagrees))
       (b) Including no-case words as errors (conservative / E2 style: agrees / total_decided)
  3. Top 30 most frequent words in the "no Case" group.
  4. 1,000 bootstrap resamples over sentences (seed 7) for 95% confidence intervals.
  5. Error catalog: Top 20 common errors with sentences and diagnostic context.

Saves results to: projects/arabic-lm/results/s3_ud_dev_eval.json
"""

import json
import logging
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.analyze import analyze_words, tokenize_sentence
from structure.segmenter import StructureSegmenter, strip_diacritics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_s3_ud")

UPOS_MAP = {
    "NOUN": "noun",
    "ADJ": "adj",
    "ADP": "prep",
    "VERB": "verb",
    "AUX": "verb",
    "PRON": "pron",
    "PUNCT": "punc",
    "NUM": "num",
    "PROPN": "noun_prop",
    "ADV": "adv",
    "CCONJ": "conj",
    "SCONJ": "sconj",
    "PART": "part",
    "DET": "det",
    "X": "unk",
}


def parse_ud_conllu(conllu_path: Path) -> List[Dict[str, Any]]:
    """Parse UD CoNLL-U format file into structured sentence records."""
    sentences = []
    curr_meta = {}
    curr_mwt = {}  # (start_id, end_id) -> surface_form
    curr_tokens = []  # list of token dicts

    with open(conllu_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if curr_tokens:
                    sentences.append({
                        "meta": curr_meta,
                        "mwt": curr_mwt,
                        "tokens": curr_tokens,
                    })
                    curr_meta = {}
                    curr_mwt = {}
                    curr_tokens = []
                continue

            if line.startswith("#"):
                if "=" in line:
                    k, v = line[1:].split("=", 1)
                    curr_meta[k.strip()] = v.strip()
                continue

            parts = line.split("\t")
            if "-" in parts[0]:
                s, e = map(int, parts[0].split("-"))
                curr_mwt[(s, e)] = parts[1]
            elif "." in parts[0]:
                # Skip empty / elided nodes (e.g. 23.1)
                continue
            else:
                tok_id = int(parts[0])
                form = parts[1]
                lemma = parts[2]
                upos = parts[3]
                xpos = parts[4]
                feats_str = parts[5]
                feats = {}
                if feats_str != "_":
                    for item in feats_str.split("|"):
                        if "=" in item:
                            k, v = item.split("=", 1)
                            feats[k] = v

                head = int(parts[6]) if parts[6].isdigit() else 0
                deprel = parts[7]

                curr_tokens.append({
                    "id": tok_id,
                    "form": form,
                    "lemma": lemma,
                    "upos": upos,
                    "xpos": xpos,
                    "feats": feats,
                    "head": head,
                    "deprel": deprel,
                })

        if curr_tokens:
            sentences.append({
                "meta": curr_meta,
                "mwt": curr_mwt,
                "tokens": curr_tokens,
            })

    return sentences


def get_surface_tokens_alignment(sent: Dict[str, Any]) -> List[Tuple[str, List[int]]]:
    """Reconstruct surface tokens and their mapped syntactic token IDs."""
    mwt = sent["mwt"]
    tokens = sent["tokens"]
    res = []
    i = 0
    n = len(tokens)
    while i < n:
        tok_id = tokens[i]["id"]
        matched_mwt = None
        for (s, e), form in mwt.items():
            if s == tok_id:
                matched_mwt = ((s, e), form)
                break

        if matched_mwt:
            (s, e), form = matched_mwt
            res.append((form, list(range(s, e + 1))))
            i += (e - s + 1)
        else:
            res.append((tokens[i]["form"], [tok_id]))
            i += 1
    return res


def compute_bootstrap_ci(values: List[float], n_bootstrap: int = 1000, seed: int = 7) -> Tuple[float, float]:
    """Compute 95% bootstrap confidence interval over sample."""
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    boot_means = []
    for _ in range(n_bootstrap):
        sample = [values[rng.randint(0, n - 1)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()
    low = boot_means[int(0.025 * n_bootstrap)]
    high = boot_means[int(0.975 * n_bootstrap)]
    return round(low, 4), round(high, 4)


def compute_bootstrap_ratio_ci(
    numerators: List[float],
    denominators: List[float],
    n_bootstrap: int = 2000,
    seed: int = 7,
) -> Tuple[float, float]:
    """Compute 95% bootstrap confidence interval for ratio-of-sums (sum(num)/sum(den)).

    Resamples sentences (paired (num, den)) with replacement to ensure the bootstrap
    interval bounds the same statistical estimand as the dataset point estimate.
    """
    assert len(numerators) == len(denominators), "Numerators and denominators must have equal length"
    n = len(numerators)
    if n == 0 or sum(denominators) == 0:
        return 0.0, 0.0

    rng = random.Random(seed)
    boot_ratios = []
    for _ in range(n_bootstrap):
        s_num = 0.0
        s_den = 0.0
        for _ in range(n):
            idx = rng.randint(0, n - 1)
            s_num += numerators[idx]
            s_den += denominators[idx]
        if s_den > 0:
            boot_ratios.append(s_num / s_den)
        else:
            boot_ratios.append(0.0)

    boot_ratios.sort()
    low = boot_ratios[int(0.025 * n_bootstrap)]
    high = boot_ratios[int(0.975 * n_bootstrap)]
    return round(low, 4), round(high, 4)


def build_three_way_table(
    counts: Dict[str, Dict[str, int]],
    no_case_words: Counter,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Format three-way decision table and top-30 no-case words."""
    three_way_table = {}
    for cat in ["jar", "idafa", "naat", "zarf", "inna", "all"]:
        if cat not in counts:
            continue
        agr = counts[cat]["agrees"]
        dis = counts[cat]["disagrees"]
        nc = counts[cat]["no_case"]
        tot = agr + dis + nc
        acc_excl = round(agr / (agr + dis) * 100.0, 2) if (agr + dis) > 0 else 0.0
        acc_incl = round(agr / tot * 100.0, 2) if tot > 0 else 0.0
        three_way_table[cat] = {
            "agrees": agr,
            "disagrees": dis,
            "no_case": nc,
            "total_decided": tot,
            "accuracy_excluding_no_case_pct": acc_excl,
            "accuracy_including_no_case_as_error_pct": acc_incl,
        }

    total_no_case = sum(no_case_words.values())
    top_30_words = []
    for (form, lemma, upos), cnt in no_case_words.most_common(30):
        top_30_words.append({
            "word": form,
            "lemma": lemma,
            "upos": upos,
            "count": cnt,
            "pct_of_no_case": round(cnt / total_no_case * 100.0, 2) if total_no_case > 0 else 0.0,
        })

    return three_way_table, top_30_words


def evaluate_setting_g(sentences: List[Dict[str, Any]], segmenter: StructureSegmenter) -> Dict[str, Any]:
    """Evaluate Setting G: Gold word features (Case strictly removed)."""
    total_case_bearing = 0
    decisions_case_bearing = []  # list of dicts per decided case-bearing word

    # Links tracking
    jar_tp, jar_fp, jar_fn = 0, 0, 0
    idafa_pure_tp, idafa_pure_fp, idafa_pure_fn = 0, 0, 0
    idafa_all_tp, idafa_all_fp, idafa_all_fn = 0, 0, 0
    naat_tp, naat_fp, naat_fn = 0, 0, 0

    # Three-way counts
    cats = ["jar", "idafa", "naat", "zarf", "inna", "all"]
    three_way_counts = {c: {"agrees": 0, "disagrees": 0, "no_case": 0} for c in cats}
    no_case_words = Counter()
    mood_decisions = []

    # Per-sentence paired counts for ratio-of-sums bootstrap CIs
    sent_nums_cov = []
    sent_dens_cov = []
    sent_nums_acc = []
    sent_dens_acc = []

    # Errors catalog
    errors = []

    for sent_idx, sent in enumerate(sentences):
        tokens = sent["tokens"]
        words_data = []

        # Build clean input without Case
        for t in tokens:
            form = t["form"]
            upos = t["upos"]
            feats = t["feats"]

            pos = UPOS_MAP.get(upos, "unk")
            stt = "def" if feats.get("Definite") == "Def" else ("cons" if feats.get("Definite") == "Cons" else ("indef" if feats.get("Definite") == "Ind" else "na"))
            gen = "m" if feats.get("Gender") == "Masc" else ("f" if feats.get("Gender") == "Fem" else "na")
            num = "s" if feats.get("Number") == "Sing" else ("d" if feats.get("Number") == "Dual" else ("p" if feats.get("Number") == "Plur" else "na"))
            prc0 = "Al_det" if feats.get("Definite") == "Def" and (form.startswith("ال") or form.startswith("لل")) else "0"

            clean_analysis = {
                "pos": pos,
                "asp": "i" if feats.get("Aspect") == "Imp" else ("p" if feats.get("Aspect") == "Perf" else "na"),
                "prc0": prc0,
                "prc1": "0",
                "prc2": "0",
                "prc3": "0",
                "enc0": "0",
                "stt": stt,
                "gen": gen,
                "num": num,
                "diptote": False,
                "lex": t["lemma"],
                "score": 1.0,
            }
            words_data.append({"surface": form, "analyses": [clean_analysis]})

        # Run segmenter
        res = segmenter.segment_sentence(words_data)
        word_records = res["words"]
        pred_links = res["links"]

        # 1. Gold Dependency Sets
        gold_jar_links = set()        # (prep_id, noun_id)
        gold_idafa_pure_links = set() # (head_id, dep_id) without ADP children
        gold_idafa_all_links = set()  # (head_id, dep_id) all nmod:gen
        gold_naat_links = set()       # (head_id, adj_id)

        for t in tokens:
            tid = t["id"]
            head = t["head"]
            rel = t["deprel"]
            feats = t["feats"]

            if rel == "case" and head > 0:
                gold_jar_links.add((tid, head))
            elif rel in ("nmod", "nmod:poss") and head > 0 and feats.get("Case") == "Gen":
                gold_idafa_all_links.add((head, tid))
                children = [c for c in tokens if c["head"] == tid]
                has_adp = any(c["deprel"] == "case" and c["upos"] == "ADP" for c in children)
                if not has_adp:
                    gold_idafa_pure_links.add((head, tid))
            elif rel == "amod" and head > 0:
                gold_naat_links.add((head, tid))

        # Predicted Dependency Sets (counting idafa_chain, zarf_idafa, naat_after_idafa)
        pred_jar_set = set()
        pred_idafa_set = set()
        pred_naat_set = set()

        for link in pred_links:
            rel = link.get("relation", "")
            gov_tok_id = tokens[link["governor"]]["id"]
            dep_tok_id = tokens[link["dependent"]]["id"]

            if rel in ("jar", "clitic_jar"):
                pred_jar_set.add((gov_tok_id, dep_tok_id))
            elif rel in ("idafa", "idafa_chain", "idafa_after_jar", "idafa_after_zarf", "zarf_idafa"):
                pred_idafa_set.add((gov_tok_id, dep_tok_id))
            elif rel in ("naat", "naat_after_idafa"):
                pred_naat_set.add((gov_tok_id, dep_tok_id))

        # Compute Link Matches
        jar_tp += len(pred_jar_set & gold_jar_links)
        jar_fp += len(pred_jar_set - gold_jar_links)
        jar_fn += len(gold_jar_links - pred_jar_set)

        idafa_pure_tp += len(pred_idafa_set & gold_idafa_pure_links)
        idafa_pure_fp += len(pred_idafa_set - gold_idafa_pure_links)
        idafa_pure_fn += len(gold_idafa_pure_links - pred_idafa_set)

        idafa_all_tp += len(pred_idafa_set & gold_idafa_all_links)
        idafa_all_fp += len(pred_idafa_set - gold_idafa_all_links)
        idafa_all_fn += len(gold_idafa_all_links - pred_idafa_set)

        naat_tp += len(pred_naat_set & gold_naat_links)
        naat_fp += len(pred_naat_set - gold_naat_links)
        naat_fn += len(gold_naat_links - pred_naat_set)

        # 2. Case Evaluation & Three-Way Counting
        sent_case_bearing = 0
        sent_decided = 0
        sent_correct = 0

        for i, t in enumerate(tokens):
            gold_case = t["feats"].get("Case")
            dec_case = word_records[i]["decided_case"]

            if gold_case in ("Nom", "Gen", "Acc"):
                total_case_bearing += 1
                sent_case_bearing += 1

                if dec_case is not None:
                    sent_decided += 1
                    is_correct = (
                        (dec_case == "gen" and gold_case == "Gen") or
                        (dec_case == "acc" and gold_case == "Acc") or
                        (dec_case == "nom" and gold_case == "Nom")
                    )
                    if is_correct:
                        sent_correct += 1
                    else:
                        errors.append({
                            "sent_id": sent["meta"].get("sent_id", str(sent_idx)),
                            "text": sent["meta"].get("text", ""),
                            "token_id": t["id"],
                            "word": t["form"],
                            "lemma": t["lemma"],
                            "upos": t["upos"],
                            "rule_ids": word_records[i]["rule_ids"],
                            "decided_case": dec_case,
                            "gold_case": gold_case,
                            "certainty": word_records[i]["certainty"],
                            "governor": tokens[word_records[i]["governor"]]["form"] if word_records[i]["governor"] is not None else None,
                        })

                    rules_applied = word_records[i]["rule_ids"]
                    cat = "jar" if any("jar" in r for r in rules_applied) else \
                          "idafa" if any("idafa" in r for r in rules_applied) else \
                          "naat" if any("naat" in r for r in rules_applied) else \
                          "zarf" if any("zarf" in r for r in rules_applied) else \
                          "inna" if any("nasikh" in r for r in rules_applied) else "other"

                    decisions_case_bearing.append({
                        "category": cat,
                        "certainty": word_records[i]["certainty"],
                        "gold_case": gold_case,
                        "correct": is_correct,
                    })

            # Three-way classification across ALL decided tokens
            if dec_case is not None:
                rules_applied = word_records[i]["rule_ids"]
                cat = "jar" if any("jar" in r for r in rules_applied) else \
                      "idafa" if any("idafa" in r for r in rules_applied) else \
                      "naat" if any("naat" in r for r in rules_applied) else \
                      "zarf" if any("zarf" in r for r in rules_applied) else \
                      "inna" if any("nasikh" in r for r in rules_applied) else "other"

                expected_gold = "Gen" if dec_case == "gen" else ("Acc" if dec_case == "acc" else ("Nom" if dec_case == "nom" else None))
                if gold_case == expected_gold:
                    status = "agrees"
                elif gold_case in ("Nom", "Acc", "Gen"):
                    status = "disagrees"
                else:
                    status = "no_case"
                    no_case_words[(t["form"], t["lemma"], t["upos"])] += 1

                for c in [cat, "all"]:
                    if c in three_way_counts:
                        three_way_counts[c][status] += 1

            # Track verb mood decisions
            dec_mood = word_records[i].get("decided_mood")
            if dec_mood is not None:
                gold_mood = t["feats"].get("Mood")
                expected_gold_mood = "Sub" if dec_mood == "sub" else "Jus"
                is_mood_correct = (gold_mood == expected_gold_mood)
                rules_applied = word_records[i]["rule_ids"]
                mood_decisions.append({
                    "token_id": t["id"],
                    "word": t["form"],
                    "lemma": t["lemma"],
                    "upos": t["upos"],
                    "decided_mood": dec_mood,
                    "gold_mood": gold_mood,
                    "rules": rules_applied,
                    "correct": is_mood_correct,
                    "has_gold_mood": gold_mood in ("Sub", "Jus", "Ind"),
                })

        sent_nums_cov.append(sent_decided)
        sent_dens_cov.append(sent_case_bearing)
        sent_nums_acc.append(sent_correct)
        sent_dens_acc.append(sent_decided)

    # Compute Case-Bearing Aggregate Metrics (S7 definition)
    n_decided = len(decisions_case_bearing)
    n_correct = sum(1 for d in decisions_case_bearing if d["correct"])
    coverage_x = n_decided / total_case_bearing if total_case_bearing > 0 else 0.0
    accuracy_y = n_correct / n_decided if n_decided > 0 else 0.0

    cov_ci = compute_bootstrap_ratio_ci(sent_nums_cov, sent_dens_cov)
    acc_ci = compute_bootstrap_ratio_ci(sent_nums_acc, sent_dens_acc)

    # Breakdown by Category on case-bearing words
    categories = ["jar", "idafa", "naat", "zarf", "inna"]
    cat_breakdown = {}
    for cat in categories:
        c_decs = [d for d in decisions_case_bearing if d["category"] == cat]
        n_c = len(c_decs)
        n_corr_c = sum(1 for d in c_decs if d["correct"])
        cat_breakdown[cat] = {
            "decided_count": n_c,
            "share_of_all_case_words_pct": round(n_c / total_case_bearing * 100.0, 2) if total_case_bearing > 0 else 0.0,
            "accuracy_pct": round(n_corr_c / n_c * 100.0, 2) if n_c > 0 else 0.0,
        }

    # Breakdown by Certainty
    cert_breakdown = {}
    for cert in ["all_k_agree", "top1_only"]:
        c_decs = [d for d in decisions_case_bearing if d["certainty"] == cert]
        n_c = len(c_decs)
        n_corr_c = sum(1 for d in c_decs if d["correct"])
        cert_breakdown[cert] = {
            "decided_count": n_c,
            "accuracy_pct": round(n_corr_c / n_c * 100.0, 2) if n_c > 0 else 0.0,
        }

    # Three-way table and top 30 no-case words
    three_way_table, top_30_no_case = build_three_way_table(three_way_counts, no_case_words)

    # Links P/R/F1
    jar_p = jar_tp / (jar_tp + jar_fp) if (jar_tp + jar_fp) > 0 else 0.0
    jar_r = jar_tp / (jar_tp + jar_fn) if (jar_tp + jar_fn) > 0 else 0.0
    jar_f1 = 2 * jar_p * jar_r / (jar_p + jar_r) if (jar_p + jar_r) > 0 else 0.0

    idafa_pure_p = idafa_pure_tp / (idafa_pure_tp + idafa_pure_fp) if (idafa_pure_tp + idafa_pure_fp) > 0 else 0.0
    idafa_pure_r = idafa_pure_tp / (idafa_pure_tp + idafa_pure_fn) if (idafa_pure_tp + idafa_pure_fn) > 0 else 0.0
    idafa_pure_f1 = 2 * idafa_pure_p * idafa_pure_r / (idafa_pure_p + idafa_pure_r) if (idafa_pure_p + idafa_pure_r) > 0 else 0.0

    idafa_all_p = idafa_all_tp / (idafa_all_tp + idafa_all_fp) if (idafa_all_tp + idafa_all_fp) > 0 else 0.0
    idafa_all_r = idafa_all_tp / (idafa_all_tp + idafa_all_fn) if (idafa_all_tp + idafa_all_fn) > 0 else 0.0
    idafa_all_f1 = 2 * idafa_all_p * idafa_all_r / (idafa_all_p + idafa_all_r) if (idafa_all_p + idafa_all_r) > 0 else 0.0

    naat_p = naat_tp / (naat_tp + naat_fp) if (naat_tp + naat_fp) > 0 else 0.0
    naat_r = naat_tp / (naat_tp + naat_fn) if (naat_tp + naat_fn) > 0 else 0.0
    naat_f1 = 2 * naat_p * naat_r / (naat_p + naat_r) if (naat_p + naat_r) > 0 else 0.0

    # Verb mood metrics
    n_mood_decided = len(mood_decisions)
    n_mood_annotated = sum(1 for m in mood_decisions if m["has_gold_mood"])
    n_mood_correct = sum(1 for m in mood_decisions if m["correct"])
    mood_acc = round(n_mood_correct / n_mood_annotated * 100.0, 2) if n_mood_annotated > 0 else 0.0
    mood_stats = {
        "total_decided": n_mood_decided,
        "total_annotated": n_mood_annotated,
        "total_correct": n_mood_correct,
        "accuracy_pct": mood_acc,
        "sub": {
            "decided": sum(1 for m in mood_decisions if m["decided_mood"] == "sub"),
            "annotated": sum(1 for m in mood_decisions if m["decided_mood"] == "sub" and m["has_gold_mood"]),
            "correct": sum(1 for m in mood_decisions if m["decided_mood"] == "sub" and m["correct"]),
        },
        "jus": {
            "decided": sum(1 for m in mood_decisions if m["decided_mood"] == "jus"),
            "annotated": sum(1 for m in mood_decisions if m["decided_mood"] == "jus" and m["has_gold_mood"]),
            "correct": sum(1 for m in mood_decisions if m["decided_mood"] == "jus" and m["correct"]),
        },
    }

    return {
        "setting": "G (Gold word features, Case strictly removed)",
        "total_sentences": len(sentences),
        "total_case_bearing_words": total_case_bearing,
        "total_decided_words_case_bearing": n_decided,
        "total_correct_words_case_bearing": n_correct,
        "coverage_X_pct": round(coverage_x * 100.0, 2),
        "coverage_X_ci95": [round(cov_ci[0] * 100.0, 2), round(cov_ci[1] * 100.0, 2)],
        "accuracy_Y_pct": round(accuracy_y * 100.0, 2),
        "accuracy_Y_ci95": [round(acc_ci[0] * 100.0, 2), round(acc_ci[1] * 100.0, 2)],
        "categories_case_bearing": cat_breakdown,
        "certainty": cert_breakdown,
        "three_way_table": three_way_table,
        "top_30_no_case_words": top_30_no_case,
        "links": {
            "jar": {
                "tp": jar_tp, "fp": jar_fp, "fn": jar_fn,
                "precision": round(jar_p * 100.0, 2), "recall": round(jar_r * 100.0, 2), "f1": round(jar_f1 * 100.0, 2),
            },
            "idafa_pure": {
                "note": "Gold idafa = nmod with Case=Gen and no ADP child (3,590 links)",
                "tp": idafa_pure_tp, "fp": idafa_pure_fp, "fn": idafa_pure_fn,
                "precision": round(idafa_pure_p * 100.0, 2), "recall": round(idafa_pure_r * 100.0, 2), "f1": round(idafa_pure_f1 * 100.0, 2),
            },
            "idafa_all_nmod": {
                "note": "Unconstrained nmod with Case=Gen including PPs (5,490 links)",
                "tp": idafa_all_tp, "fp": idafa_all_fp, "fn": idafa_all_fn,
                "precision": round(idafa_all_p * 100.0, 2), "recall": round(idafa_all_r * 100.0, 2), "f1": round(idafa_all_f1 * 100.0, 2),
            },
            "naat": {
                "tp": naat_tp, "fp": naat_fp, "fn": naat_fn,
                "precision": round(naat_p * 100.0, 2), "recall": round(naat_r * 100.0, 2), "f1": round(naat_f1 * 100.0, 2),
            },
        },
        "verb_mood": mood_stats,
        "errors": errors,
    }


def evaluate_setting_c(sentences: List[Dict[str, Any]], segmenter: StructureSegmenter) -> Dict[str, Any]:
    """Evaluate Setting C: CAMeL features on surface text aligned to UD."""
    total_case_bearing = 0
    decisions_case_bearing = []

    jar_tp, jar_fp, jar_fn = 0, 0, 0
    idafa_pure_tp, idafa_pure_fp, idafa_pure_fn = 0, 0, 0
    idafa_all_tp, idafa_all_fp, idafa_all_fn = 0, 0, 0
    naat_tp, naat_fp, naat_fn = 0, 0, 0

    cats = ["jar", "idafa", "naat", "zarf", "inna", "all"]
    three_way_counts = {c: {"agrees": 0, "disagrees": 0, "no_case": 0} for c in cats}
    no_case_words = Counter()
    mood_decisions = []

    # Per-sentence paired counts for ratio-of-sums bootstrap CIs
    sent_nums_cov = []
    sent_dens_cov = []
    sent_nums_acc = []
    sent_dens_acc = []
    errors = []

    for sent_idx, sent in enumerate(sentences):
        tokens = sent["tokens"]
        surf_tokens_with_ids = get_surface_tokens_alignment(sent)
        surf_words = [form for form, _ in surf_tokens_with_ids]

        # Analyze surface words with CAMeL
        analyzed_data = analyze_words(surf_words, top_k=4)

        # Run segmenter
        res = segmenter.segment_sentence(analyzed_data)
        word_records = res["words"]
        pred_links = res["links"]

        # Map decisions to syntactic token IDs
        tok_id_to_case = {}
        tok_id_to_mood = {}
        for surf_idx, w_rec in enumerate(word_records):
            dec_case = w_rec["decided_case"]
            if dec_case is not None:
                span_ids = surf_tokens_with_ids[surf_idx][1]
                rules_applied = w_rec["rule_ids"]
                cert = w_rec["certainty"]

                if len(span_ids) == 1:
                    target_id = span_ids[0]
                else:
                    target_id = span_ids[-1]
                    for tid in span_ids:
                        t_obj = tokens[tid - 1]
                        if t_obj["upos"] in ("NOUN", "ADJ", "PRON", "NUM", "PROPN"):
                            target_id = tid
                            break

                tok_id_to_case[target_id] = {
                    "case": dec_case,
                    "rules": rules_applied,
                    "certainty": cert,
                    "surf_idx": surf_idx,
                }

            dec_mood = w_rec.get("decided_mood")
            if dec_mood is not None:
                span_ids = surf_tokens_with_ids[surf_idx][1]
                rules_applied = w_rec["rule_ids"]
                cert = w_rec["certainty"]

                target_id = span_ids[-1]
                for tid in span_ids:
                    t_obj = tokens[tid - 1]
                    if t_obj["upos"] in ("VERB", "AUX"):
                        target_id = tid
                        break

                tok_id_to_mood[target_id] = {
                    "mood": dec_mood,
                    "rules": rules_applied,
                    "certainty": cert,
                    "surf_idx": surf_idx,
                }

        # 1. Gold Dependency Sets
        gold_jar_links = set()
        gold_idafa_pure_links = set()
        gold_idafa_all_links = set()
        gold_naat_links = set()

        for t in tokens:
            tid = t["id"]
            head = t["head"]
            rel = t["deprel"]
            feats = t["feats"]

            if rel == "case" and head > 0:
                gold_jar_links.add((tid, head))
            elif rel in ("nmod", "nmod:poss") and head > 0 and feats.get("Case") == "Gen":
                gold_idafa_all_links.add((head, tid))
                children = [c for c in tokens if c["head"] == tid]
                has_adp = any(c["deprel"] == "case" and c["upos"] == "ADP" for c in children)
                if not has_adp:
                    gold_idafa_pure_links.add((head, tid))
            elif rel == "amod" and head > 0:
                gold_naat_links.add((head, tid))

        # Predicted Dependency Sets from surface links (counting idafa_chain, zarf_idafa, naat_after_idafa)
        pred_jar_set = set()
        pred_idafa_set = set()
        pred_naat_set = set()

        for link in pred_links:
            rel = link.get("relation", "")
            g_surf_idx = link["governor"]
            d_surf_idx = link["dependent"]

            g_span = surf_tokens_with_ids[g_surf_idx][1]
            d_span = surf_tokens_with_ids[d_surf_idx][1]

            if rel == "clitic_jar":
                if len(g_span) >= 2:
                    prep_id = g_span[0]
                    noun_id = g_span[1]
                    pred_jar_set.add((prep_id, noun_id))
            elif rel == "jar":
                prep_id = g_span[0]
                noun_id = d_span[0]
                pred_jar_set.add((prep_id, noun_id))
            elif rel in ("idafa", "idafa_chain", "idafa_after_jar", "idafa_after_zarf", "zarf_idafa"):
                head_id = g_span[-1]
                dep_id = d_span[0]
                pred_idafa_set.add((head_id, dep_id))
            elif rel in ("naat", "naat_after_idafa"):
                head_id = g_span[-1]
                adj_id = d_span[0]
                pred_naat_set.add((head_id, adj_id))

        jar_tp += len(pred_jar_set & gold_jar_links)
        jar_fp += len(pred_jar_set - gold_jar_links)
        jar_fn += len(gold_jar_links - pred_jar_set)

        idafa_pure_tp += len(pred_idafa_set & gold_idafa_pure_links)
        idafa_pure_fp += len(pred_idafa_set - gold_idafa_pure_links)
        idafa_pure_fn += len(gold_idafa_pure_links - pred_idafa_set)

        idafa_all_tp += len(pred_idafa_set & gold_idafa_all_links)
        idafa_all_fp += len(pred_idafa_set - gold_idafa_all_links)
        idafa_all_fn += len(gold_idafa_all_links - pred_idafa_set)

        naat_tp += len(pred_naat_set & gold_naat_links)
        naat_fp += len(pred_naat_set - gold_naat_links)
        naat_fn += len(gold_naat_links - pred_naat_set)

        # 2. Case Evaluation & Three-Way Counting
        sent_case_bearing = 0
        sent_decided = 0
        sent_correct = 0

        for t in tokens:
            tid = t["id"]
            gold_case = t["feats"].get("Case")

            if gold_case in ("Nom", "Gen", "Acc"):
                total_case_bearing += 1
                sent_case_bearing += 1

                if tid in tok_id_to_case:
                    sent_decided += 1
                    dec_info = tok_id_to_case[tid]
                    is_correct = (
                        (dec_info["case"] == "gen" and gold_case == "Gen") or
                        (dec_info["case"] == "acc" and gold_case == "Acc") or
                        (dec_info["case"] == "nom" and gold_case == "Nom")
                    )
                    if is_correct:
                        sent_correct += 1
                    else:
                        errors.append({
                            "sent_id": sent["meta"].get("sent_id", str(sent_idx)),
                            "text": sent["meta"].get("text", ""),
                            "token_id": t["id"],
                            "word": t["form"],
                            "lemma": t["lemma"],
                            "upos": t["upos"],
                            "rule_ids": dec_info["rules"],
                            "decided_case": dec_info["case"],
                            "gold_case": gold_case,
                            "certainty": dec_info["certainty"],
                        })

                    rules_applied = dec_info["rules"]
                    cat = "jar" if any("jar" in r for r in rules_applied) else \
                          "idafa" if any("idafa" in r for r in rules_applied) else \
                          "naat" if any("naat" in r for r in rules_applied) else \
                          "zarf" if any("zarf" in r for r in rules_applied) else \
                          "inna" if any("nasikh" in r for r in rules_applied) else "other"

                    decisions_case_bearing.append({
                        "category": cat,
                        "certainty": dec_info["certainty"],
                        "gold_case": gold_case,
                        "correct": is_correct,
                    })

            # Three-way classification across ALL decided tokens
            if tid in tok_id_to_case:
                dec_info = tok_id_to_case[tid]
                rules_applied = dec_info["rules"]
                cat = "jar" if any("jar" in r for r in rules_applied) else \
                      "idafa" if any("idafa" in r for r in rules_applied) else \
                      "naat" if any("naat" in r for r in rules_applied) else \
                      "zarf" if any("zarf" in r for r in rules_applied) else \
                      "inna" if any("nasikh" in r for r in rules_applied) else "other"

                expected_gold = "Gen" if dec_info["case"] == "gen" else ("Acc" if dec_info["case"] == "acc" else ("Nom" if dec_info["case"] == "nom" else None))
                if gold_case == expected_gold:
                    status = "agrees"
                elif gold_case in ("Nom", "Acc", "Gen"):
                    status = "disagrees"
                else:
                    status = "no_case"
                    no_case_words[(t["form"], t["lemma"], t["upos"])] += 1

                for c in [cat, "all"]:
                    if c in three_way_counts:
                        three_way_counts[c][status] += 1

            # Track verb mood decisions
            if tid in tok_id_to_mood:
                m_info = tok_id_to_mood[tid]
                dec_mood = m_info["mood"]
                gold_mood = t["feats"].get("Mood")
                expected_gold_mood = "Sub" if dec_mood == "sub" else "Jus"
                is_mood_correct = (gold_mood == expected_gold_mood)
                mood_decisions.append({
                    "token_id": tid,
                    "word": t["form"],
                    "lemma": t["lemma"],
                    "upos": t["upos"],
                    "decided_mood": dec_mood,
                    "gold_mood": gold_mood,
                    "rules": m_info["rules"],
                    "correct": is_mood_correct,
                    "has_gold_mood": gold_mood in ("Sub", "Jus", "Ind"),
                })

        sent_nums_cov.append(sent_decided)
        sent_dens_cov.append(sent_case_bearing)
        sent_nums_acc.append(sent_correct)
        sent_dens_acc.append(sent_decided)

    n_decided = len(decisions_case_bearing)
    n_correct = sum(1 for d in decisions_case_bearing if d["correct"])
    coverage_x = n_decided / total_case_bearing if total_case_bearing > 0 else 0.0
    accuracy_y = n_correct / n_decided if n_decided > 0 else 0.0

    cov_ci = compute_bootstrap_ratio_ci(sent_nums_cov, sent_dens_cov)
    acc_ci = compute_bootstrap_ratio_ci(sent_nums_acc, sent_dens_acc)

    categories = ["jar", "idafa", "naat", "zarf", "inna"]
    cat_breakdown = {}
    for cat in categories:
        c_decs = [d for d in decisions_case_bearing if d["category"] == cat]
        n_c = len(c_decs)
        n_corr_c = sum(1 for d in c_decs if d["correct"])
        cat_breakdown[cat] = {
            "decided_count": n_c,
            "share_of_all_case_words_pct": round(n_c / total_case_bearing * 100.0, 2) if total_case_bearing > 0 else 0.0,
            "accuracy_pct": round(n_corr_c / n_c * 100.0, 2) if n_c > 0 else 0.0,
        }

    cert_breakdown = {}
    for cert in ["all_k_agree", "top1_only"]:
        c_decs = [d for d in decisions_case_bearing if d["certainty"] == cert]
        n_c = len(c_decs)
        n_corr_c = sum(1 for d in c_decs if d["correct"])
        cert_breakdown[cert] = {
            "decided_count": n_c,
            "accuracy_pct": round(n_corr_c / n_c * 100.0, 2) if n_c > 0 else 0.0,
        }

    three_way_table, top_30_no_case = build_three_way_table(three_way_counts, no_case_words)

    jar_p = jar_tp / (jar_tp + jar_fp) if (jar_tp + jar_fp) > 0 else 0.0
    jar_r = jar_tp / (jar_tp + jar_fn) if (jar_tp + jar_fn) > 0 else 0.0
    jar_f1 = 2 * jar_p * jar_r / (jar_p + jar_r) if (jar_p + jar_r) > 0 else 0.0

    idafa_pure_p = idafa_pure_tp / (idafa_pure_tp + idafa_pure_fp) if (idafa_pure_tp + idafa_pure_fp) > 0 else 0.0
    idafa_pure_r = idafa_pure_tp / (idafa_pure_tp + idafa_pure_fn) if (idafa_pure_tp + idafa_pure_fn) > 0 else 0.0
    idafa_pure_f1 = 2 * idafa_pure_p * idafa_pure_r / (idafa_pure_p + idafa_pure_r) if (idafa_pure_p + idafa_pure_r) > 0 else 0.0

    idafa_all_p = idafa_all_tp / (idafa_all_tp + idafa_all_fp) if (idafa_all_tp + idafa_all_fp) > 0 else 0.0
    idafa_all_r = idafa_all_tp / (idafa_all_tp + idafa_all_fn) if (idafa_all_tp + idafa_all_fn) > 0 else 0.0
    idafa_all_f1 = 2 * idafa_all_p * idafa_all_r / (idafa_all_p + idafa_all_r) if (idafa_all_p + idafa_all_r) > 0 else 0.0

    naat_p = naat_tp / (naat_tp + naat_fp) if (naat_tp + naat_fp) > 0 else 0.0
    naat_r = naat_tp / (naat_tp + naat_fn) if (naat_tp + naat_fn) > 0 else 0.0
    naat_f1 = 2 * naat_p * naat_r / (naat_p + naat_r) if (naat_p + naat_r) > 0 else 0.0

    # Verb mood metrics
    n_mood_decided = len(mood_decisions)
    n_mood_annotated = sum(1 for m in mood_decisions if m["has_gold_mood"])
    n_mood_correct = sum(1 for m in mood_decisions if m["correct"])
    mood_acc = round(n_mood_correct / n_mood_annotated * 100.0, 2) if n_mood_annotated > 0 else 0.0
    mood_stats = {
        "total_decided": n_mood_decided,
        "total_annotated": n_mood_annotated,
        "total_correct": n_mood_correct,
        "accuracy_pct": mood_acc,
        "sub": {
            "decided": sum(1 for m in mood_decisions if m["decided_mood"] == "sub"),
            "annotated": sum(1 for m in mood_decisions if m["decided_mood"] == "sub" and m["has_gold_mood"]),
            "correct": sum(1 for m in mood_decisions if m["decided_mood"] == "sub" and m["correct"]),
        },
        "jus": {
            "decided": sum(1 for m in mood_decisions if m["decided_mood"] == "jus"),
            "annotated": sum(1 for m in mood_decisions if m["decided_mood"] == "jus" and m["has_gold_mood"]),
            "correct": sum(1 for m in mood_decisions if m["decided_mood"] == "jus" and m["correct"]),
        },
    }

    return {
        "setting": "C (CAMeL features on surface text, aligned to UD)",
        "total_sentences": len(sentences),
        "total_case_bearing_words": total_case_bearing,
        "total_decided_words_case_bearing": n_decided,
        "total_correct_words_case_bearing": n_correct,
        "coverage_X_pct": round(coverage_x * 100.0, 2),
        "coverage_X_ci95": [round(cov_ci[0] * 100.0, 2), round(cov_ci[1] * 100.0, 2)],
        "accuracy_Y_pct": round(accuracy_y * 100.0, 2),
        "accuracy_Y_ci95": [round(acc_ci[0] * 100.0, 2), round(acc_ci[1] * 100.0, 2)],
        "categories_case_bearing": cat_breakdown,
        "certainty": cert_breakdown,
        "three_way_table": three_way_table,
        "top_30_no_case_words": top_30_no_case,
        "links": {
            "jar": {
                "tp": jar_tp, "fp": jar_fp, "fn": jar_fn,
                "precision": round(jar_p * 100.0, 2), "recall": round(jar_r * 100.0, 2), "f1": round(jar_f1 * 100.0, 2),
            },
            "idafa_pure": {
                "note": "Gold idafa = nmod with Case=Gen and no ADP child (3,590 links)",
                "tp": idafa_pure_tp, "fp": idafa_pure_fp, "fn": idafa_pure_fn,
                "precision": round(idafa_pure_p * 100.0, 2), "recall": round(idafa_pure_r * 100.0, 2), "f1": round(idafa_pure_f1 * 100.0, 2),
            },
            "idafa_all_nmod": {
                "note": "Unconstrained nmod with Case=Gen including PPs (5,490 links)",
                "tp": idafa_all_tp, "fp": idafa_all_fp, "fn": idafa_all_fn,
                "precision": round(idafa_all_p * 100.0, 2), "recall": round(idafa_all_r * 100.0, 2), "f1": round(idafa_all_f1 * 100.0, 2),
            },
            "naat": {
                "tp": naat_tp, "fp": naat_fp, "fn": naat_fn,
                "precision": round(naat_p * 100.0, 2), "recall": round(naat_r * 100.0, 2), "f1": round(naat_f1 * 100.0, 2),
            },
        },
        "verb_mood": mood_stats,
        "errors": errors,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate structure rules on UD Arabic-PADT.")
    parser.add_argument("--conllu", type=Path, default=PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu")
    parser.add_argument("--slice", type=str, default=None, help="Optional slice expression for sentences, e.g. '-1000:' for heldout2")
    parser.add_argument("--out-json", type=Path, default=PROJECT_DIR / "results" / "s3_ud_dev_eval.json")
    args = parser.parse_args()

    conllu_path = args.conllu
    out_json = args.out_json

    logger.info("Parsing UD Arabic-PADT: %s", conllu_path)
    sents = parse_ud_conllu(conllu_path)
    if args.slice:
        if args.slice.startswith("-"):
            n_last = int(args.slice.lstrip("-").rstrip(":"))
            sents = sents[-n_last:]
        elif ":" in args.slice:
            parts = args.slice.split(":")
            s_idx = int(parts[0]) if parts[0] else 0
            e_idx = int(parts[1]) if parts[1] else len(sents)
            sents = sents[s_idx:e_idx]
        logger.info("Applied slice '%s': %d sentences selected", args.slice, len(sents))
    logger.info("Evaluating %d sentences with %d tokens", len(sents), sum(len(s["tokens"]) for s in sents))

    segmenter = StructureSegmenter()

    logger.info("=== Running Setting G (Gold features, Case strictly removed) ===")
    t0 = time.time()
    res_g = evaluate_setting_g(sents, segmenter)
    t_g = time.time() - t0
    logger.info(
        "Setting G completed in %.2fs: Coverage X = %.2f%% %s, Accuracy Y = %.2f%% %s",
        t_g, res_g["coverage_X_pct"], res_g["coverage_X_ci95"], res_g["accuracy_Y_pct"], res_g["accuracy_Y_ci95"],
    )

    logger.info("=== Running Setting C (CAMeL features on surface text) ===")
    t0 = time.time()
    res_c = evaluate_setting_c(sents, segmenter)
    t_c = time.time() - t0
    logger.info(
        "Setting C completed in %.2fs: Coverage X = %.2f%% %s, Accuracy Y = %.2f%% %s",
        t_c, res_c["coverage_X_pct"], res_c["coverage_X_ci95"], res_c["accuracy_Y_pct"], res_c["accuracy_Y_ci95"],
    )

    all_errors = res_g["errors"]
    logger.info("Collected %d errors in Setting G", len(all_errors))

    ds_name = conllu_path.name
    if args.slice:
        ds_name += f" [slice: {args.slice}]"

    output_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_name": ds_name,
        "conllu_path": str(conllu_path.resolve()),
        "num_sentences": len(sents),
        "total_tokens": sum(len(s["tokens"]) for s in sents),
        "total_case_bearing_words": res_g["total_case_bearing_words"],
        "setting_G": res_g,
        "setting_C": res_c,
        "top_20_errors_setting_G": all_errors[:20],
        "top_30_no_case_words_setting_G": res_g.get("top_30_no_case_words", []),
        "top_30_no_case_words_setting_C": res_c.get("top_30_no_case_words", []),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    logger.info("Saved S3 evaluation results to %s", out_json)


if __name__ == "__main__":
    main()

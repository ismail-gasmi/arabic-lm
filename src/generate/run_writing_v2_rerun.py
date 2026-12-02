"""
Task 23R Step 2: Writing v2 Re-Run with Fixed Measures (Planner, 2026-11-25).

Implements:
1. Length Control:
   - All continuations (model candidates and human references) capped at 15 words.
   - Disqualification: candidates < 8 words dropped before selection, unless all 4 are < 8 words
     (in which case the longest is kept).
   - Reports words and words/continuation per arm.
2. Held-Out Rule Evaluation (Leave-One-Out Testing):
   - For each rule r in {prep_verb, lam_lan_non_imp, naat_disagreement, idafa_al_first}:
     - Select candidate using the other 3 rules (R \\ {r}), tiebreak by avg_log_prob.
     - Evaluate violation rate of r on reader_pick_heldout_r vs model_pick.
     - Test pre-registered decision rule: |mean(Delta_r)| > 2 * max(sd_reader, sd_model)
       and identical sign on all 3 seeds.
3. Real Complete Frame Measure:
   - Verbal clause: finite verb (possessing overt or hidden doer).
   - Nominal clause: mubtada (or noun of inna/kana) and khabar.
   - Reports clause completion share: sum(complete_clauses) / sum(total_clauses) * 100%.
   - Reports legacy candidate-level "any role" share side-by-side.
4. BPC Accounting:
   - Cross-model comparison ONLY on teacher-forced human text.
   - Self-sample BPC reported within each model arm.
5. Candidate Persistence:
   - Serializes all 24,000 candidates to results/generate/writing_v2_candidates.jsonl.gz.
   - Saves aggregate results to results/generate/writing_v2_results_v2.json.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
import logging
import math
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.model import GPTDecoder, LMConfig
from lm.train import load_tokenizer_and_encode_fn
from structure.analyze import get_disambiguator
from structure.frame import ClauseFrame
from structure.parse_frames import SentenceParser

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("writing_v2_rerun")

DEV_TEXT = PROJECT_DIR / "data" / "splits" / "dev_wiki_200k_v2.txt"
RESULTS_JSON_V2 = PROJECT_DIR / "results" / "generate" / "writing_v2_results_v2.json"
CANDIDATES_GZ = PROJECT_DIR / "results" / "generate" / "writing_v2_candidates.jsonl.gz"

PREPOSITIONS = {"في", "من", "على", "إلى", "عن", "مع", "حتى", "ب", "ل", "ك"}
HARD_RULES = ["prep_verb", "lam_lan_non_imp", "naat_disagreement", "idafa_al_first"]


def get_peak_ram_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def load_prompts_and_human(dev_path: Path, n_prompts: int = 1000) -> Tuple[List[str], List[str], List[List[str]]]:
    """Extract prompts (first 10 words) and human continuations (length-controlled to 15 words)."""
    with open(dev_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    prompts: List[str] = []
    human_texts: List[str] = []
    human_clean_words_list: List[List[str]] = []

    for line in lines:
        words = line.split()
        if len(words) >= 15:
            p_words = words[:10]
            rest = words[10:35]
            c_words = []
            for w in rest:
                c_words.append(w)
                if w in (".", "؟", "!", "؛"):
                    break
            clean_c = [w for w in c_words if w not in (".", "،", "؛", "!", "؟")]
            # Length control: cap at 15 words
            eff_clean = clean_c[:15]
            prompts.append(" ".join(p_words))
            human_clean_words_list.append(eff_clean)
            human_texts.append(" ".join(eff_clean))
            if len(prompts) >= n_prompts:
                break

    return prompts, human_texts, human_clean_words_list


def check_sentence_violations_by_rule(words: List[str], disambiguator: Any) -> Dict[str, int]:
    """
    Returns violation counts broken down by the four rule types:
      - prep_verb
      - lam_lan_non_imp
      - naat_disagreement
      - idafa_al_first
    """
    clean_words = [w.strip() for w in words if w.strip() and w not in (".", "،", "؛", "!", "؟")]
    counts = {r: 0 for r in HARD_RULES}
    if len(clean_words) < 2:
        return counts

    try:
        analyses = disambiguator.disambiguate(clean_words)
    except Exception:
        return counts

    for i in range(len(clean_words) - 1):
        w1 = clean_words[i]
        w2 = clean_words[i + 1]
        a1 = analyses[i].analyses[0].analysis if analyses[i].analyses else {}
        a2 = analyses[i + 1].analyses[0].analysis if analyses[i + 1].analyses else {}

        pos1 = a1.get("pos", "")
        pos2 = a2.get("pos", "")
        prc0_1 = a1.get("prc0", "")
        prc0_2 = a2.get("prc0", "")
        gen1 = a1.get("gen", "")
        gen2 = a2.get("gen", "")
        asp2 = a2.get("asp", "")

        # 1. Preposition + Verb
        if w1 in PREPOSITIONS or pos1 in ("prep", "adp"):
            if pos2 in ("verb", "verb_pseudo"):
                counts["prep_verb"] += 1

        # 2. لم / لن + non-imperfect verb
        if w1 in ("لم", "لن"):
            if pos2 != "verb" or asp2 != "i":
                counts["lam_lan_non_imp"] += 1

        # 3. Attributive Naat Definiteness / Gender Disagreement
        has_al_1 = (prc0_1 == "Al_det" or w1.startswith("ال"))
        has_al_2 = (prc0_2 == "Al_det" or w2.startswith("ال"))
        if pos1 == "noun" and pos2 == "adj":
            is_naat_viol = False
            if has_al_1 and not has_al_2:
                if not any(w2.endswith(t) for t in ("ٌ", "ً", "ٍ")):
                    is_naat_viol = True
            if gen1 in ("m", "f") and gen2 in ("m", "f") and gen1 != gen2:
                is_naat_viol = True
            if is_naat_viol:
                counts["naat_disagreement"] += 1

        # 4. Idafa with Al on first term
        if has_al_1 and pos1 == "noun" and pos2 == "noun" and not has_al_2:
            if not any(w2.startswith(p) for p in ("و", "ف")):
                counts["idafa_al_first"] += 1

    return counts


def is_clause_complete(cl: ClauseFrame) -> bool:
    """
    Checks if a syntactic clause is complete according to classical rules:
      - Verbal clause ('فعلية'): has a finite verb ('فعل') AND a doer slot
        (either overt 'فاعل' / 'نائب فاعل', or concealed pronoun 'ضمير مستتر'
        inherent in the verb's inflection).
        Thus, a verbal clause is complete iff it contains at least one verb ('فعل').
      - Nominal clause ('اسمية'): has a topic/mubtada ('مبتدأ') AND a predicate/khabar ('خبر'),
        or an embedded verbal predicate with both topic and verb.
    """
    roles = {w.role for w in cl.words}
    if cl.type == "فعلية":
        return "فعل" in roles
    elif cl.type == "اسمية":
        has_topic = "مبتدأ" in roles
        has_predicate = "خبر" in roles
        if not has_predicate and ("فاعل" in roles or "مبتدأ" in roles) and "فعل" in roles:
            return True
        return has_topic and has_predicate
    else:
        # Undecided / other clause type
        if "فعل" in roles:
            return True
        if "مبتدأ" in roles and "خبر" in roles:
            return True
        return False


def score_clause_completeness(words: List[str], parser: SentenceParser) -> Tuple[int, int, bool]:
    """
    Parses words into clauses and returns:
      (n_complete_clauses, n_total_clauses, legacy_any_role)
    """
    if not words:
        return 0, 0, False
    try:
        frames = parser.parse_sentence(words, is_ud=False)
        total_clauses = len(frames)
        complete_clauses = sum(1 for cl in frames if is_clause_complete(cl))
        legacy_any_role = any(w.role not in ("other", None, "") for cl in frames for w in cl.words)
        return complete_clauses, total_clauses, legacy_any_role
    except Exception:
        return 0, 0, False


def compute_human_bpc(
    model: GPTDecoder,
    prompts: List[str],
    human_texts: List[str],
    tokenizer_type: str,
    tok_obj: Any,
    encode_fn: Any,
    device: torch.device,
) -> float:
    """Computes teacher-forced BPC of human continuations under the model."""
    model.eval()
    is_rp = (tokenizer_type == "rp")
    word_sep_id = tok_obj.token_to_id.get("[WORD_SEP]", 2) if is_rp else None

    total_neg_log2 = 0.0
    total_chars = 0

    with torch.no_grad():
        for p_text, c_text in zip(prompts, human_texts):
            c_chars = len(c_text.replace(" ", ""))
            if c_chars == 0:
                continue

            if is_rp:
                p_words = p_text.split()
                p_ids = []
                for i, w in enumerate(p_words):
                    if i > 0:
                        p_ids.append(word_sep_id)
                    p_ids.extend(tok_obj.encode(w))

                c_words = c_text.split()
                c_ids = []
                for i, w in enumerate(c_words):
                    c_ids.append(word_sep_id)
                    c_ids.extend(tok_obj.encode(w))
            else:
                p_ids = encode_fn(p_text)
                c_ids = encode_fn(" " + c_text)

            if len(c_ids) == 0:
                continue

            full_ids = p_ids + c_ids
            if len(full_ids) > 512:
                full_ids = full_ids[:512]
                c_ids = full_ids[len(p_ids):]
                if len(c_ids) == 0:
                    continue

            x = torch.tensor([full_ids], dtype=torch.long, device=device)
            logits, _ = model(x)
            start_idx = max(0, len(p_ids) - 1)
            target_logits = logits[0, start_idx : len(full_ids) - 1, :]
            targets = torch.tensor(c_ids[:target_logits.size(0)], dtype=torch.long, device=device)

            log_probs = F.log_softmax(target_logits, dim=-1)
            token_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)

            neg_log2 = -(token_log_probs.sum().item()) / math.log(2.0)
            total_neg_log2 += neg_log2
            total_chars += c_chars

    return total_neg_log2 / max(1, total_chars)


def generate_candidate_batch(
    model: GPTDecoder,
    prompts: List[str],
    tokenizer_type: str,
    tok_obj: Any,
    encode_fn: Any,
    device: torch.device,
    candidate_idx: int,
    base_seed: int,
    p_nucleus: float = 0.9,
    max_new_tokens: int = 25,
    batch_size: int = 32,
) -> List[Dict[str, Any]]:
    """
    Generates 1 continuation candidate per prompt across the batch with length control.
    """
    model.eval()
    is_rp = (tokenizer_type == "rp")
    word_sep_id = tok_obj.token_to_id.get("[WORD_SEP]", 2) if is_rp else None
    pad_id = 0
    stop_ids = {6737, 6743} if is_rp else {17, 152, 257}

    results: List[Dict[str, Any]] = []
    n_prompts = len(prompts)

    for b_start in range(0, n_prompts, batch_size):
        b_prompts = prompts[b_start : b_start + batch_size]
        b_size = len(b_prompts)

        encoded_prompts: List[List[int]] = []
        for p_text in b_prompts:
            words = p_text.split()
            if is_rp:
                t_ids = []
                for i, w in enumerate(words):
                    if i > 0:
                        t_ids.append(word_sep_id)
                    t_ids.extend(tok_obj.encode(w))
                encoded_prompts.append(t_ids)
            else:
                encoded_prompts.append(encode_fn(p_text))

        max_p_len = max(len(ep) for ep in encoded_prompts)
        padded_ids = []
        for p_idx in range(b_size):
            pad_len = max_p_len - len(encoded_prompts[p_idx])
            padded_ids.append([pad_id] * pad_len + encoded_prompts[p_idx])

        curr_ids = torch.tensor(padded_ids, dtype=torch.long, device=device)
        generated_ids: List[List[int]] = [[] for _ in range(b_size)]
        generated_logprobs: List[List[float]] = [[] for _ in range(b_size)]
        finished: List[bool] = [False] * b_size

        torch.manual_seed(base_seed * 10000 + candidate_idx * 1000 + b_start)

        with torch.no_grad():
            for step in range(max_new_tokens):
                if all(finished):
                    break

                logits, _ = model(curr_ids)
                next_logits = logits[:, -1, :]
                probs = torch.softmax(next_logits, dim=-1)
                log_probs_all = torch.log_softmax(next_logits, dim=-1)

                sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

                sorted_indices_to_remove = cumulative_probs > p_nucleus
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = False

                for b in range(b_size):
                    to_remove = sorted_indices[b, sorted_indices_to_remove[b]]
                    probs[b, to_remove] = 0.0
                    p_sum = probs[b].sum()
                    if p_sum > 0:
                        probs[b] = probs[b] / p_sum
                    else:
                        probs[b] = sorted_probs[b, :1] / sorted_probs[b, :1].sum()

                next_tok = torch.multinomial(probs, num_samples=1)

                for b in range(b_size):
                    if not finished[b]:
                        tok_val = next_tok[b].item()
                        lp_val = log_probs_all[b, tok_val].item()
                        generated_ids[b].append(tok_val)
                        generated_logprobs[b].append(lp_val)
                        if tok_val in stop_ids:
                            finished[b] = True

                curr_ids = torch.cat([curr_ids, next_tok], dim=1)

        # Decode & apply length control
        for b in range(b_size):
            raw_decoded = tok_obj.decode(generated_ids[b]).strip()
            if "." in raw_decoded:
                clean = raw_decoded.split(".")[0].strip() + " ."
            elif "؟" in raw_decoded:
                clean = raw_decoded.split("؟")[0].strip() + " ؟"
            elif "!" in raw_decoded:
                clean = raw_decoded.split("!")[0].strip() + " !"
            else:
                clean = raw_decoded

            toks_count = len(generated_ids[b])
            tot_lp = sum(generated_logprobs[b]) if toks_count > 0 else -100.0
            avg_lp = tot_lp / max(1, toks_count)

            words = clean.split()
            clean_w = [w for w in words if w not in (".", "،", "؛", "!", "؟")]
            # Length control: strictly cap at 15 words
            eff_words = clean_w[:15]
            eff_text = " ".join(eff_words)
            c_chars = len(eff_text.replace(" ", ""))
            tot_bits = -tot_lp / math.log(2.0)
            bpc = (tot_bits / max(1, c_chars)) if c_chars > 0 else 10.0

            results.append({
                "raw_text": clean,
                "text": eff_text,
                "words": eff_words,
                "num_words": len(eff_words),
                "num_tokens": toks_count,
                "num_chars": c_chars,
                "total_bits": tot_bits,
                "total_log_prob": tot_lp,
                "avg_log_prob": avg_lp,
                "bpc": bpc,
            })

    return results


def score_candidate(cand: Dict[str, Any], disambiguator: Any, parser: SentenceParser) -> None:
    """Computes grammatical violations by rule and clause completeness in place."""
    cand["violations_by_rule"] = check_sentence_violations_by_rule(cand["words"], disambiguator)
    cand["total_violations"] = sum(cand["violations_by_rule"].values())
    n_comp, n_tot, leg_role = score_clause_completeness(cand["words"], parser)
    cand["complete_clauses"] = n_comp
    cand["total_clauses"] = n_tot
    cand["complete_frame_legacy"] = leg_role


def select_picks_for_prompt_rerun(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Applies pre-registered length control and selection rules:
    - Candidate 0 is first_sample (unfiltered).
    - Disqualification: candidates with num_words < 8 are dropped unless ALL 4 are < 8,
      in which case the candidate(s) with max num_words are retained.
    - model_pick: candidate in pool with highest avg_log_prob.
    - reader_pick_full: candidate in pool with lowest total_violations, tiebreak by avg_log_prob.
    - For each held-out rule r:
      - reader_pick_heldout[r]: candidate in pool with lowest violations on R \\ {r},
        tiebreak by avg_log_prob.
    """
    first_sample = candidates[0]

    # Length-control filter
    pool = [c for c in candidates if c["num_words"] >= 8]
    if not pool:
        max_len = max(c["num_words"] for c in candidates)
        pool = [c for c in candidates if c["num_words"] == max_len]

    # Model pick: highest avg_log_prob
    model_sorted = sorted(pool, key=lambda c: -c["avg_log_prob"])
    model_pick = model_sorted[0]

    # Reader pick (full 4-rule): minimize total_violations, tiebreak avg_log_prob
    reader_sorted = sorted(pool, key=lambda c: (c["total_violations"], -c["avg_log_prob"]))
    reader_pick_full = reader_sorted[0]

    # Held-out picks
    heldout_picks: Dict[str, Dict[str, Any]] = {}
    for r in HARD_RULES:
        # Score on R \ {r}
        h_sorted = sorted(
            pool,
            key=lambda c: (
                sum(v for rule_k, v in c["violations_by_rule"].items() if rule_k != r),
                -c["avg_log_prob"]
            )
        )
        heldout_picks[r] = h_sorted[0]

    return {
        "first_sample": first_sample,
        "model_pick": model_pick,
        "reader_pick_full": reader_pick_full,
        "reader_pick_heldout": heldout_picks,
    }


def aggregate_arm_metrics(picks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes summary metrics for a list of picked continuations."""
    n = len(picks)
    total_words = sum(p["num_words"] for p in picks)
    words_per_cont = round(total_words / max(1, n), 2)
    tot_viol = sum(p["total_violations"] for p in picks)
    viol_rate = round((tot_viol / max(1, total_words)) * 1000.0, 2)

    by_rule = {r: sum(p["violations_by_rule"].get(r, 0) for p in picks) for r in HARD_RULES}
    by_rule_rate = {r: round((cnt / max(1, total_words)) * 1000.0, 2) for r, cnt in by_rule.items()}

    tot_clauses = sum(p["total_clauses"] for p in picks)
    comp_clauses = sum(p["complete_clauses"] for p in picks)
    clause_share = round((comp_clauses / max(1, tot_clauses)) * 100.0, 2)

    legacy_count = sum(1 for p in picks if p["complete_frame_legacy"])
    legacy_share = round((legacy_count / max(1, n)) * 100.0, 2)

    total_bits = sum(p.get("total_bits", 0.0) for p in picks)
    total_chars = sum(p.get("num_chars", len(p["text"].replace(" ", ""))) for p in picks)
    mean_bpc = round(total_bits / max(1, total_chars), 4)

    return {
        "n_continuations": n,
        "total_words": total_words,
        "words_per_continuation": words_per_cont,
        "total_violations": tot_viol,
        "violations_per_1000_words": viol_rate,
        "violations_by_rule": by_rule,
        "violations_per_1000_by_rule": by_rule_rate,
        "total_clauses": tot_clauses,
        "complete_clauses": comp_clauses,
        "clause_completion_share_pct": clause_share,
        "legacy_any_role_share_pct": legacy_share,
        "mean_bpc": mean_bpc,
    }


def compute_mean_sd(values: List[float]) -> Tuple[float, float]:
    """Computes sample mean and sample standard deviation."""
    n = len(values)
    if n <= 1:
        return values[0] if values else 0.0, 0.0
    mean_val = sum(values) / n
    variance = sum((x - mean_val) ** 2 for x in values) / (n - 1)
    return mean_val, math.sqrt(variance)


def test_preregistered_decision(diffs: List[float], sds_reader: List[float], sds_model: List[float]) -> Dict[str, Any]:
    """
    Evaluates:
      |mean(Delta)| > 2 * max(sd_reader, sd_model)
      AND sign(Delta) is identical across all seeds.
    """
    mean_diff, sd_diff = compute_mean_sd(diffs)
    # Check max sd of the two underlying measures across seeds
    # Here sds_reader and sds_model are single numbers across the 3 seeds
    max_underlying_sd = max(compute_mean_sd(sds_reader)[1], compute_mean_sd(sds_model)[1])
    # Also compare against sd_diff
    threshold_underlying = 2.0 * max_underlying_sd
    threshold_diff = 2.0 * sd_diff

    same_sign = (all(d > 0 for d in diffs) or all(d < 0 for d in diffs)) and len(diffs) == 3
    passes = (abs(mean_diff) > threshold_underlying) and same_sign

    return {
        "diffs": [round(d, 4) for d in diffs],
        "mean_diff": round(mean_diff, 4),
        "sd_diff": round(sd_diff, 4),
        "max_underlying_sd": round(max_underlying_sd, 4),
        "threshold_2x_max_sd": round(threshold_underlying, 4),
        "same_sign_all_seeds": same_sign,
        "passed": passes,
        "verdict": "PASS" if passes else "FAIL",
    }


def run_suite(args: argparse.Namespace) -> None:
    torch.set_num_threads(2)
    device = torch.device("cpu")
    t_start = time.time()

    RESULTS_JSON_V2.parent.mkdir(parents=True, exist_ok=True)
    logger.info("==================================================================")
    logger.info("TASK 23R STEP 2: WRITING V2 RE-RUN WITH FIXED MEASURES")
    logger.info("==================================================================")

    # 1. Load Prompts and Human Continuations
    n_prompts = args.n_prompts
    prompts, human_texts, human_words_list = load_prompts_and_human(DEV_TEXT, n_prompts=n_prompts)
    logger.info("Loaded %d dev prompts and human continuations (length-controlled <= 15 words).", len(prompts))

    # 2. Tools
    disambiguator = get_disambiguator()
    parser = SentenceParser()

    # 3. Score Human Continuations Baseline (Length Controlled)
    logger.info("Scoring human continuation baseline on %d prompts...", len(human_words_list))
    human_clean_words = []
    human_viol_by_rule = {r: 0 for r in HARD_RULES}
    human_total_clauses = 0
    human_complete_clauses = 0
    human_legacy_count = 0

    for eff_words in human_words_list:
        human_clean_words.extend(eff_words)
        v_dict = check_sentence_violations_by_rule(eff_words, disambiguator)
        for r, cnt in v_dict.items():
            human_viol_by_rule[r] += cnt
        n_comp, n_tot, leg_role = score_clause_completeness(eff_words, parser)
        human_complete_clauses += n_comp
        human_total_clauses += n_tot
        if leg_role:
            human_legacy_count += 1

    human_tot_words = len(human_clean_words)
    human_tot_viol = sum(human_viol_by_rule.values())
    human_viol_rate = round((human_tot_viol / max(1, human_tot_words)) * 1000.0, 2)
    human_clause_share = round((human_complete_clauses / max(1, human_total_clauses)) * 100.0, 2)
    human_legacy_share = round((human_legacy_count / max(1, len(human_words_list))) * 100.0, 2)

    human_summary = {
        "n_continuations": len(human_words_list),
        "total_words": human_tot_words,
        "words_per_continuation": round(human_tot_words / max(1, len(human_words_list)), 2),
        "total_violations": human_tot_viol,
        "violations_per_1000_words": human_viol_rate,
        "violations_by_rule": human_viol_by_rule,
        "violations_per_1000_by_rule": {r: round((c / max(1, human_tot_words)) * 1000.0, 2) for r, c in human_viol_by_rule.items()},
        "total_clauses": human_total_clauses,
        "complete_clauses": human_complete_clauses,
        "clause_completion_share_pct": human_clause_share,
        "legacy_any_role_share_pct": human_legacy_share,
    }
    logger.info("Human Baseline (Length Capped <= 15w): Words/cont: %.2f | Violations/1k: %.2f | Clause Completion: %.2f%%",
                human_summary["words_per_continuation"], human_viol_rate, human_clause_share)

    # 4. Checkpoints
    checkpoints_map = {
        "bpe8k_flat_v2_10m": {
            101: PROJECT_DIR / "results" / "checkpoints" / "q4" / "bpe8k_flat_v2_10m_s101" / "checkpoint_latest.pt",
            102: PROJECT_DIR / "results" / "checkpoints" / "v4" / "bpe8k_flat_v2_10m_s102" / "checkpoint_latest.pt",
            103: PROJECT_DIR / "results" / "checkpoints" / "u3" / "bpe8k_flat_v2_10m_s103" / "checkpoint_latest.pt",
        },
        "rp_flat_v2_10m": {
            101: PROJECT_DIR / "results" / "checkpoints" / "q4" / "rp_flat_v2_10m_s101" / "checkpoint_latest.pt",
            102: PROJECT_DIR / "results" / "checkpoints" / "v4" / "rp_flat_v2_10m_s102" / "checkpoint_latest.pt",
            103: PROJECT_DIR / "results" / "checkpoints" / "u3" / "rp_flat_v2_10m_s103" / "checkpoint_latest.pt",
        },
    }

    all_model_results: Dict[str, Any] = {}
    all_candidate_records: List[Dict[str, Any]] = []

    for arm, seed_dict in checkpoints_map.items():
        all_model_results[arm] = {"seeds": {}, "summary": {}}
        is_rp = arm.startswith("rp")

        if is_rp:
            tok_path = PROJECT_DIR / "data" / "tokenizers" / "rp_tokenizer_v3"
            tok_type = "rp"
        else:
            tok_path = PROJECT_DIR / "data" / "tokenizers" / "bpe8k_v3" / "tokenizer.json"
            tok_type = "bpe"

        tok_obj, encode_fn, vocab_size = load_tokenizer_and_encode_fn(tok_type, tok_path)
        lm_cfg = LMConfig(
            d_model=128,
            n_layers=4,
            n_heads=4,
            vocab_size=vocab_size,
            max_seq_len=512,
        )

        for seed, ckpt_path in seed_dict.items():
            logger.info("------------------------------------------------------------------")
            logger.info("Evaluating %s Seed %d from %s", arm, seed, ckpt_path)
            logger.info("------------------------------------------------------------------")

            model = GPTDecoder(lm_cfg).to(device)
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
            model.eval()

            # Teacher-forced BPC on human continuation
            human_bpc = compute_human_bpc(
                model=model,
                prompts=prompts,
                human_texts=human_texts,
                tokenizer_type=tok_type,
                tok_obj=tok_obj,
                encode_fn=encode_fn,
                device=device,
            )
            logger.info("[%s_s%d] Teacher-Forced Human BPC: %.4f", arm, seed, human_bpc)

            # Sample 4 candidates for all prompts
            all_candidates: List[List[Dict[str, Any]]] = [[] for _ in range(len(prompts))]
            t_gen_start = time.time()
            for cand_idx in range(4):
                cands_batch = generate_candidate_batch(
                    model=model,
                    prompts=prompts,
                    tokenizer_type=tok_type,
                    tok_obj=tok_obj,
                    encode_fn=encode_fn,
                    device=device,
                    candidate_idx=cand_idx,
                    base_seed=seed,
                    p_nucleus=0.9,
                    max_new_tokens=25,
                    batch_size=32,
                )
                for p_idx, cand in enumerate(cands_batch):
                    score_candidate(cand, disambiguator, parser)
                    all_candidates[p_idx].append(cand)

                    # Store candidate record for serialization
                    all_candidate_records.append({
                        "prompt_id": p_idx,
                        "model": arm,
                        "seed": seed,
                        "sample_idx": cand_idx,
                        "text": cand["text"],
                        "words": cand["words"],
                        "num_words": cand["num_words"],
                        "violations_by_rule": cand["violations_by_rule"],
                        "total_violations": cand["total_violations"],
                        "avg_log_prob": round(cand["avg_log_prob"], 4),
                        "bpc": round(cand["bpc"], 4),
                        "complete_clauses": cand["complete_clauses"],
                        "total_clauses": cand["total_clauses"],
                        "complete_frame_legacy": cand["complete_frame_legacy"],
                    })

            t_gen = time.time() - t_gen_start
            logger.info("[%s_s%d] Generated & scored 4x%d continuations in %.2f s.", arm, seed, len(prompts), t_gen)

            # Perform picks for each prompt
            first_sample_picks = []
            model_picks = []
            reader_full_picks = []
            reader_heldout_picks: Dict[str, List[Dict[str, Any]]] = {r: [] for r in HARD_RULES}

            for p_idx, cands in enumerate(all_candidates):
                picks = select_picks_for_prompt_rerun(cands)
                first_sample_picks.append(picks["first_sample"])
                model_picks.append(picks["model_pick"])
                reader_full_picks.append(picks["reader_pick_full"])
                for r in HARD_RULES:
                    reader_heldout_picks[r].append(picks["reader_pick_heldout"][r])

            # Strategy Metrics
            m_first = aggregate_arm_metrics(first_sample_picks)
            m_model = aggregate_arm_metrics(model_picks)
            m_reader = aggregate_arm_metrics(reader_full_picks)

            # Held-Out Rule Metrics for this seed
            heldout_seed_res: Dict[str, Any] = {}
            for r in HARD_RULES:
                h_picks = reader_heldout_picks[r]
                h_words = sum(p["num_words"] for p in h_picks)
                h_viols = sum(p["violations_by_rule"].get(r, 0) for p in h_picks)
                h_rate = round((h_viols / max(1, h_words)) * 1000.0, 2)

                m_viols = sum(p["violations_by_rule"].get(r, 0) for p in model_picks)
                m_words = m_model["total_words"]
                m_rate = round((m_viols / max(1, m_words)) * 1000.0, 2)

                delta = round(h_rate - m_rate, 2)
                heldout_seed_res[r] = {
                    "reader_pick_heldout_r": {
                        "violations": h_viols,
                        "words": h_words,
                        "rate_per_1000": h_rate,
                    },
                    "model_pick": {
                        "violations": m_viols,
                        "words": m_words,
                        "rate_per_1000": m_rate,
                    },
                    "delta_r": delta,
                }

            all_model_results[arm]["seeds"][seed] = {
                "teacher_forced_human_bpc": round(human_bpc, 4),
                "first_sample": m_first,
                "model_pick": m_model,
                "reader_pick_full": m_reader,
                "heldout_rule_eval": heldout_seed_res,
            }
            logger.info("[%s_s%d] Complete: Words/cont: %.2f | V/1k: %.2f -> %.2f (reader) | Clause Compl: %.2f%%",
                        arm, seed, m_reader["words_per_continuation"], m_model["violations_per_1000_words"],
                        m_reader["violations_per_1000_words"], m_reader["clause_completion_share_pct"])

        # 5. Summarize across seeds for this arm
        seeds = list(seed_dict.keys())
        summary: Dict[str, Any] = {}

        # Teacher-forced BPC on human text
        human_bpcs = [all_model_results[arm]["seeds"][s]["teacher_forced_human_bpc"] for s in seeds]
        h_bpc_m, h_bpc_sd = compute_mean_sd(human_bpcs)
        summary["teacher_forced_human_bpc"] = {"mean": round(h_bpc_m, 4), "sd": round(h_bpc_sd, 4)}

        for strat in ["first_sample", "model_pick", "reader_pick_full"]:
            strat_summary: Dict[str, Any] = {}
            for metric in ["words_per_continuation", "violations_per_1000_words", "clause_completion_share_pct", "legacy_any_role_share_pct", "mean_bpc"]:
                vals = [all_model_results[arm]["seeds"][s][strat][metric] for s in seeds]
                m_val, sd_val = compute_mean_sd(vals)
                strat_summary[metric] = {"mean": round(m_val, 2 if metric != "mean_bpc" else 4), "sd": round(sd_val, 2 if metric != "mean_bpc" else 4)}
            summary[strat] = strat_summary

        # Held-out rule summary across seeds
        heldout_summary: Dict[str, Any] = {}
        for r in HARD_RULES:
            h_rates = [all_model_results[arm]["seeds"][s]["heldout_rule_eval"][r]["reader_pick_heldout_r"]["rate_per_1000"] for s in seeds]
            m_rates = [all_model_results[arm]["seeds"][s]["heldout_rule_eval"][r]["model_pick"]["rate_per_1000"] for s in seeds]
            deltas = [all_model_results[arm]["seeds"][s]["heldout_rule_eval"][r]["delta_r"] for s in seeds]

            h_m, h_sd = compute_mean_sd(h_rates)
            m_m, m_sd = compute_mean_sd(m_rates)
            d_m, d_sd = compute_mean_sd(deltas)

            max_sd = max(h_sd, m_sd)
            thresh = 2.0 * max_sd
            same_sign = (all(d > 0 for d in deltas) or all(d < 0 for d in deltas)) and len(deltas) == 3
            passes = (abs(d_m) > thresh) and same_sign

            heldout_summary[r] = {
                "reader_pick_heldout_rate_mean": round(h_m, 2),
                "reader_pick_heldout_rate_sd": round(h_sd, 2),
                "model_pick_rate_mean": round(m_m, 2),
                "model_pick_rate_sd": round(m_sd, 2),
                "delta_mean": round(d_m, 2),
                "delta_sd": round(d_sd, 2),
                "threshold_2x_max_sd": round(thresh, 2),
                "same_sign_all_seeds": same_sign,
                "passed": passes,
                "verdict": "PASS" if passes else "FAIL",
            }
        summary["heldout_rule_summary"] = heldout_summary
        all_model_results[arm]["summary"] = summary

    # 6. Cross-Model Comparison: RP vs BPE
    bpe_summary = all_model_results["bpe8k_flat_v2_10m"]["summary"]
    rp_summary = all_model_results["rp_flat_v2_10m"]["summary"]

    # Teacher-forced BPC gap on shared human text
    bpe_h_bpc = bpe_summary["teacher_forced_human_bpc"]["mean"]
    rp_h_bpc = rp_summary["teacher_forced_human_bpc"]["mean"]
    diff_h_bpc = round(rp_h_bpc - bpe_h_bpc, 4)

    # Residual violations gap
    bpe_res_viol = bpe_summary["reader_pick_full"]["violations_per_1000_words"]["mean"]
    rp_res_viol = rp_summary["reader_pick_full"]["violations_per_1000_words"]["mean"]
    diff_res_viol = round(rp_res_viol - bpe_res_viol, 2)
    max_viol_sd = max(bpe_summary["reader_pick_full"]["violations_per_1000_words"]["sd"], rp_summary["reader_pick_full"]["violations_per_1000_words"]["sd"])
    pass_res_viol = (abs(diff_res_viol) > 2.0 * max_viol_sd)

    # Clause completion share gap
    bpe_clause = bpe_summary["reader_pick_full"]["clause_completion_share_pct"]["mean"]
    rp_clause = rp_summary["reader_pick_full"]["clause_completion_share_pct"]["mean"]
    diff_clause = round(rp_clause - bpe_clause, 2)
    max_clause_sd = max(bpe_summary["reader_pick_full"]["clause_completion_share_pct"]["sd"], rp_summary["reader_pick_full"]["clause_completion_share_pct"]["sd"])
    pass_clause = (abs(diff_clause) > 2.0 * max_clause_sd)

    rp_vs_bpe = {
        "teacher_forced_human_bpc": {
            "bpe_mean": bpe_h_bpc,
            "rp_mean": rp_h_bpc,
            "diff_rp_minus_bpe": diff_h_bpc,
            "note": "Teacher-forced cross-model comparison on shared human text.",
        },
        "residual_violations": {
            "bpe_mean": bpe_res_viol,
            "rp_mean": rp_res_viol,
            "diff_rp_minus_bpe": diff_res_viol,
            "threshold_2x_max_sd": round(2.0 * max_viol_sd, 2),
            "passed": pass_res_viol,
            "verdict": "PASS" if pass_res_viol else "FAIL",
        },
        "clause_completion_share": {
            "bpe_mean": bpe_clause,
            "rp_mean": rp_clause,
            "diff_rp_minus_bpe": diff_clause,
            "threshold_2x_max_sd": round(2.0 * max_clause_sd, 2),
            "passed": pass_clause,
            "verdict": "PASS" if pass_clause else "FAIL",
        },
    }

    t_wall = time.time() - t_start
    peak_ram = get_peak_ram_mb()

    # Final Output Object
    output_obj = {
        "task": "23R",
        "description": "Writing v2 re-run with length control, held-out rule leave-one-out tests, and real complete frame parsing.",
        "wall_clock_runtime_s": round(t_wall, 2),
        "peak_ram_mb": round(peak_ram, 1),
        "memory_ceiling_mb": 3500.0,
        "n_prompts": n_prompts,
        "hard_rules": HARD_RULES,
        "human_baseline": human_summary,
        "models": all_model_results,
        "rp_vs_bpe_comparison": rp_vs_bpe,
    }

    with open(RESULTS_JSON_V2, "w", encoding="utf-8") as f:
        json.dump(output_obj, f, indent=2, ensure_ascii=False)
    logger.info("Saved results JSON to %s", RESULTS_JSON_V2)

    # 7. Serialize Candidate Dataset
    logger.info("Serializing %d candidate records to %s...", len(all_candidate_records), CANDIDATES_GZ)
    with gzip.open(CANDIDATES_GZ, "wt", encoding="utf-8") as f:
        for rec in all_candidate_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    cand_size_mb = CANDIDATES_GZ.stat().st_size / (1024.0 * 1024.0)
    logger.info("Serialized candidates file size: %.2f MB", cand_size_mb)

    logger.info("Suite complete in %.2f s. Peak RAM: %.1f MB.", t_wall, peak_ram)


def main():
    parser = argparse.ArgumentParser(description="Task 23R Step 2: Writing v2 Re-Run")
    parser.add_argument("--n-prompts", type=int, default=1000, help="Number of dev prompts (default 1000)")
    args = parser.parse_args()
    run_suite(args)


if __name__ == "__main__":
    main()

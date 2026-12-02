"""
Evaluation Suite for Task 13 Step W5: The Reader as a Judge of Language Model Writing.

Evaluates Task 11 language model checkpoints:
  1. bpe8k_flat_v2 (seeds 101, 102, 103)
  2. rp_flat_v2 (seeds 101, 102, 103)
  3. rp_flat_state_aux (seeds 101, 102, 103)
  4. Human continuation ceiling (from dev_wiki_200k_v2.txt)

Protocol:
  - 1,000 prompts (first 10 words of dev sentences)
  - Generate continuations up to the next full stop ('.' or '؟' or max 25 tokens)
  - Nucleus sampling: p = 0.9, fixed seed per prompt
  - Reader evaluation:
    1. Complete Frame Parse Share: % of generated continuations parsing to a valid ClauseFrame
    2. Hard Rule Violations (per 1,000 words):
       - jar + verb
       - naat agreement mismatch (al / gender)
       - idafa with al on first term
       - lam / lan + non-imperfect verb
    3. Real Words Share: % of generated words seen in training vocabulary or analyzable by CAMeL
  - Statistical Test: Does root+pattern beat BPE under pre-registered rule
    (difference > 2 sd, same sign across all 3 seeds)?
  - Results saved to results/generate/judge_lm_dev_eval.json.
  - Report: reports/2026-11-20_13-W5.md.
"""

from __future__ import annotations

import json
import logging
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.model import GPTDecoder, LMConfig
from lm.train import load_tokenizer_and_encode_fn
from structure.analyze import get_disambiguator, tokenize_sentence
from structure.causal_state import compute_causal_states
from structure.frame import ClauseFrame
from structure.parse_frames import SentenceParser

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_judge_lm")

DEV_TEXT = PROJECT_DIR / "data" / "splits" / "dev_wiki_200k_v2.txt"
TRAIN_TEXT = PROJECT_DIR / "data" / "splits" / "train_wiki_5m_v2.txt"
RESULTS_JSON = PROJECT_DIR / "results" / "generate" / "judge_lm_dev_eval.json"
CHECKPOINTS_DIR = PROJECT_DIR / "results" / "checkpoints" / "b2"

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
# Data Preparation
# ---------------------------------------------------------------------------

def load_prompts_and_human(dev_path: Path, n_prompts: int = 1000) -> Tuple[List[str], List[str]]:
    """Extract 1,000 prompts (first 10 words) and human continuations (up to full stop)."""
    with open(dev_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    prompts: List[str] = []
    human_conts: List[str] = []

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
            prompts.append(" ".join(p_words))
            human_conts.append(" ".join(c_words))
            if len(prompts) >= n_prompts:
                break

    return prompts, human_conts


def load_train_vocabulary(train_path: Path) -> Set[str]:
    """Load set of unique seen words from training split."""
    logger.info("Loading training vocabulary from %s...", train_path)
    with open(train_path, "r", encoding="utf-8") as f:
        words = set(f.read().split())
    logger.info("Loaded %d unique seen training words.", len(words))
    return words


# ---------------------------------------------------------------------------
# Batched Continuation Generation
# ---------------------------------------------------------------------------

def generate_continuations_batched(
    model: GPTDecoder,
    prompts: List[str],
    tokenizer_type: str,
    tok_obj: Any,
    encode_fn: Any,
    device: torch.device,
    p_nucleus: float = 0.9,
    max_new_tokens: int = 25,
    seed_base: int = 42,
    batch_size: int = 32,
    use_state: bool = False,
) -> List[str]:
    """Generate continuations for all prompts in batches using nucleus sampling."""
    model.eval()
    is_rp = (tokenizer_type == "rp")
    word_sep_id = tok_obj.token_to_id.get("[WORD_SEP]", 2) if is_rp else None
    pad_id = 0

    all_decoded_continuations: List[str] = []
    n_prompts = len(prompts)

    for b_start in range(0, n_prompts, batch_size):
        b_prompts = prompts[b_start : b_start + batch_size]
        b_size = len(b_prompts)

        # Encode prompts
        encoded_prompts: List[List[int]] = []
        encoded_states: List[List[int]] = []
        encoded_tools: List[List[int]] = []

        for p_idx, p_text in enumerate(b_prompts):
            words = p_text.split()
            if is_rp:
                if use_state:
                    states = compute_causal_states(words)
                    t_ids, s_ids, tl_ids = [], [], []
                    for i, w in enumerate(words):
                        s_id, t_id = states[i]
                        if i > 0:
                            t_ids.append(word_sep_id)
                            s_ids.append(s_id)
                            tl_ids.append(t_id)
                        for tid in tok_obj.encode(w):
                            t_ids.append(tid)
                            s_ids.append(s_id)
                            tl_ids.append(t_id)
                    encoded_prompts.append(t_ids)
                    encoded_states.append(s_ids)
                    encoded_tools.append(tl_ids)
                else:
                    t_ids = []
                    for i, w in enumerate(words):
                        if i > 0:
                            t_ids.append(word_sep_id)
                        t_ids.extend(tok_obj.encode(w))
                    encoded_prompts.append(t_ids)
            else:
                encoded_prompts.append(encode_fn(p_text))

        # Pad to max length in this batch (left-pad)
        max_p_len = max(len(ep) for ep in encoded_prompts)
        padded_ids = []
        padded_states = []
        padded_tools = []

        for p_idx in range(b_size):
            pad_len = max_p_len - len(encoded_prompts[p_idx])
            padded_ids.append([pad_id] * pad_len + encoded_prompts[p_idx])
            if use_state and is_rp:
                padded_states.append([0] * pad_len + encoded_states[p_idx])
                padded_tools.append([0] * pad_len + encoded_tools[p_idx])

        curr_ids = torch.tensor(padded_ids, dtype=torch.long, device=device)
        curr_states = torch.tensor(padded_states, dtype=torch.long, device=device) if use_state and is_rp else None
        curr_tools = torch.tensor(padded_tools, dtype=torch.long, device=device) if use_state and is_rp else None

        generated_ids: List[List[int]] = [[] for _ in range(b_size)]
        finished: List[bool] = [False] * b_size
        stop_ids = {6737, 6743} if is_rp else {17, 152, 257}  # '.', '؟'

        torch.manual_seed(seed_base + b_start)

        with torch.no_grad():
            for step in range(max_new_tokens):
                if all(finished):
                    break

                if use_state and is_rp and curr_states is not None and curr_tools is not None:
                    logits, _ = model(curr_ids, state_ids=curr_states, tool_ids=curr_tools)
                else:
                    logits, _ = model(curr_ids)

                next_logits = logits[:, -1, :]
                probs = torch.softmax(next_logits, dim=-1)

                # Nucleus sampling p=0.9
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

                next_tok = torch.multinomial(probs, num_samples=1)  # (b_size, 1)

                for b in range(b_size):
                    if not finished[b]:
                        tok_val = next_tok[b].item()
                        generated_ids[b].append(tok_val)
                        if tok_val in stop_ids:
                            finished[b] = True

                curr_ids = torch.cat([curr_ids, next_tok], dim=1)
                if use_state and is_rp and curr_states is not None and curr_tools is not None:
                    last_s = curr_states[:, -1:]
                    last_t = curr_tools[:, -1:]
                    curr_states = torch.cat([curr_states, last_s], dim=1)
                    curr_tools = torch.cat([curr_tools, last_t], dim=1)

        # Decode batch continuations
        for b in range(b_size):
            if is_rp:
                raw_decoded = tok_obj.decode(generated_ids[b])
            else:
                raw_decoded = tok_obj.decode(generated_ids[b])

            clean = raw_decoded.strip()
            # Truncate at full stop if present
            if "." in clean:
                clean = clean.split(".")[0].strip() + " ."
            elif "؟" in clean:
                clean = clean.split("؟")[0].strip() + " ؟"
            all_decoded_continuations.append(clean)

    return all_decoded_continuations


# ---------------------------------------------------------------------------
# Grammatical Evaluation (The Reader as Judge)
# ---------------------------------------------------------------------------

PREPOSITIONS = {"في", "من", "على", "إلى", "عن", "مع", "حتى", "ب", "ل", "ك"}


def check_hard_violations(words: List[str], disambiguator: Any) -> int:
    """
    Counts violations of hard grammatical rules:
      1. حرف جر + verb (e.g. في يذهب)
      2. naat disagreement (ال-noun followed by non-ال adjective without predicate context)
      3. idafa with ال on first word
      4. لم / لن + non-imperfect verb (e.g. لم كتب or لم طالب)
    """
    if len(words) < 2:
        return 0

    clean_words = [w.strip() for w in words if w.strip() and w not in (".", "،", "؛", "!", "؟")]
    if len(clean_words) < 2:
        return 0

    try:
        analyses = disambiguator.disambiguate(clean_words)
    except Exception:
        return 0

    violations = 0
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
                violations += 1

        # 2. لم / لن + non-imperfect verb
        if w1 in ("لم", "لن"):
            if pos2 != "verb" or asp2 != "i":
                violations += 1

        # 3. Attributive Naat Definiteness / Gender Disagreement
        has_al_1 = (prc0_1 == "Al_det" or w1.startswith("ال"))
        has_al_2 = (prc0_2 == "Al_det" or w2.startswith("ال"))
        if pos1 == "noun" and pos2 == "adj":
            if has_al_1 and not has_al_2:
                if not any(w2.endswith(t) for t in ("ٌ", "ً", "ٍ")):
                    violations += 1
            if gen1 in ("m", "f") and gen2 in ("m", "f") and gen1 != gen2:
                violations += 1

        # 4. Idafa with Al on first term
        if has_al_1 and pos1 == "noun" and pos2 == "noun" and not has_al_2:
            if not any(w2.startswith(p) for p in ("و", "ف")):
                violations += 1

    return violations


def evaluate_continuations_set(
    continuations: List[str],
    parser: SentenceParser,
    disambiguator: Any,
    seen_train_words: Set[str],
) -> Dict[str, float]:
    """
    Evaluates a set of 1,000 continuations across the 3 core metrics:
      - complete_frame_share_pct
      - hard_violations_per_1000_words
      - real_words_share_pct
    """
    total_conts = len(continuations)
    complete_frames = 0
    total_words = 0
    total_real_words = 0
    total_hard_violations = 0

    for cont in continuations:
        if not cont or not cont.strip():
            continue

        words = cont.split()
        clean_words = [w for w in words if w not in (".", "،", "؛", "!", "؟")]
        n_words = len(clean_words)
        total_words += n_words

        # 1. Real Words Share
        for w in clean_words:
            if w in seen_train_words:
                total_real_words += 1
            else:
                try:
                    res = disambiguator.disambiguate([w])
                    if res and res[0].analyses:
                        total_real_words += 1
                except Exception:
                    pass

        # 2. Hard Violations
        v_count = check_hard_violations(clean_words, disambiguator)
        total_hard_violations += v_count

        # 3. Complete Frame Parse Share
        try:
            frames = parser.parse_sentence(cont, is_ud=False)
            has_role = any(w.role not in ("other", None, "") for cl in frames for w in cl.words)
            if has_role:
                complete_frames += 1
        except Exception:
            pass

    complete_frame_share = round((complete_frames / max(1, total_conts)) * 100.0, 2)
    real_words_share = round((total_real_words / max(1, total_words)) * 100.0, 2)
    violations_per_1000 = round((total_hard_violations / max(1, total_words)) * 1000.0, 2)

    return {
        "total_continuations": total_conts,
        "total_words": total_words,
        "complete_frame_share_pct": complete_frame_share,
        "complete_frame_count": complete_frames,
        "hard_violations_count": total_hard_violations,
        "hard_violations_per_1000_words": violations_per_1000,
        "real_words_share_pct": real_words_share,
        "real_words_count": total_real_words,
    }


# ---------------------------------------------------------------------------
# Main Evaluation Suite
# ---------------------------------------------------------------------------

def run_w5_suite() -> Dict[str, Any]:
    """Execute complete W5 evaluation across 9 checkpoints and human baseline."""
    logger.info("Starting Task 13 Step W5: Reader as Judge of LM Continuations...")
    start_time = time.time()
    device = torch.device("cpu")

    # Load resources
    prompts, human_conts = load_prompts_and_human(DEV_TEXT, n_prompts=1000)
    logger.info("Loaded %d prompts and human continuations.", len(prompts))

    seen_train_words = load_train_vocabulary(TRAIN_TEXT)
    disambiguator = get_disambiguator()
    parser = SentenceParser()

    # 1. Evaluate Human Continuations Ceiling
    logger.info("Scoring Human Continuations Ceiling...")
    human_metrics = evaluate_continuations_set(
        human_conts, parser, disambiguator, seen_train_words
    )
    logger.info("Human Baseline: Complete Frames: %.2f%% | Violations/1k: %.2f | Real Words: %.2f%%",
                human_metrics["complete_frame_share_pct"],
                human_metrics["hard_violations_per_1000_words"],
                human_metrics["real_words_share_pct"])

    # 2. Models to evaluate
    arms = ["bpe8k_flat_v2", "rp_flat_v2", "rp_flat_state_aux"]
    seeds = [101, 102, 103]

    model_results: Dict[str, Dict[str, Any]] = {}

    for arm in arms:
        model_results[arm] = {"seeds": {}, "summary": {}}
        is_rp = arm.startswith("rp")
        use_state = "state" in arm
        use_aux = "aux" in arm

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
            use_state=use_state,
            use_aux=use_aux,
        )

        for seed in seeds:
            ckpt_dir = CHECKPOINTS_DIR / f"{arm}_s{seed}"
            ckpt_path = ckpt_dir / "checkpoint_latest.pt"
            logger.info("Loading model %s seed %d from %s...", arm, seed, ckpt_path)

            model = GPTDecoder(lm_cfg).to(device)
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
            model.eval()

            # Generate 1,000 continuations with batched inference
            logger.info("Generating 1,000 continuations for %s_s%d...", arm, seed)
            gen_start = time.time()
            conts = generate_continuations_batched(
                model=model,
                prompts=prompts,
                tokenizer_type=tok_type,
                tok_obj=tok_obj,
                encode_fn=encode_fn,
                device=device,
                p_nucleus=0.9,
                max_new_tokens=25,
                seed_base=seed,
                batch_size=32,
                use_state=use_state,
            )
            gen_elapsed = time.time() - gen_start
            logger.info("Generated 1,000 continuations in %.2f s (%.1f ms/cont).",
                        gen_elapsed, (gen_elapsed / 1000.0) * 1000.0)

            # Score with reader
            metrics = evaluate_continuations_set(conts, parser, disambiguator, seen_train_words)
            metrics["generation_time_sec"] = round(gen_elapsed, 2)
            model_results[arm]["seeds"][str(seed)] = metrics
            logger.info("%s_s%d: Complete Frames: %.2f%% | Violations/1k: %.2f | Real Words: %.2f%%",
                        arm, seed, metrics["complete_frame_share_pct"],
                        metrics["hard_violations_per_1000_words"],
                        metrics["real_words_share_pct"])

        # Compute mean ± sd across seeds
        seed_data = [model_results[arm]["seeds"][str(s)] for s in seeds]
        cf_vals = [d["complete_frame_share_pct"] for d in seed_data]
        v_vals = [d["hard_violations_per_1000_words"] for d in seed_data]
        rw_vals = [d["real_words_share_pct"] for d in seed_data]

        model_results[arm]["summary"] = {
            "complete_frame_share_mean": round(float(torch.tensor(cf_vals).mean()), 2),
            "complete_frame_share_sd": round(float(torch.tensor(cf_vals).std()), 2),
            "hard_violations_per_1000_mean": round(float(torch.tensor(v_vals).mean()), 2),
            "hard_violations_per_1000_sd": round(float(torch.tensor(v_vals).std()), 2),
            "real_words_share_mean": round(float(torch.tensor(rw_vals).mean()), 2),
            "real_words_share_sd": round(float(torch.tensor(rw_vals).std()), 2),
        }

    # 3. Pre-registered Rule Evaluation:
    # Does RP write more grammatically than BPE under rule: diff > 2 sd, same sign on every seed?
    bpe_v = [model_results["bpe8k_flat_v2"]["seeds"][str(s)]["hard_violations_per_1000_words"] for s in seeds]
    rp_v = [model_results["rp_flat_v2"]["seeds"][str(s)]["hard_violations_per_1000_words"] for s in seeds]
    rp_sa_v = [model_results["rp_flat_state_aux"]["seeds"][str(s)]["hard_violations_per_1000_words"] for s in seeds]

    bpe_cf = [model_results["bpe8k_flat_v2"]["seeds"][str(s)]["complete_frame_share_pct"] for s in seeds]
    rp_cf = [model_results["rp_flat_v2"]["seeds"][str(s)]["complete_frame_share_pct"] for s in seeds]
    rp_sa_cf = [model_results["rp_flat_state_aux"]["seeds"][str(s)]["complete_frame_share_pct"] for s in seeds]

    # For violations (lower is better: diff = bpe - rp > 0)
    diff_v_rp = [b - r for b, r in zip(bpe_v, rp_v)]
    same_sign_v_rp = all(d > 0 for d in diff_v_rp) or all(d < 0 for d in diff_v_rp)
    mean_diff_v_rp = float(torch.tensor(diff_v_rp).mean())
    sd_diff_v_rp = float(torch.tensor(diff_v_rp).std()) if len(diff_v_rp) > 1 else 0.0

    # For complete frames (higher is better: diff = rp - bpe > 0)
    diff_cf_rp = [r - b for b, r in zip(bpe_cf, rp_cf)]
    same_sign_cf_rp = all(d > 0 for d in diff_cf_rp) or all(d < 0 for d in diff_cf_rp)
    mean_diff_cf_rp = float(torch.tensor(diff_cf_rp).mean())
    sd_diff_cf_rp = float(torch.tensor(diff_cf_rp).std()) if len(diff_cf_rp) > 1 else 0.0

    preregistered_verdict = {
        "hard_violations_reduction": {
            "bpe_means": bpe_v,
            "rp_means": rp_v,
            "seed_differences_bpe_minus_rp": diff_v_rp,
            "mean_difference": round(mean_diff_v_rp, 2),
            "sd_difference": round(sd_diff_v_rp, 2),
            "diff_greater_than_2_sd": abs(mean_diff_v_rp) > (2.0 * sd_diff_v_rp) if sd_diff_v_rp > 0 else False,
            "same_sign_every_seed": same_sign_v_rp,
            "rule_passed": (mean_diff_v_rp > 0) and same_sign_v_rp and (mean_diff_v_rp > 2.0 * sd_diff_v_rp),
        },
        "complete_frame_share_lift": {
            "bpe_means": bpe_cf,
            "rp_means": rp_cf,
            "seed_differences_rp_minus_bpe": diff_cf_rp,
            "mean_difference": round(mean_diff_cf_rp, 2),
            "sd_difference": round(sd_diff_cf_rp, 2),
            "diff_greater_than_2_sd": abs(mean_diff_cf_rp) > (2.0 * sd_diff_cf_rp) if sd_diff_cf_rp > 0 else False,
            "same_sign_every_seed": same_sign_cf_rp,
            "rule_passed": (mean_diff_cf_rp > 0) and same_sign_cf_rp and (mean_diff_cf_rp > 2.0 * sd_diff_cf_rp),
        },
    }

    total_elapsed = time.time() - start_time
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    results_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "task": "Task 13 Step W5: The reader as a judge of what the language models write",
        "git_commit_hash": get_git_commit_hash(),
        "human_baseline_ceiling": human_metrics,
        "models": model_results,
        "preregistered_rule_verdict": preregistered_verdict,
        "resources": {
            "elapsed_sec": round(total_elapsed, 2),
            "peak_rss_mb": round(peak_rss_mb, 2),
            "memory_ceiling_mb": 3500.0,
            "compliant": peak_rss_mb < 3500.0,
        },
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2, ensure_ascii=False)
    logger.info("Results saved to %s", RESULTS_JSON)

    return results_data


if __name__ == "__main__":
    run_w5_suite()

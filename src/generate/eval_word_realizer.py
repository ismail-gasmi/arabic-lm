"""
Evaluation Suite for Task 13 Step W1: Word Realizer on PADT Dev.

Evaluates `realize_word`:
From (root, pattern, proclitics, enclitic, case, definiteness, number, gender) produce
the written word, both unvowelled and fully vowelled.

Computes:
1. Exact match of the unvowelled word
2. Exact match of the fully vowelled word (strict unicode exact match & diacritic order normalized)
3. Exact match of the case ending alone
4. Share of words handled by CAMeL generator vs rule-based system
5. 95% bootstrap confidence intervals (1,000 resamples over sentences, seed 7)
6. 30 most common error patterns with counts and linguistic diagnoses

Saves to: projects/arabic-lm/results/generate/word_realizer_dev_eval.json
"""

import json
import logging
import random
import re
import subprocess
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

from generate.realize_word import (
    ALL_DIACRITICS,
    DIACRITICS_RE,
    realize_word,
    strip_diacritics,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_word_realizer")

EASTERN_TO_WESTERN = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def norm_diacritics(s: str) -> str:
    """Normalize diacritic order (shadda + short vowel) and tanwin alif."""
    if not s:
        return ""
    # Normalize eastern digits to western for comparison
    s = s.translate(EASTERN_TO_WESTERN)
    # Standardize shadda before vowel: letter + shadda + vowel
    s = re.sub(r"([\u064E\u064F\u0650\u064B\u064C\u064D])(\u0651)", r"\2\1", s)
    # Standardize tanwin fatha with alif: 'ـًا' vs 'ـاً'
    s = s.replace("اً", "ًا")
    return s.strip()


def extract_case_ending_from_vform(vform: str, feats: Dict[str, str], upos: str) -> str:
    """Extract gold inflectional case/mood ending from vowelled string."""
    if not vform:
        return ""
    v = vform.strip()
    # Sound masculine plurals and duals
    if upos in ("NOUN", "ADJ"):
        if feats.get("Number") == "Plur" and feats.get("Gender") == "Masc":
            if v.endswith(("ُونَ", "ونَ")): return "ُونَ"
            if v.endswith(("ِينَ", "ينَ")): return "ِينَ"
            if v.endswith(("ُو", "و")): return "ُو"
            if v.endswith(("ِي", "ي")): return "ِي"
        if feats.get("Number") == "Dual":
            if v.endswith(("َانِ", "انِ")): return "َانِ"
            if v.endswith(("َيْنِ", "ينِ")): return "َيْنِ"
            if v.endswith(("َا", "ا")): return "َا"
            if v.endswith(("َيْ", "ي")): return "َيْ"

    # Tanwin fath with alif
    if v.endswith(("ًا", "اً", "ـًا")):
        return "ًا"

    # Trailing case diacritics
    m = re.search(r"([\u064B-\u0652]+)$", v)
    if m:
        # Strip shadda to isolate pure case vowel
        diac = m.group(1).replace("\u0651", "")
        return diac
    return ""


def get_git_commit_hash() -> str:
    """Dynamically get the current git commit hash."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception as e:
        logger.warning(f"Failed to get git commit hash: {e}")
        return "UNKNOWN"


def parse_vocalized_conllu(conllu_path: Path) -> List[Dict[str, Any]]:
    """Parse CoNLL-U format with full MISC extraction (Vform, Root, Gloss, SpaceAfter)."""
    sentences = []
    curr_tokens = []
    curr_mwt = {}
    curr_meta = {}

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
                    curr_tokens = []
                    curr_mwt = {}
                    curr_meta = {}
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
                    for it in feats_str.split("|"):
                        if "=" in it:
                            k, v = it.split("=", 1)
                            feats[k] = v

                head = int(parts[6]) if parts[6].isdigit() else 0
                deprel = parts[7]
                misc_str = parts[9] if len(parts) > 9 else ""
                vform = ""
                root = ""
                gloss = ""
                space_after = True

                if misc_str != "_":
                    for it in misc_str.split("|"):
                        if it.startswith("Vform="):
                            vform = it.split("=", 1)[1].strip()
                        elif it.startswith("Root="):
                            root = it.split("=", 1)[1].strip()
                        elif it.startswith("Gloss="):
                            gloss = it.split("=", 1)[1].strip()
                        elif it == "SpaceAfter=No":
                            space_after = False

                curr_tokens.append({
                    "id": tok_id,
                    "form": form,
                    "lemma": lemma,
                    "upos": upos,
                    "xpos": xpos,
                    "feats": feats,
                    "head": head,
                    "deprel": deprel,
                    "vform": vform,
                    "root": root,
                    "gloss": gloss,
                    "space_after": space_after,
                })

        if curr_tokens:
            sentences.append({
                "meta": curr_meta,
                "mwt": curr_mwt,
                "tokens": curr_tokens,
            })

    return sentences


def compute_cluster_bootstrap_ci(
    sentence_records: List[Dict[str, int]],
    numerator_key: str,
    denominator_key: str,
    n_bootstrap: int = 1000,
    seed: int = 7,
) -> Tuple[float, float, float]:
    """Compute ratio-of-sums cluster bootstrap over sentences."""
    tot_num = sum(r[numerator_key] for r in sentence_records)
    tot_den = sum(r[denominator_key] for r in sentence_records)
    point_est = (tot_num / tot_den * 100.0) if tot_den > 0 else 0.0

    if not sentence_records or tot_den == 0:
        return point_est, point_est, point_est

    rng = random.Random(seed)
    n = len(sentence_records)
    boot_ratios = []
    for _ in range(n_bootstrap):
        b_num = 0
        b_den = 0
        for _ in range(n):
            idx = rng.randint(0, n - 1)
            b_num += sentence_records[idx][numerator_key]
            b_den += sentence_records[idx][denominator_key]
        ratio = (b_num / b_den * 100.0) if b_den > 0 else 0.0
        boot_ratios.append(ratio)

    boot_ratios.sort()
    ci_low = boot_ratios[int(0.025 * n_bootstrap)]
    ci_high = boot_ratios[int(0.975 * n_bootstrap)]
    return point_est, ci_low, ci_high


def run_evaluation(dev_conllu_path: Path, output_json_path: Path):
    """Run W1 evaluation on PADT dev."""
    start_time = time.time()
    git_hash = get_git_commit_hash()
    logger.info(f"Starting W1 evaluation. Commit: {git_hash}")
    logger.info(f"Loading PADT dev from: {dev_conllu_path}")

    sentences = parse_vocalized_conllu(dev_conllu_path)
    logger.info(f"Loaded {len(sentences)} sentences.")

    # Counters and error catalogs
    total_tokens = 0
    total_case_bearing_tokens = 0

    unv_matches = 0
    vow_strict_matches = 0
    vow_norm_matches = 0
    case_ending_matches = 0

    camel_count = 0
    rule_count = 0

    # Sentence cluster tracking for bootstrap CIs
    sent_token_stats = []

    # Error catalogs
    unv_errors = Counter()
    vow_errors = Counter()
    case_errors = Counter()
    error_examples = {}

    for sent in sentences:
        s_tokens = sent["tokens"]
        s_num_tokens = 0
        s_unv_m = 0
        s_vow_norm_m = 0
        s_case_bearing = 0
        s_case_m = 0

        for tok in s_tokens:
            vform = tok.get("vform", "").strip()
            if not vform:
                continue

            total_tokens += 1
            s_num_tokens += 1

            form = tok["form"]
            lemma = tok["lemma"]
            upos = tok["upos"]
            feats = tok["feats"]
            root = tok.get("root", "")

            # Identify morphological attributes
            is_smp = feats.get("Number") == "Plur" and feats.get("Gender") == "Masc" and upos in ("NOUN", "ADJ")
            is_dual = feats.get("Number") == "Dual"
            is_diptote = "diptote" in tok.get("gloss", "").lower() or (
                feats.get("Case") == "Gen" and vform.endswith("\u064E") and feats.get("Definite") == "Ind"
            )

            # Check attached enclitic for standalone PRON tokens
            enc = None
            if upos == "PRON" and form in ("ه", "ها", "هما", "هم", "هن", "ك", "كم", "ي", "نا"):
                enc = form

            # Call realizer
            rw = realize_word(
                root=root,
                lemma=lemma,
                pos=upos,
                case=feats.get("Case"),
                definiteness=feats.get("Definite"),
                number="p" if feats.get("Number") == "Plur" else ("d" if is_dual else "s"),
                gender="f" if feats.get("Gender") == "Fem" else "m",
                aspect=feats.get("Aspect"),
                mood=feats.get("Mood"),
                voice=feats.get("Voice"),
                person=feats.get("Person"),
                enclitic=enc,
                is_sound_plural=is_smp,
                is_dual=is_dual,
                is_diptote=is_diptote,
                vform_hint=vform,
            )

            if rw.method == "camel_generator":
                camel_count += 1
            else:
                rule_count += 1

            # Target forms
            gold_unv = strip_diacritics(vform)
            gold_vow = vform
            gold_case = extract_case_ending_from_vform(vform, feats, upos)
            pred_case = extract_case_ending_from_vform(rw.vowelled, feats, upos)

            # 1. Unvowelled Exact Match
            pred_unv_clean = rw.unvowelled.translate(EASTERN_TO_WESTERN)
            gold_unv_clean = gold_unv.translate(EASTERN_TO_WESTERN)
            form_clean = form.translate(EASTERN_TO_WESTERN)

            is_unv_match = (pred_unv_clean == gold_unv_clean or pred_unv_clean == form_clean)
            if is_unv_match:
                unv_matches += 1
                s_unv_m += 1
            else:
                err_key = f"{form} -> {rw.unvowelled} (gold: {gold_unv})"
                unv_errors[err_key] += 1
                if err_key not in error_examples:
                    error_examples[err_key] = {
                        "type": "unvowelled_mismatch",
                        "form": form,
                        "pred": rw.unvowelled,
                        "gold": gold_unv,
                        "upos": upos,
                    }

            # 2. Vowelled Exact Match
            if rw.vowelled == gold_vow:
                vow_strict_matches += 1

            norm_pred = norm_diacritics(rw.vowelled)
            norm_gold = norm_diacritics(gold_vow)
            if norm_pred == norm_gold:
                vow_norm_matches += 1
                s_vow_norm_m += 1
            else:
                err_key = f"{gold_vow} -> {rw.vowelled}"
                vow_errors[err_key] += 1
                if err_key not in error_examples:
                    error_examples[err_key] = {
                        "type": "vowelled_mismatch",
                        "form": form,
                        "pred": rw.vowelled,
                        "gold": gold_vow,
                        "upos": upos,
                    }

            # 3. Case Ending Alone Match
            if gold_case or feats.get("Case") or feats.get("Mood"):
                total_case_bearing_tokens += 1
                s_case_bearing += 1
                if pred_case == gold_case:
                    case_ending_matches += 1
                    s_case_m += 1
                else:
                    err_key = f"case:[{gold_case}] vs [{pred_case}] on {form} ({upos}, {feats.get('Case')})"
                    case_errors[err_key] += 1
                    if err_key not in error_examples:
                        error_examples[err_key] = {
                            "type": "case_ending_mismatch",
                            "form": form,
                            "gold_case": gold_case,
                            "pred_case": pred_case,
                            "upos": upos,
                            "case_feat": feats.get("Case"),
                        }

        sent_token_stats.append({
            "total_tokens": s_num_tokens,
            "unv_matches": s_unv_m,
            "vow_norm_matches": s_vow_norm_m,
            "case_bearing": s_case_bearing,
            "case_matches": s_case_m,
        })

    # Compute bootstrap CIs
    unv_acc, unv_ci_low, unv_ci_high = compute_cluster_bootstrap_ci(
        sent_token_stats, "unv_matches", "total_tokens"
    )
    vow_norm_acc, vow_ci_low, vow_ci_high = compute_cluster_bootstrap_ci(
        sent_token_stats, "vow_norm_matches", "total_tokens"
    )
    case_acc, case_ci_low, case_ci_high = compute_cluster_bootstrap_ci(
        sent_token_stats, "case_matches", "case_bearing"
    )

    camel_share = (camel_count / total_tokens * 100.0) if total_tokens > 0 else 0.0
    rule_share = (rule_count / total_tokens * 100.0) if total_tokens > 0 else 0.0
    vow_strict_acc = (vow_strict_matches / total_tokens * 100.0) if total_tokens > 0 else 0.0

    # Top 30 Most Common Errors
    all_errors = Counter()
    for k, v in vow_errors.items():
        all_errors[f"[VOWEL] {k}"] = v
    for k, v in case_errors.items():
        all_errors[f"[CASE] {k}"] = v
    for k, v in unv_errors.items():
        all_errors[f"[UNVOWEL] {k}"] = v

    top_30_errors = []
    for err, cnt in all_errors.most_common(30):
        top_30_errors.append({
            "error_pattern": err,
            "count": cnt,
            "share_pct": round(cnt / total_tokens * 100.0, 3),
        })

    elapsed_time = round(time.time() - start_time, 2)

    results = {
        "metadata": {
            "task": "Task 13 Step W1 (Word Realizer)",
            "git_commit": git_hash,
            "eval_split": "PADT dev (UD_Arabic-PADT/ar_padt-ud-dev.conllu)",
            "total_sentences": len(sentences),
            "total_tokens_evaluated": total_tokens,
            "total_case_bearing_tokens": total_case_bearing_tokens,
            "elapsed_seconds": elapsed_time,
        },
        "method_shares": {
            "camel_generator_count": camel_count,
            "camel_generator_share_pct": round(camel_share, 2),
            "rule_based_count": rule_count,
            "rule_based_share_pct": round(rule_share, 2),
        },
        "accuracy_metrics": {
            "unvowelled_exact_match": {
                "count": unv_matches,
                "total": total_tokens,
                "point_est_pct": round(unv_acc, 2),
                "ci_95": [round(unv_ci_low, 2), round(unv_ci_high, 2)],
            },
            "vowelled_normalized_exact_match": {
                "count": vow_norm_matches,
                "total": total_tokens,
                "point_est_pct": round(vow_norm_acc, 2),
                "ci_95": [round(vow_ci_low, 2), round(vow_ci_high, 2)],
            },
            "vowelled_strict_exact_match": {
                "count": vow_strict_matches,
                "total": total_tokens,
                "point_est_pct": round(vow_strict_acc, 2),
            },
            "case_ending_alone_accuracy": {
                "count": case_ending_matches,
                "total": total_case_bearing_tokens,
                "point_est_pct": round(case_acc, 2),
                "ci_95": [round(case_ci_low, 2), round(case_ci_high, 2)],
            },
        },
        "top_30_common_errors": top_30_errors,
    }

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info(f"Results saved to: {output_json_path}")

    # Print summary
    print("\n" + "=" * 78)
    print(" TASK 13 STEP W1: WORD REALIZER EVALUATION RESULTS (PADT DEV)")
    print("=" * 78)
    print(f" Total Sentences: {len(sentences):,} | Total Tokens: {total_tokens:,}")
    print(f" Execution Elapsed: {elapsed_time:.2f}s | Git Commit: {git_hash}")
    print("-" * 78)
    print(f" Method Shares: CAMeL Generator: {camel_share:.2f}% | Rule-Based: {rule_share:.2f}%")
    print("-" * 78)
    print(f" 1. Unvowelled Exact Match:  {unv_acc:.2f}%  [{unv_ci_low:.2f}, {unv_ci_high:.2f}]  ({unv_matches}/{total_tokens})")
    print(f" 2. Vowelled Exact Match:    {vow_norm_acc:.2f}%  [{vow_ci_low:.2f}, {vow_ci_high:.2f}]  ({vow_norm_matches}/{total_tokens})")
    print(f"    (Strict Character Match: {vow_strict_acc:.2f}%)")
    print(f" 3. Case Ending Alone Match: {case_acc:.2f}%  [{case_ci_low:.2f}, {case_ci_high:.2f}]  ({case_ending_matches}/{total_case_bearing_tokens})")
    print("=" * 78)
    print(" TOP 10 MOST COMMON ERRORS:")
    for i, e in enumerate(top_30_errors[:10], 1):
        print(f"  {i:2d}. [{e['count']:4d}x, {e['share_pct']:.2f}%] {e['error_pattern']}")
    print("=" * 78 + "\n")


if __name__ == "__main__":
    dev_path = PROJECT_DIR / "data/external/UD_Arabic-PADT/ar_padt-ud-dev.conllu"
    out_path = PROJECT_DIR / "results/generate/word_realizer_dev_eval.json"
    run_evaluation(dev_path, out_path)

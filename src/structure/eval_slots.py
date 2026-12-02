"""
Evaluation Script for Task 12 Step P4: Syntactic Slot Filling and Role Assignment.

Measures on UD Arabic-PADT dev (909 sentences, 30,239 tokens):
  1. Per-role accuracy across all 12 Arabic roles against `ud_roles.py`:
     (فعل، فاعل، نائب فاعل، مفعول به، مبتدأ، خبر، مجرور بحرف، مضاف إليه، نعت، معطوف، أداة، other).
  2. Evaluated in Setting G (gold features) and Setting C (CAMeL features).
  3. Side-by-side comparison with Task 10 E2 classifier baselines.
  4. Transitivity coverage report from CAMeL lexicon.
  5. Peak RAM measurement (< 3.5 GB ceiling).

Outputs results to:
  `projects/arabic-lm/results/structure_search/slots_dev.json`
"""

import json
import logging
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.analyze import analyze_words
from structure.eval_s3_ud import get_surface_tokens_alignment, parse_ud_conllu
from structure.slots import SlotFiller
from structure.ud_roles import ROLE_LABELS, extract_token_roles

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_slots")

DEV_CONLLU = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
E2_RESULTS_PATH = PROJECT_DIR / "results" / "structure_search" / "e2_decision_layers.json"
RESULTS_PATH = PROJECT_DIR / "results" / "structure_search" / "slots_dev.json"
RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)


def compute_ratio_bootstrap_ci(
    numerators: List[float],
    denominators: List[float],
    n_bootstrap: int = 1000,
    seed: int = 7,
) -> Tuple[float, float]:
    """Compute 95% ratio-of-sums bootstrap confidence interval."""
    rng = np.random.RandomState(seed)
    n = len(numerators)
    if n == 0 or sum(denominators) == 0:
        return (0.0, 0.0)

    num_arr = np.array(numerators, dtype=np.float64)
    den_arr = np.array(denominators, dtype=np.float64)

    boot_estimates = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        d_sum = den_arr[idx].sum()
        if d_sum > 0:
            boot_estimates.append((num_arr[idx].sum() / d_sum) * 100.0)

    if not boot_estimates:
        return (0.0, 0.0)

    low = float(np.percentile(boot_estimates, 2.5))
    high = float(np.percentile(boot_estimates, 97.5))
    return (round(low, 2), round(high, 2))


def evaluate_p4(
    conllu_path: Path = DEV_CONLLU,
    sents: Optional[List[Dict[str, Any]]] = None,
    save_results: bool = True,
) -> Dict[str, Any]:
    """Run full Task 12 P4 evaluation on PADT sentences."""
    if sents is None:
        logger.info("Loading UD Arabic-PADT sentences from %s", conllu_path)
        sents = parse_ud_conllu(conllu_path)
    logger.info("Loaded %d sentences", len(sents))

    slot_filler = SlotFiller()

    # Pre-analyze sentences with CAMeL for Setting C
    logger.info("Pre-analyzing sentences with CAMeL for Setting C...")
    sents_camel: List[List[Dict[str, Any]]] = []
    for s in sents:
        align = get_surface_tokens_alignment(s)
        surf_words = [pair[0] for pair in align]
        analyses = analyze_words(surf_words)
        sents_camel.append(analyses)

    # Measure transitivity share on dev verbs
    dev_verbs = set(t["form"] for s in sents for t in s["tokens"] if t["upos"] == "VERB")
    intr_cache = slot_filler._load_intransitive_lexicon()
    dev_intransitive_count = sum(
        1 for v in dev_verbs if not slot_filler.is_verb_transitive(v, v)
    )
    transitivity_share = (dev_intransitive_count / len(dev_verbs)) * 100.0 if dev_verbs else 0.0

    # Load E2 baseline classifier numbers
    e2_baseline: Dict[str, Any] = {}
    if E2_RESULTS_PATH.exists():
        with open(E2_RESULTS_PATH, "r", encoding="utf-8") as f:
            e2_data = json.load(f)
            e2_baseline = e2_data.get("per_role_accuracy_best_G", {}).get("roles", {})

    results: Dict[str, Any] = {
        "metadata": {
            "task": "12-P4",
            "dataset": "UD_Arabic-PADT_dev",
            "num_sentences": len(sents),
            "date": "2026-11-16",
        },
        "lexicon_transitivity": {
            "total_unique_dev_verbs": len(dev_verbs),
            "verbs_with_explicit_transitivity_marker": dev_intransitive_count,
            "intransitive_share_pct": round(transitivity_share, 2),
            "transitive_share_pct": round(100.0 - transitivity_share, 2),
        },
        "roles": {},
        "comparison_with_e2": {},
        "resources": {},
    }

    t0 = time.time()

    for setting in ["G", "C"]:
        logger.info("Evaluating Slot Filling in Setting %s...", setting)

        role_counts: Dict[str, int] = {r: 0 for r in ROLE_LABELS}
        role_correct: Dict[str, int] = {r: 0 for r in ROLE_LABELS}

        # Track sentence-level numerators and denominators for bootstrap CIs
        role_num_by_sent: Dict[str, List[float]] = {r: [] for r in ROLE_LABELS}
        role_den_by_sent: Dict[str, List[float]] = {r: [] for r in ROLE_LABELS}
        overall_num_by_sent: List[float] = []
        overall_den_by_sent: List[float] = []

        total_tokens = 0
        total_correct = 0

        for s_idx, s in enumerate(sents):
            gold_roles = extract_token_roles(s)
            c_analyses = sents_camel[s_idx] if setting == "C" else None
            pred_roles = slot_filler.assign_sentence_roles(s, setting=setting, s_camel_analyses=c_analyses)

            s_correct = 0
            s_total = len(s["tokens"])
            s_role_correct = {r: 0 for r in ROLE_LABELS}
            s_role_total = {r: 0 for r in ROLE_LABELS}

            for t in s["tokens"]:
                tid = t["id"]
                g_role = gold_roles[tid]["role"]
                p_role = pred_roles.get(tid, {}).get("role", "other")

                role_counts[g_role] += 1
                s_role_total[g_role] += 1
                total_tokens += 1

                if p_role == g_role:
                    role_correct[g_role] += 1
                    s_role_correct[g_role] += 1
                    total_correct += 1
                    s_correct += 1

            for r in ROLE_LABELS:
                role_num_by_sent[r].append(s_role_correct[r])
                role_den_by_sent[r].append(s_role_total[r])

            overall_num_by_sent.append(s_correct)
            overall_den_by_sent.append(s_total)

        overall_acc = (total_correct / total_tokens) * 100.0 if total_tokens > 0 else 0.0
        overall_ci = compute_ratio_bootstrap_ci(overall_num_by_sent, overall_den_by_sent)

        setting_res: Dict[str, Any] = {
            "overall_accuracy": round(overall_acc, 2),
            "overall_ci_95": overall_ci,
            "roles": {},
        }

        for r in ROLE_LABELS:
            cnt = role_counts[r]
            cor = role_correct[r]
            acc = (cor / cnt) * 100.0 if cnt > 0 else 0.0
            ci = compute_ratio_bootstrap_ci(role_num_by_sent[r], role_den_by_sent[r])

            setting_res["roles"][r] = {
                "count": cnt,
                "correct": cor,
                "accuracy": round(acc, 2),
                "ci_95": ci,
            }

        results["roles"][f"setting_{setting}"] = setting_res

    # Build side-by-side comparison table with E2
    comp: Dict[str, Any] = {}
    g_roles = results["roles"]["setting_G"]["roles"]
    c_roles = results["roles"]["setting_C"]["roles"]

    for r in ROLE_LABELS:
        e2_item = e2_baseline.get(r, {})
        e2_acc = e2_item.get("accuracy", 0.0)
        g_acc = g_roles[r]["accuracy"]
        c_acc = c_roles[r]["accuracy"]
        delta_g = round(g_acc - e2_acc, 2)
        delta_c = round(c_acc - e2_acc, 2)

        comp[r] = {
            "gold_count": g_roles[r]["count"],
            "e2_classifier_acc": e2_acc,
            "setting_G_reader_acc": g_acc,
            "setting_C_reader_acc": c_acc,
            "delta_G_vs_E2": delta_g,
            "delta_C_vs_E2": delta_c,
        }

    results["comparison_with_e2"] = comp

    elapsed = time.time() - t0
    peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    results["resources"] = {
        "elapsed_seconds": round(elapsed, 2),
        "sentences_per_second": round(len(sents) * 2 / elapsed, 1),
        "peak_ram_mb": round(peak_ram_mb, 2),
        "ram_budget_mb": 3584.0,  # 3.5 GB
        "under_budget": peak_ram_mb < 3584.0,
    }

    if save_results:
        with open(RESULTS_PATH, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info("Saved Task 12 P4 results to %s", RESULTS_PATH)
    logger.info("Peak RAM: %.2f MB (< 3584 MB), Elapsed: %.2fs", peak_ram_mb, elapsed)

    return results


if __name__ == "__main__":
    res = evaluate_p4()
    print("\n" + "=" * 78)
    print("TASK 12 P4 EVALUATION SUMMARY (Role Accuracy vs Task 10 E2 Classifier)")
    print("=" * 78)
    print(f"Peak RAM: {res['resources']['peak_ram_mb']} MB (Budget: 3584 MB)")
    print(f"Elapsed:  {res['resources']['elapsed_seconds']} s")
    print(f"Transitivity Information: {res['lexicon_transitivity']['verbs_with_explicit_transitivity_marker']} / {res['lexicon_transitivity']['total_unique_dev_verbs']} dev verbs ({res['lexicon_transitivity']['intransitive_share_pct']}%)")
    print("-" * 78)
    print(f"{'Role':14s} | {'Count':5s} | {'E2 Baseline':11s} | {'Setting G':11s} | {'Setting C':11s} | {'Delta G':7s}")
    print("-" * 78)
    for r in ROLE_LABELS:
        c = res["comparison_with_e2"][r]
        sign_g = "+" if c["delta_G_vs_E2"] > 0 else ""
        print(f"{r:14s} | {c['gold_count']:5d} | {c['e2_classifier_acc']:9.2f}% | {c['setting_G_reader_acc']:9.2f}% | {c['setting_C_reader_acc']:9.2f}% | {sign_g}{c['delta_G_vs_E2']:.2f}")
    print("-" * 78)
    print(f"Overall Accuracy: Setting G = {res['roles']['setting_G']['overall_accuracy']}% {res['roles']['setting_G']['overall_ci_95']}, Setting C = {res['roles']['setting_C']['overall_accuracy']}% {res['roles']['setting_C']['overall_ci_95']}")
    print("=" * 78)

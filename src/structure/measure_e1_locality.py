"""
Task 10 Step E1: Locality Map.

Measures how far apart dependent words are in Arabic (UD Arabic-PADT train + dev):
  - Distribution of distance (0, 1, 2, 3, 4, 5, 6+)
  - Cumulative share within a window of 2, 3, 4, and 5 consecutive words
  - Share of links within the same Task 09 segment (gold features)
  - Share of links within the same clause (gold clause boundaries from UD subtrees)
  - Share of links within the same sentence (100% by definition)
  - Smallest unit that holds >= 95% of links for each link class

Output:
  - projects/arabic-lm/results/structure_search/e1_locality_map.json
"""

import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.eval_s3_ud import parse_ud_conllu
from structure.segmenter import StructureSegmenter
from structure.ud_roles import (
    LINK_CLASSES,
    extract_ud_links,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("measure_e1_locality")

RESULTS_DIR = PROJECT_DIR / "results" / "structure_search"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


import numpy as np

def compute_bootstrap_ratio_ci(
    numerators: List[int],
    denominators: List[int],
    n_bootstrap: int = 1000,
    seed: int = 7,
) -> Tuple[float, float]:
    """Compute 95% bootstrap confidence interval over sentences using vectorized NumPy."""
    n = len(numerators)
    if n == 0 or sum(denominators) == 0:
        return 0.0, 0.0

    num_arr = np.array(numerators, dtype=np.float64)
    den_arr = np.array(denominators, dtype=np.float64)

    rng = np.random.RandomState(seed)
    boot_indices = rng.randint(0, n, size=(n_bootstrap, n))

    boot_nums = num_arr[boot_indices].sum(axis=1)
    boot_dens = den_arr[boot_indices].sum(axis=1)

    ratios = np.where(boot_dens > 0, boot_nums / boot_dens, 0.0)
    low = np.percentile(ratios, 2.5)
    high = np.percentile(ratios, 97.5)
    return round(float(low), 4), round(float(high), 4)


def determine_smallest_unit(stats: Dict[str, Any]) -> str:
    """Find the smallest unit that holds >= 95% of links."""
    ordered_units = [
        ("within_2", "within 2 words"),
        ("within_3", "within 3 words"),
        ("within_4", "within 4 words"),
        ("within_5", "within 5 words"),
        ("same_segment", "same Task 09 segment"),
        ("same_clause", "same clause"),
        ("same_sentence", "same sentence"),
    ]

    for key, name in ordered_units:
        share = stats[key]["share"]
        if share >= 0.950:
            return name
    return "same sentence"


def evaluate_split(
    sentences: List[Dict[str, Any]],
    segmenter: StructureSegmenter,
    split_name: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Dict[str, int]]]]:
    """
    Extract links and accumulate per-sentence counts for a given split.
    Returns (split_summary, per_sentence_counts).
    """
    logger.info(f"Extracting links on {split_name} ({len(sentences)} sentences)...")
    start_t = time.time()

    per_sent_counts: List[Dict[str, Dict[str, int]]] = []

    # Global counters
    class_stats: Dict[str, Dict[str, Any]] = {
        cls: {
            "total": 0,
            "dist_counts": {str(d): 0 for d in range(6)} | {"6+": 0},
            "within_2": 0,
            "within_3": 0,
            "within_4": 0,
            "within_5": 0,
            "same_segment": 0,
            "same_clause": 0,
            "same_sentence": 0,
        }
        for cls in LINK_CLASSES
    }

    for s_idx, sent in enumerate(sentences):
        sent_links = extract_ud_links(sent, segmenter=segmenter)

        s_counts: Dict[str, Dict[str, int]] = {
            cls: {
                "total": 0,
                "dist_0": 0,
                "dist_1": 0,
                "dist_2": 0,
                "dist_3": 0,
                "dist_4": 0,
                "dist_5": 0,
                "dist_6plus": 0,
                "within_2": 0,
                "within_3": 0,
                "within_4": 0,
                "within_5": 0,
                "same_segment": 0,
                "same_clause": 0,
                "same_sentence": 0,
            }
            for cls in LINK_CLASSES
        }

        for lnk in sent_links:
            cls = lnk["link_class"]
            d = lnk["surface_dist"]
            d_key = str(d) if d < 6 else "6+"
            s_d_key = f"dist_{d}" if d < 6 else "dist_6plus"

            # Global
            class_stats[cls]["total"] += 1
            class_stats[cls]["dist_counts"][d_key] += 1
            if lnk["within_2"]:
                class_stats[cls]["within_2"] += 1
            if lnk["within_3"]:
                class_stats[cls]["within_3"] += 1
            if lnk["within_4"]:
                class_stats[cls]["within_4"] += 1
            if lnk["within_5"]:
                class_stats[cls]["within_5"] += 1
            if lnk["same_segment"]:
                class_stats[cls]["same_segment"] += 1
            if lnk["same_clause"]:
                class_stats[cls]["same_clause"] += 1
            class_stats[cls]["same_sentence"] += 1

            # Per-sent
            s_counts[cls]["total"] += 1
            s_counts[cls][s_d_key] += 1
            if lnk["within_2"]:
                s_counts[cls]["within_2"] += 1
            if lnk["within_3"]:
                s_counts[cls]["within_3"] += 1
            if lnk["within_4"]:
                s_counts[cls]["within_4"] += 1
            if lnk["within_5"]:
                s_counts[cls]["within_5"] += 1
            if lnk["same_segment"]:
                s_counts[cls]["same_segment"] += 1
            if lnk["same_clause"]:
                s_counts[cls]["same_clause"] += 1
            s_counts[cls]["same_sentence"] += 1

        per_sent_counts.append(s_counts)

    elapsed = time.time() - start_t
    logger.info(f"Finished {split_name} in {elapsed:.2f}s ({len(sentences)/elapsed:.1f} sents/s).")

    return class_stats, per_sent_counts


def run_e1_locality_map():
    logger.info("=== Task 10 Step E1: Locality Map ===")

    train_path = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-train.conllu"
    dev_path = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"

    assert train_path.exists(), f"Train file not found: {train_path}"
    assert dev_path.exists(), f"Dev file not found: {dev_path}"

    train_sents = parse_ud_conllu(train_path)
    dev_sents = parse_ud_conllu(dev_path)

    segmenter = StructureSegmenter()

    train_stats, train_sent_counts = evaluate_split(train_sents, segmenter, "train")
    dev_stats, dev_sent_counts = evaluate_split(dev_sents, segmenter, "dev")

    # Combined train+dev
    all_sents_count = len(train_sents) + len(dev_sents)
    combined_sent_counts = train_sent_counts + dev_sent_counts

    combined_stats: Dict[str, Dict[str, Any]] = {}
    for cls in LINK_CLASSES:
        t_cls = train_stats[cls]
        d_cls = dev_stats[cls]
        total = t_cls["total"] + d_cls["total"]

        dist_counts = {
            str(d): t_cls["dist_counts"][str(d)] + d_cls["dist_counts"][str(d)]
            for d in range(6)
        } | {"6+": t_cls["dist_counts"]["6+"] + d_cls["dist_counts"]["6+"]}

        within_2 = t_cls["within_2"] + d_cls["within_2"]
        within_3 = t_cls["within_3"] + d_cls["within_3"]
        within_4 = t_cls["within_4"] + d_cls["within_4"]
        within_5 = t_cls["within_5"] + d_cls["within_5"]
        same_seg = t_cls["same_segment"] + d_cls["same_segment"]
        same_cl = t_cls["same_clause"] + d_cls["same_clause"]
        same_sent = t_cls["same_sentence"] + d_cls["same_sentence"]

        combined_stats[cls] = {
            "total": total,
            "dist_counts": dist_counts,
            "dist_shares": {k: round(v / total, 4) if total > 0 else 0.0 for k, v in dist_counts.items()},
            "within_2": {"count": within_2, "share": round(within_2 / total, 4) if total > 0 else 0.0},
            "within_3": {"count": within_3, "share": round(within_3 / total, 4) if total > 0 else 0.0},
            "within_4": {"count": within_4, "share": round(within_4 / total, 4) if total > 0 else 0.0},
            "within_5": {"count": within_5, "share": round(within_5 / total, 4) if total > 0 else 0.0},
            "same_segment": {"count": same_seg, "share": round(same_seg / total, 4) if total > 0 else 0.0},
            "same_clause": {"count": same_cl, "share": round(same_cl / total, 4) if total > 0 else 0.0},
            "same_sentence": {"count": same_sent, "share": 1.0},
        }

    # Compute 95% bootstrap CIs over sentences for combined train+dev
    logger.info(f"Computing 95% bootstrap CIs over {all_sents_count} sentences (1000 resamples, seed 7)...")
    boot_t0 = time.time()

    for cls in LINK_CLASSES:
        denoms = [sc[cls]["total"] for sc in combined_sent_counts]

        for metric in ["within_2", "within_3", "within_4", "within_5", "same_segment", "same_clause"]:
            nums = [sc[cls][metric] for sc in combined_sent_counts]
            low, high = compute_bootstrap_ratio_ci(nums, denoms, n_bootstrap=1000, seed=7)
            combined_stats[cls][metric]["ci_95"] = [low, high]

        # Determine smallest unit holding >= 95% of links
        smallest_unit = determine_smallest_unit(combined_stats[cls])
        combined_stats[cls]["smallest_unit_ge_95"] = smallest_unit

    logger.info(f"Bootstrap CIs computed in {time.time() - boot_t0:.2f}s.")

    # Format JSON payload
    output_data = {
        "metadata": {
            "task": "10-E1",
            "title": "Locality Map: Arabic Dependency Distances",
            "date": "2026-11-13",
            "splits": {
                "train_sentences": len(train_sents),
                "dev_sentences": len(dev_sents),
                "total_sentences": all_sents_count,
            },
            "test_split_touched": False,
            "bootstrap_resamples": 1000,
            "bootstrap_seed": 7,
        },
        "combined_train_dev": combined_stats,
        "train_only": train_stats,
        "dev_only": dev_stats,
    }

    out_json = RESULTS_DIR / "e1_locality_map.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    logger.info(f"Results saved to {out_json} ({out_json.stat().st_size} bytes).")

    # Print clean summary table
    print("\n" + "=" * 105)
    print("E1 LOCALITY MAP: ARABIC DEPENDENCY DISTANCES (UD Arabic-PADT train + dev: 6,984 sentences)")
    print("=" * 105)
    print(f"{'Link Class':<12} | {'Total':>7} | {'Within 2':>15} | {'Within 3':>15} | {'Within 4':>15} | {'Within 5':>15} | {'Same Segment':>15} | {'Same Clause':>15} | {'Smallest Unit (≥95%)'}")
    print("-" * 105)

    for cls in LINK_CLASSES:
        cs = combined_stats[cls]
        tot = cs["total"]
        w2 = f"{cs['within_2']['share']*100:.1f}% [{cs['within_2']['ci_95'][0]*100:.1f}, {cs['within_2']['ci_95'][1]*100:.1f}]"
        w3 = f"{cs['within_3']['share']*100:.1f}% [{cs['within_3']['ci_95'][0]*100:.1f}, {cs['within_3']['ci_95'][1]*100:.1f}]"
        w4 = f"{cs['within_4']['share']*100:.1f}% [{cs['within_4']['ci_95'][0]*100:.1f}, {cs['within_4']['ci_95'][1]*100:.1f}]"
        w5 = f"{cs['within_5']['share']*100:.1f}% [{cs['within_5']['ci_95'][0]*100:.1f}, {cs['within_5']['ci_95'][1]*100:.1f}]"
        seg = f"{cs['same_segment']['share']*100:.1f}% [{cs['same_segment']['ci_95'][0]*100:.1f}, {cs['same_segment']['ci_95'][1]*100:.1f}]"
        cl = f"{cs['same_clause']['share']*100:.1f}% [{cs['same_clause']['ci_95'][0]*100:.1f}, {cs['same_clause']['ci_95'][1]*100:.1f}]"
        unit = cs["smallest_unit_ge_95"]
        print(f"{cls:<12} | {tot:>7} | {w2:>15} | {w3:>15} | {w4:>15} | {w5:>15} | {seg:>15} | {cl:>15} | {unit}")

    print("=" * 105)
    print("\nDistance Distributions (0 = same surface word / clitic, 1 = adjacent, ..., 6+):")
    for cls in LINK_CLASSES:
        cs = combined_stats[cls]
        dist_str = ", ".join(f"d={k}: {v*100:.1f}%" for k, v in cs["dist_shares"].items())
        print(f"  - {cls:<12}: {dist_str}")

    print("\nPlain lines (Smallest unit that holds ≥ 95% of these links):")
    for cls in LINK_CLASSES:
        print(f"  - {cls}: smallest unit holding ≥ 95% of links is {combined_stats[cls]['smallest_unit_ge_95']}.")


if __name__ == "__main__":
    run_e1_locality_map()

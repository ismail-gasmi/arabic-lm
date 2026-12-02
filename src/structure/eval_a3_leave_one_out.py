"""
Evaluate Leave-One-Out Ablations for Task 11-A3 on UD Arabic-PADT dev.

For each item i in {1, 2, 3, 4, 5}:
  Runs the frozen rules minus item i on the dev split in Setting G and Setting C.
  Measures the exact impact (Delta Coverage X, Delta Accuracy Y, Link Recalls)
  attributable to each item when isolated from the ensemble.
Saves results to projects/arabic-lm/results/s3_ud_dev_leave_one_out.json.
"""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from structure.eval_s3_ud import evaluate_setting_c, evaluate_setting_g, parse_ud_conllu
from structure.segmenter import StructureSegmenter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_a3_loo")


def main():
    base_dir = Path(__file__).resolve().parent.parent.parent
    dev_path = base_dir / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
    out_path = base_dir / "results" / "s3_ud_dev_leave_one_out.json"

    logger.info("Parsing dev dataset: %s", dev_path)
    sents = parse_ud_conllu(dev_path)
    logger.info("Loaded %d sentences, %d tokens", len(sents), sum(len(s["tokens"]) for s in sents))

    conditions = [
        {"name": "frozen_full", "desc": "All frozen rules (Items 1-5 active)", "disabled": set()},
        {"name": "minus_item1", "desc": "Frozen minus Item 1 (Non-construct proper/pron, Al trust)", "disabled": {1}},
        {"name": "minus_item2", "desc": "Frozen minus Item 2 (Indefinite idafa construct)", "disabled": {2}},
        {"name": "minus_item3", "desc": "Frozen minus Item 3 (Atf coordination links)", "disabled": {3}},
        {"name": "minus_item4", "desc": "Frozen minus Item 4 (Standalone naat links)", "disabled": {4}},
        {"name": "minus_item5", "desc": "Frozen minus Item 5 (Inna, verbal mood, demonstrative badal)", "disabled": {5}},
    ]

    results: Dict[str, Any] = {
        "metadata": {
            "task": "11-A3 Leave-One-Out Ablation on Dev",
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "dataset": str(dev_path.name),
            "num_sentences": len(sents),
        },
        "conditions": {},
    }

    for cond in conditions:
        c_name = cond["name"]
        logger.info("=== Running Condition: %s (%s) ===", c_name, cond["desc"])
        seg = StructureSegmenter(disabled_items=cond["disabled"])

        t0 = time.time()
        res_g = evaluate_setting_g(sents, seg)
        res_c = evaluate_setting_c(sents, seg)
        elapsed = time.time() - t0

        results["conditions"][c_name] = {
            "name": c_name,
            "description": cond["desc"],
            "disabled_items": sorted(list(cond["disabled"])),
            "elapsed_sec": round(elapsed, 2),
            "setting_G": {
                "coverage_X_pct": res_g["coverage_X_pct"],
                "coverage_X_ci95": res_g["coverage_X_ci95"],
                "accuracy_Y_pct": res_g["accuracy_Y_pct"],
                "accuracy_Y_ci95": res_g["accuracy_Y_ci95"],
                "total_decided": res_g["total_decided_words_case_bearing"],
                "total_correct": res_g["total_correct_words_case_bearing"],
                "total_case_bearing": res_g["total_case_bearing_words"],
                "links": res_g["links"],
                "verb_mood": res_g.get("verb_mood"),
            },
            "setting_C": {
                "coverage_X_pct": res_c["coverage_X_pct"],
                "coverage_X_ci95": res_c["coverage_X_ci95"],
                "accuracy_Y_pct": res_c["accuracy_Y_pct"],
                "accuracy_Y_ci95": res_c["accuracy_Y_ci95"],
                "total_decided": res_c["total_decided_words_case_bearing"],
                "total_correct": res_c["total_correct_words_case_bearing"],
                "total_case_bearing": res_c["total_case_bearing_words"],
                "links": res_c["links"],
                "verb_mood": res_c.get("verb_mood"),
            },
        }

    # Compute deltas relative to frozen_full
    full_g = results["conditions"]["frozen_full"]["setting_G"]
    full_c = results["conditions"]["frozen_full"]["setting_C"]

    for c_name, cond_data in results["conditions"].items():
        if c_name == "frozen_full":
            continue
        g = cond_data["setting_G"]
        c = cond_data["setting_C"]
        cond_data["delta_vs_full"] = {
            "setting_G": {
                "delta_coverage_pp": round(g["coverage_X_pct"] - full_g["coverage_X_pct"], 2),
                "delta_accuracy_pp": round(g["accuracy_Y_pct"] - full_g["accuracy_Y_pct"], 2),
                "delta_decided": g["total_decided"] - full_g["total_decided"],
                "delta_correct": g["total_correct"] - full_g["total_correct"],
            },
            "setting_C": {
                "delta_coverage_pp": round(c["coverage_X_pct"] - full_c["coverage_X_pct"], 2),
                "delta_accuracy_pp": round(c["accuracy_Y_pct"] - full_c["accuracy_Y_pct"], 2),
                "delta_decided": c["total_decided"] - full_c["total_decided"],
                "delta_correct": c["total_correct"] - full_c["total_correct"],
            },
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info("Saved leave-one-out results to %s", out_path)


if __name__ == "__main__":
    main()

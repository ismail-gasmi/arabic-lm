"""
Task 22R Step 1: Paired QAC Evaluation and Statistical Comparison.
Saves qac_predictions.tsv and updates eval_test.json with paired McNemar test and agreement metrics.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import scipy.stats as stats
import torch
import torch.nn as nn

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camel_tools.disambig.mle import MLEDisambiguator
from model import SmallWordAnalyzer
from prepare_data import normalize_root_radicals

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_22r_qac")


def build_model(vocabs: Dict[str, Any], embed_dim: int = 64, hidden_size: int = 256, num_layers: int = 2) -> SmallWordAnalyzer:
    model = SmallWordAnalyzer(
        num_chars=len(vocabs["char_to_id"]),
        num_radicals=len(vocabs["radical_to_id"]),
        num_patterns=len(vocabs["pattern_to_id"]),
        num_bio_tags=len(vocabs["bio_to_id"]),
        embed_dim=embed_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=0.0,
    )
    return model


def main():
    torch.set_num_threads(2)
    device = torch.device("cpu")

    ckpt_path = PROJECT_DIR / "results" / "checkpoints" / "word_analyzer" / "word_analyzer_s101" / "checkpoint_latest.pt"
    vocab_path = ckpt_path.parent / "vocabularies.json"
    data_dir = PROJECT_DIR / "data" / "word_analyzer"
    results_dir = PROJECT_DIR / "results" / "word_analyzer"
    results_dir.mkdir(parents=True, exist_ok=True)

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocabs = json.load(f)

    model = build_model(vocabs)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    logger.info("Model loaded from %s (Epoch %d, 1-indexed 17)", ckpt_path, ckpt.get("epoch", -1))

    # Load train data to identify overlap types
    with open(data_dir / "word_analyzer_train.json", "r", encoding="utf-8") as f:
        train_data = json.load(f)
    train_words = set(t["word"] for t in train_data)

    # Load QAC Gold data
    with open(data_dir / "word_analyzer_qac_gold.json", "r", encoding="utf-8") as f:
        qac_data = json.load(f)

    logger.info("Loaded QAC Gold dataset (%d types). Train types: %d", len(qac_data), len(train_words))

    # CAMeL MLE
    logger.info("Initializing CAMeL MLE Disambiguator...")
    mle = MLEDisambiguator.pretrained()

    # Model inference
    char_to_id = vocabs["char_to_id"]
    id_to_rad = vocabs["id_to_radical"]
    unk_id = char_to_id.get("<unk>", 1)

    words = [q["word"] for q in qac_data]
    gold_rads = [tuple(q["radicals"]) for q in qac_data]

    char_id_seqs = []
    for w in words:
        clean_w = w.replace("ٱ", "ا")
        seq = [char_to_id.get(c, unk_id) for c in clean_w]
        char_id_seqs.append(seq)

    max_len = max(len(s) for s in char_id_seqs)
    bsz = len(words)
    padded = torch.zeros(bsz, max_len, dtype=torch.long)
    lens = torch.tensor([len(s) for s in char_id_seqs], dtype=torch.long)
    for i, s in enumerate(char_id_seqs):
        padded[i, :len(s)] = torch.tensor(s, dtype=torch.long)

    model_preds: List[Tuple[str, str, str]] = []
    with torch.no_grad():
        for i in range(0, bsz, 256):
            b_padded = padded[i : i + 256].to(device)
            b_lens = lens[i : i + 256].to(device)
            out = model(b_padded, b_lens)
            pr1 = out["logits_r1"].argmax(dim=-1).cpu().tolist()
            pr2 = out["logits_r2"].argmax(dim=-1).cpu().tolist()
            pr3 = out["logits_r3"].argmax(dim=-1).cpu().tolist()
            for r1, r2, r3 in zip(pr1, pr2, pr3):
                model_preds.append((id_to_rad[str(r1)], id_to_rad[str(r2)], id_to_rad[str(r3)]))

    # CAMeL predictions
    logger.info("Running CAMeL disambiguation on %d QAC words...", len(words))
    camel_preds: List[Tuple[str, str, str]] = []
    for w in words:
        dis = mle.disambiguate([w])
        pred_root = dis[0].analyses[0].analysis.get("root") if dis and dis[0].analyses else None
        camel_preds.append(normalize_root_radicals(pred_root))

    # Assemble per-type records
    records = []
    for i, q in enumerate(qac_data):
        w = q["word"]
        g = gold_rads[i]
        m = model_preds[i]
        c = camel_preds[i]
        in_tr = (w in train_words)
        m_cor = (m == g)
        c_cor = (c == g)
        g_str = ".".join(g)
        m_str = ".".join(m)
        c_str = ".".join(c)

        records.append({
            "word": w,
            "gold_root": g_str,
            "model_root": m_str,
            "camel_root": c_str,
            "in_train": in_tr,
            "model_correct": m_cor,
            "camel_correct": c_cor,
        })

    # Save TSV
    tsv_path = results_dir / "qac_predictions.tsv"
    logger.info("Saving predictions TSV to %s...", tsv_path)
    with open(tsv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "word", "gold_root", "model_root", "camel_root",
                "in_train", "model_correct", "camel_correct"
            ],
            delimiter="\t",
        )
        writer.writeheader()
        for r in records:
            writer.writerow(r)

    # Compute paired stats
    def compute_paired(subset_records: List[Dict[str, Any]]) -> Dict[str, Any]:
        both_right = 0
        model_right_camel_wrong = 0
        model_wrong_camel_right = 0
        both_wrong = 0
        same_pred = 0

        for r in subset_records:
            mr = r["model_correct"]
            cr = r["camel_correct"]
            if mr and cr:
                both_right += 1
            elif mr and not cr:
                model_right_camel_wrong += 1
            elif not mr and cr:
                model_wrong_camel_right += 1
            else:
                both_wrong += 1

            if r["model_root"] == r["camel_root"]:
                same_pred += 1

        tot = len(subset_records)
        assert both_right + model_right_camel_wrong + model_wrong_camel_right + both_wrong == tot

        b = model_right_camel_wrong
        c = model_wrong_camel_right
        disagreements = b + c

        # Exact McNemar test: two-sided binomial test on discordant pairs (b, c)
        if disagreements > 0:
            binom_res = stats.binomtest(b, disagreements, 0.5)
            p_val = float(binom_res.pvalue)
            model_acc_disagree = (b / disagreements) * 100.0
            camel_acc_disagree = (c / disagreements) * 100.0
        else:
            p_val = 1.0
            model_acc_disagree = 0.0
            camel_acc_disagree = 0.0

        agreement_pct = (same_pred / tot) * 100.0 if tot else 0.0

        return {
            "total": tot,
            "both_right": both_right,
            "model_right_camel_wrong": model_right_camel_wrong,
            "model_wrong_camel_right": model_wrong_camel_right,
            "both_wrong": both_wrong,
            "contingency_table": {
                "b": model_right_camel_wrong,
                "c": model_wrong_camel_right,
                "discordant_pairs": disagreements,
            },
            "mcnemar_exact_p_value": p_val,
            "mcnemar_statistically_significant_005": bool(p_val < 0.05),
            "model_camel_root_agreement_count": same_pred,
            "model_camel_root_agreement_pct": round(agreement_pct, 2),
            "disagreement_count": disagreements,
            "model_acc_on_disagreements_pct": round(model_acc_disagree, 2),
            "camel_acc_on_disagreements_pct": round(camel_acc_disagree, 2),
        }

    all_paired = compute_paired(records)
    overlap_records = [r for r in records if r["in_train"]]
    non_overlap_records = [r for r in records if not r["in_train"]]

    overlap_paired = compute_paired(overlap_records)
    non_overlap_paired = compute_paired(non_overlap_records)

    logger.info("Paired Results:")
    logger.info("  All (N=%d): Both right=%d, Model-only=%d, CAMeL-only=%d, Both wrong=%d, p=%.4f (agreement=%.2f%%)",
                all_paired["total"], all_paired["both_right"],
                all_paired["model_right_camel_wrong"], all_paired["model_wrong_camel_right"],
                all_paired["both_wrong"], all_paired["mcnemar_exact_p_value"],
                all_paired["model_camel_root_agreement_pct"])
    logger.info("  Overlap (N=%d): Both right=%d, Model-only=%d, CAMeL-only=%d, Both wrong=%d, p=%.4f (agreement=%.2f%%)",
                overlap_paired["total"], overlap_paired["both_right"],
                overlap_paired["model_right_camel_wrong"], overlap_paired["model_wrong_camel_right"],
                overlap_paired["both_wrong"], overlap_paired["mcnemar_exact_p_value"],
                overlap_paired["model_camel_root_agreement_pct"])
    logger.info("  Non-Overlap (N=%d): Both right=%d, Model-only=%d, CAMeL-only=%d, Both wrong=%d, p=%.4f (agreement=%.2f%%)",
                non_overlap_paired["total"], non_overlap_paired["both_right"],
                non_overlap_paired["model_right_camel_wrong"], non_overlap_paired["model_wrong_camel_right"],
                non_overlap_paired["both_wrong"], non_overlap_paired["mcnemar_exact_p_value"],
                non_overlap_paired["model_camel_root_agreement_pct"])

    # Update eval_test.json
    eval_json_path = results_dir / "eval_test.json"
    with open(eval_json_path, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    # Fix metadata labels
    eval_data["metadata"]["epoch_1indexed"] = 17
    eval_data["metadata"]["checkpoint_selection_rule"] = "latest (selected on dev before test: root 89.98%, pattern 89.04%; best val loss was epoch 11 / 1-indexed 12 at 0.8041)"
    eval_data["metadata"]["wall_clock_runtime_s"] = 44.86
    eval_data["metadata"]["internal_script_runtime_s"] = 41.02

    # Add paired metrics
    eval_data["qac_gold_benchmark"]["paired"] = {
        "all": all_paired,
        "overlap": overlap_paired,
        "non_overlap": non_overlap_paired,
    }

    # Save updated JSON
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(eval_data, f, ensure_ascii=False, indent=2)

    logger.info("Updated %s with paired McNemar test keys and metadata fixes.", eval_json_path)


if __name__ == "__main__":
    main()

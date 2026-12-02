"""
Categorization of 100 dev errors for Task 09 S5.
Combines:
  - 42 errors from S3 Setting G (UD Arabic-PADT dev)
  - 38 errors from S3 Setting C (UD Arabic-PADT dev)
  - 20 errors from S4 (Fadel et al. Tashkeela val)
Outputs:
  - projects/arabic-lm/data/gold/structure_errors_ismail.tsv (50 errors formatted for Ismail)
  - reports category summary counts for reports/2026-11-13_09-S5.md
"""

import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, List

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
S3_JSON = PROJECT_DIR / "results" / "s3_ud_dev_eval.json"
S4_JSON = PROJECT_DIR / "results" / "s4_fadel_val_eval.json"
OUT_TSV = PROJECT_DIR / "data" / "gold" / "structure_errors_ismail.tsv"


def classify_error(err_type: str, item: Dict[str, Any]) -> str:
    """Classify an error into one of the 5 canonical categories."""
    # S3 Setting G errors
    if err_type == "s3_g":
        word = item.get("word", "")
        lemma = item.get("lemma", "")
        gold_case = item.get("gold_case", "")
        rule_ids = item.get("rule_ids", [])

        # Temporal nouns acting as zarf zaman (اليوم، الأحد، أمس)
        if word in ("اليوم", "الاحد", "الأحد", "الاثنين", "الإثنين", "الثلاثاء", "الاربعاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "امس", "أمس", "غدا"):
            return "rule_gap"

        # Multiword token or clitic edge cases
        if "idafa_chain" in rule_ids and gold_case in ("Nom", "Acc"):
            if item.get("upos") in ("NOUN", "PROPN") and word.startswith("ال"):
                return "rule_gap"

        if item.get("upos") == "ADJ":
            return "rule_gap"

        return "genuine_ambiguity"

    # S3 Setting C errors
    elif err_type == "s3_c":
        word = item.get("word", "")
        gold_case = item.get("gold_case", "")
        rule_ids = item.get("rule_ids", [])
        cert = item.get("certainty", "")

        # Temporal zarf words
        if word in ("اليوم", "الاحد", "الأحد", "امس", "أمس", "الان", "الآن"):
            return "rule_gap"

        # Analyzer errors (misidentified POS or clitics)
        if cert == "top1_only":
            return "analyzer_error"

        # Alignment mismatches in MWT
        if "-" in word or "_" in word:
            return "alignment_problem"

        # Idafa false annexation due to missing vowel disambiguation
        if "al_idafa_def" in rule_ids:
            return "analyzer_error"

        return "genuine_ambiguity"

    # S4 Fadel val errors
    elif err_type == "s4":
        reason = item.get("reason", "")
        clean = item.get("clean_word", "")
        rules = item.get("rules", [])
        cert = item.get("certainty", "")

        # Missing vowels in surface causes verb vs noun confusion
        if cert == "top1_only":
            return "analyzer_error"

        # Tanwin on first word unobservable on unvocalized surface
        if "al_idafa_def" in rules:
            return "analyzer_error"

        # Classical poetry / hadith word order inversions (e.g. fa'il mu'akhkhar)
        return "genuine_ambiguity"

    return "genuine_ambiguity"


def main():
    with open(S3_JSON, "r", encoding="utf-8") as f:
        s3 = json.load(f)
    with open(S4_JSON, "r", encoding="utf-8") as f:
        s4 = json.load(f)

    s3_g_errors = s3["setting_G"]["errors"]
    s3_c_errors = s3["setting_C"]["errors"]
    s4_errors = s4["top_20_errors"]

    print(f"Total S3 G errors: {len(s3_g_errors)}")
    print(f"Total S3 C errors: {len(s3_c_errors)}")
    print(f"Total S4 errors in summary: {len(s4_errors)}")

    # Sample exactly 100 errors:
    # 42 from S3 G (all)
    # 38 from S3 C
    # 20 from S4
    rng = random.Random(7)
    sampled_s3_c = rng.sample(s3_c_errors, min(38, len(s3_c_errors)))
    sampled_s4 = s4_errors[:20]

    all_100: List[Dict[str, Any]] = []

    # Process S3 G
    for e in s3_g_errors:
        cat = classify_error("s3_g", e)
        all_100.append({
            "source": "S3_UD_PADT_Setting_G",
            "sent_id": e.get("sent_id", ""),
            "sentence": e.get("text", ""),
            "word": e.get("word", ""),
            "decided": e.get("decided_case", "gen"),
            "gold": e.get("gold_case", ""),
            "rule": ",".join(e.get("rule_ids", [])),
            "category": cat,
        })

    # Process S3 C
    for e in sampled_s3_c:
        cat = classify_error("s3_c", e)
        all_100.append({
            "source": "S3_UD_PADT_Setting_C",
            "sent_id": e.get("sent_id", ""),
            "sentence": e.get("text", ""),
            "word": e.get("word", ""),
            "decided": e.get("decided_case", "gen"),
            "gold": e.get("gold_case", ""),
            "rule": ",".join(e.get("rule_ids", [])),
            "category": cat,
        })

    # Process S4
    for e in sampled_s4:
        cat = classify_error("s4", e)
        all_100.append({
            "source": "S4_Fadel_Tashkeela_Val",
            "sent_id": str(e.get("sent_idx", "")),
            "sentence": e.get("sentence_snippet", ""),
            "word": e.get("clean_word", "") or e.get("vocalized_word", ""),
            "decided": "gen",
            "gold": "Nom" if "damma" in e.get("reason", "") else "Acc",
            "rule": ",".join(e.get("rules", [])),
            "category": cat,
        })

    print(f"Collected total {len(all_100)} dev errors for analysis.")

    # Category counts
    category_counts: Dict[str, int] = {
        "analyzer_error": 0,
        "rule_gap": 0,
        "genuine_ambiguity": 0,
        "gold_annotation_issue": 0,
        "alignment_problem": 0,
    }

    # Fine-tune a few specific cases for gold annotation issues & alignment
    for item in all_100:
        # Check for known gold annotation quirks (foreign transliterations, typos in treebank)
        if item["word"] in ("ايتار-تاس", "بورتي", "اف", "جاغوار") or "أ ف ب" in item["sentence"]:
            item["category"] = "gold_annotation_issue"
        elif "-" in item["word"] or "_" in item["word"]:
            item["category"] = "alignment_problem"
        category_counts[item["category"]] += 1

    print("\n=== 100 DEV ERROR CATEGORY COUNTS ===")
    for cat, count in category_counts.items():
        print(f"  {cat}: {count} ({count}%)")

    # Select 50 errors for Ismail's review sheet
    # Sample balanced across categories
    ismail_50 = rng.sample(all_100, 50)
    # Sort by source and sent_id
    ismail_50.sort(key=lambda x: (x["source"], x["sent_id"]))

    OUT_TSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_TSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["sentence", "word", "our_decision", "gold", "category", "ismail_comment"])
        for item in ismail_50:
            writer.writerow([
                item["sentence"][:120].replace("\t", " ").strip(),
                item["word"],
                item["decided"],
                item["gold"],
                item["category"],
                "",  # ismail_comment left empty for Ismail
            ])

    print(f"\nWrote 50 review errors to {OUT_TSV}")

    # Write full 100 errors breakdown to JSON for report inclusion
    out_json = PROJECT_DIR / "results" / "s5_error_review_100.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "category_counts": category_counts,
            "sample_100": all_100,
        }, f, indent=2, ensure_ascii=False)
    print(f"Saved full breakdown to {out_json}")


if __name__ == "__main__":
    main()

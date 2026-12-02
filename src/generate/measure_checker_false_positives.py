"""
Task 23R Step 1: Checker False Positives on PADT Dev and Human Continuations.
Measures hard-violation flags per 1,000 words across the four rule types:
  1. prep_verb: Preposition + finite verb
  2. lam_lan_non_imp: لم / لن + non-imperfect verb
  3. naat_disagreement: Attributive adjective definiteness / gender mismatch
  4. idafa_al_first: First term of construct carry Al-determiner

Outputs: results/generate/checker_false_positives.json
"""

from __future__ import annotations

from collections import Counter
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from generate.run_writing_v2 import load_prompts_and_human
from structure.analyze import get_disambiguator
from structure.eval_s3_ud import get_surface_tokens_alignment, parse_ud_conllu

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("checker_false_positives")

DEV_TEXT = PROJECT_DIR / "data" / "splits" / "dev_wiki_200k_v2.txt"
DEV_CONLLU = PROJECT_DIR / "data" / "external" / "UD_Arabic-PADT" / "ar_padt-ud-dev.conllu"
RESULTS_JSON = PROJECT_DIR / "results" / "generate" / "checker_false_positives.json"

PREPOSITIONS = {"في", "من", "على", "إلى", "عن", "مع", "حتى", "ب", "ل", "ك"}


def check_sentence_violations_by_rule(words: List[str], disambiguator: Any) -> Counter:
    """
    Returns violation counts broken down by the four rule types:
      - prep_verb
      - lam_lan_non_imp
      - naat_disagreement
      - idafa_al_first
    """
    clean_words = [w.strip() for w in words if w.strip() and w not in (".", "،", "؛", "!", "؟")]
    counts = Counter()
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


def main():
    t0 = time.time()
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Initializing CAMeL Disambiguator...")
    dis = get_disambiguator()

    # 1. PADT dev gold sentences
    logger.info("Evaluating PADT dev gold sentences (%s)...", DEV_CONLLU)
    padt_sents = parse_ud_conllu(DEV_CONLLU)
    padt_rule_counts = Counter()
    padt_word_count = 0

    for s in padt_sents:
        align = get_surface_tokens_alignment(s)
        words = [p[0] for p in align]
        clean_words = [w for w in words if w not in (".", "،", "؛", "!", "؟")]
        padt_word_count += len(clean_words)
        c = check_sentence_violations_by_rule(words, dis)
        padt_rule_counts.update(c)

    # 2. Human continuations
    logger.info("Evaluating 1,000 human continuations (%s)...", DEV_TEXT)
    prompts, human_conts = load_prompts_and_human(DEV_TEXT, 1000)
    human_rule_counts = Counter()
    human_word_count = 0

    for c_text in human_conts:
        words = c_text.split()
        clean_words = [w for w in words if w not in (".", "،", "؛", "!", "؟")]
        human_word_count += len(clean_words)
        c = check_sentence_violations_by_rule(words, dis)
        human_rule_counts.update(c)

    rule_names = ["prep_verb", "lam_lan_non_imp", "naat_disagreement", "idafa_al_first"]

    def build_summary(counts: Counter, total_words: int, n_items: int) -> Dict[str, Any]:
        tot_v = sum(counts.values())
        return {
            "n_items": n_items,
            "total_clean_words": total_words,
            "total_violations": tot_v,
            "violations_per_1000_words": round((tot_v / max(1, total_words)) * 1000.0, 2),
            "by_rule": {
                r: {
                    "count": counts[r],
                    "rate_per_1000_words": round((counts[r] / max(1, total_words)) * 1000.0, 2),
                    "share_of_violations_pct": round((counts[r] / max(1, tot_v)) * 100.0, 2) if tot_v else 0.0,
                }
                for r in rule_names
            },
        }

    padt_summary = build_summary(padt_rule_counts, padt_word_count, len(padt_sents))
    human_summary = build_summary(human_rule_counts, human_word_count, len(human_conts))

    payload = {
        "metadata": {
            "task": "Task 23R Step 1: Checker False Positives",
            "date": "2026-11-26",
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "padt_dev_gold": padt_summary,
        "human_continuations": human_summary,
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    logger.info("Saved checker false positives to %s", RESULTS_JSON)
    logger.info("PADT dev: %d words, %d violations (%.2f / 1k words)",
                padt_summary["total_clean_words"], padt_summary["total_violations"],
                padt_summary["violations_per_1000_words"])
    logger.info("Human conts: %d words, %d violations (%.2f / 1k words)",
                human_summary["total_clean_words"], human_summary["total_violations"],
                human_summary["violations_per_1000_words"])


if __name__ == "__main__":
    main()

"""
Precompute Full-Context Segmenter AUX Labels for B2 Training Text (Task 11 R3).

AUX labels:
- word_class: CAMeL POS (top analysis) mapped to WORD_CLASS_MAP
- case: frozen full-context segmenter's decided_case mapped to CASE_MAP (none/gen/acc/nom)
- role: frozen full-context segmenter's syntactic relation mapped to ROLE_MAP (none/jar_object/mudaf_ilayh/naat/inna_ism/verb_subj/verb_juss)

Aligns word-for-word with training windows produced by build_sentence_aware_windows
from projects/arabic-lm/data/splits/train_wiki.txt (limit 5M words).
Saves to projects/arabic-lm/data/precomputed/train_wiki_5m_aux_labels.pt
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.data import build_sentence_aware_windows
from structure.analyze import analyze_words
from structure.causal_state import CASE_MAP, ROLE_MAP, WORD_CLASS_MAP
from structure.segmenter import StructureSegmenter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("precompute_aux")


def get_word_class(pos: str) -> int:
    """Map CAMeL fine/coarse POS tag to coarse WORD_CLASS_MAP integer ID."""
    if not pos:
        return WORD_CLASS_MAP["none"]
    if pos in ("noun", "noun_prop", "noun_num", "noun_quant"):
        return WORD_CLASS_MAP["noun"]
    if pos in ("adj", "adj_comp", "adj_num"):
        return WORD_CLASS_MAP["adj"]
    if pos in ("verb", "verb_pseudo"):
        return WORD_CLASS_MAP["verb"]
    if pos == "prep":
        return WORD_CLASS_MAP["prep"]
    if pos.startswith("pron"):
        return WORD_CLASS_MAP["pron"]
    if pos.startswith("conj"):
        return WORD_CLASS_MAP["conj"]
    if pos.startswith("part"):
        return WORD_CLASS_MAP["part"]
    if pos.startswith("adv"):
        return WORD_CLASS_MAP["adv"]
    if pos in ("punc", "digit"):
        return WORD_CLASS_MAP["punc"]
    return WORD_CLASS_MAP.get(pos, WORD_CLASS_MAP["other"])


def extract_aux_labels_for_window(
    win: List[str],
    segmenter: StructureSegmenter,
) -> Tuple[List[int], List[int], List[int]]:
    """Compute (word_classes, cases, roles) for a single window of surface words."""
    words_data = analyze_words(win, top_k=4)
    seg_res = segmenter.segment_sentence(words_data)

    n = len(win)
    classes: List[int] = []
    cases: List[int] = []
    roles: List[int] = []

    # Map links by dependent index
    dep_to_link: Dict[int, Dict[str, Any]] = {}
    for link in seg_res.get("links", []):
        dep = link.get("dependent")
        if dep is not None and dep not in dep_to_link:
            dep_to_link[dep] = link

    word_records = seg_res.get("words", [])

    for i in range(n):
        # 1. Word class from CAMeL top analysis
        analyses = words_data[i].get("analyses", [])
        top_pos = analyses[0].get("pos", "other") if analyses else "other"
        w_cls = get_word_class(top_pos)
        classes.append(w_cls)

        # 2. Decided case from segmenter
        w_rec = word_records[i] if i < len(word_records) else {}
        dec_case = w_rec.get("decided_case")
        if dec_case in CASE_MAP:
            c_val = CASE_MAP[dec_case]
        else:
            c_val = CASE_MAP["none"]
        cases.append(c_val)

        # 3. Decided role from segmenter links or mood
        link = dep_to_link.get(i)
        r_val = ROLE_MAP["none"]
        if link:
            rel = link.get("relation", "")
            if rel in ("jar", "clitic_jar"):
                r_val = ROLE_MAP["jar_object"]
            elif rel in ("idafa", "idafa_chain", "zarf_idafa"):
                r_val = ROLE_MAP["mudaf_ilayh"]
            elif rel == "naat":
                r_val = ROLE_MAP["naat"]
            elif rel == "ism_inna":
                r_val = ROLE_MAP["inna_ism"]
            elif rel in ("verb_sub", "verb_subj"):
                r_val = ROLE_MAP["verb_subj"]
            elif rel in ("verb_juss", "verb_jus"):
                r_val = ROLE_MAP["verb_juss"]

        if r_val == ROLE_MAP["none"]:
            mood = w_rec.get("decided_mood")
            if mood in ("sub", "subj"):
                r_val = ROLE_MAP["verb_subj"]
            elif mood in ("juss", "jus"):
                r_val = ROLE_MAP["verb_juss"]

        roles.append(r_val)

    return classes, cases, roles


def precompute_labels(
    train_corpus: Path,
    out_path: Path,
    max_words: int = 5000000,
    window_size: int = 128,
) -> None:
    t0 = time.time()
    logger.info("Building sentence-aware windows from %s (limit=%d, window_size=%d)...",
                train_corpus, max_words, window_size)
    windows, total_words = build_sentence_aware_windows(str(train_corpus), max_words=max_words, window_size=window_size)
    logger.info("Built %d windows (exact words: %d) in %.2fs", len(windows), total_words, time.time() - t0)

    logger.info("Initializing frozen StructureSegmenter (commit 42a46aa rules)...")
    segmenter = StructureSegmenter()

    logger.info("Precomputing AUX labels for %d windows...", len(windows))
    t_start = time.time()
    all_labels = []

    for idx, win in enumerate(windows):
        cls_list, case_list, role_list = extract_aux_labels_for_window(win, segmenter)
        all_labels.append({
            "classes": torch.tensor(cls_list, dtype=torch.uint8),
            "cases": torch.tensor(case_list, dtype=torch.uint8),
            "roles": torch.tensor(role_list, dtype=torch.uint8),
        })

        if (idx + 1) % 5000 == 0 or idx + 1 == len(windows):
            elapsed = time.time() - t_start
            rate = (idx + 1) / elapsed if elapsed > 0 else 0.0
            logger.info("Processed %d / %d windows (%.1f%%) [%.1f win/s]",
                        idx + 1, len(windows), (idx + 1) / len(windows) * 100.0, rate)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "task": "11-R3 AUX labels precomputation",
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "corpus": str(train_corpus),
            "max_words": max_words,
            "window_size": window_size,
            "num_windows": len(windows),
            "total_words": total_words,
            "commit": "42a46aa",
        },
        "windows": all_labels,
    }

    logger.info("Saving precomputed labels payload to %s...", out_path)
    torch.save(payload, str(out_path))
    total_elapsed = time.time() - t0
    logger.info("Successfully precomputed and saved AUX labels for %d windows (%d words) in %.2fs (file size: %.2f MB)",
                len(windows), total_words, total_elapsed, out_path.stat().st_size / (1024 * 1024))


def main():
    parser = argparse.ArgumentParser(description="Precompute AUX labels for training windows.")
    parser.add_argument("--train-corpus", type=Path, default=PROJECT_DIR / "data" / "splits" / "train_wiki.txt")
    parser.add_argument("--out-path", type=Path, default=PROJECT_DIR / "data" / "precomputed" / "train_wiki_5m_aux_labels.pt")
    parser.add_argument("--max-words", type=int, default=5000000)
    parser.add_argument("--window-size", type=int, default=128)
    args = parser.parse_args()

    precompute_labels(
        train_corpus=args.train_corpus,
        out_path=args.out_path,
        max_words=args.max_words,
        window_size=args.window_size,
    )


if __name__ == "__main__":
    main()

"""Extract unseen dev words (words in dev splits with freq >= 2 never seen in train).

Task 03 - T3 / T4 requirement:
Same recipe as T1 of Task 02, applied to dev instead of test.
Saves results to projects/arabic-lm/results/unseen_words_dev.json.
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, Set

from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

PUNCT_STRIP_RE = re.compile(r"^[\s\.,;:!?\"'()\[\]{}«»\-_/\\،؛؟]+|[\s\.,;:!?\"'()\[\]{}«»\-_/\\،؛؟]+$")
ARABIC_LETTERS_ONLY_RE = re.compile(r"^[\u0621-\u064A]+$")


def compute_unseen_dev_words(
    splits_dir: Path,
    out_json_path: Path,
    max_words: int = 5000,
) -> int:
    logging.info("Building vocabulary from train splits...")
    train_vocab: Set[str] = set()

    for train_file in splits_dir.glob("train_*.txt"):
        logging.info("Reading train file %s...", train_file.name)
        with open(train_file, "r", encoding="utf-8") as f:
            for line in f:
                for raw_w in line.split():
                    clean_w = PUNCT_STRIP_RE.sub("", raw_w)
                    unv_w = remove_marks(clean_w).replace("ٱ", "ا")
                    if len(unv_w) >= 3 and ARABIC_LETTERS_ONLY_RE.match(unv_w):
                        train_vocab.add(unv_w)

    logging.info("Total distinct unvowelled train words: %d", len(train_vocab))

    dev_counts: Dict[str, int] = {}
    for dev_file in splits_dir.glob("dev_*.txt"):
        logging.info("Reading dev file %s...", dev_file.name)
        with open(dev_file, "r", encoding="utf-8") as f:
            for line in f:
                for raw_w in line.split():
                    clean_w = PUNCT_STRIP_RE.sub("", raw_w)
                    unv_w = remove_marks(clean_w).replace("ٱ", "ا")
                    if len(unv_w) >= 3 and ARABIC_LETTERS_ONLY_RE.match(unv_w):
                        dev_counts[unv_w] = dev_counts.get(unv_w, 0) + 1

    # Filter unseen words with frequency >= 2 in dev
    unseen = {
        w: count
        for w, count in dev_counts.items()
        if count >= 2 and w not in train_vocab
    }

    # Sort descending by count, then alphabetical
    sorted_unseen = sorted(unseen.items(), key=lambda x: (-x[1], x[0]))
    top_unseen = dict(sorted_unseen[:max_words])

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(top_unseen, f, ensure_ascii=False, indent=2)

    logging.info(
        "Identified %d unseen dev words with freq >= 2 (saved top %d to %s)",
        len(unseen),
        len(top_unseen),
        out_json_path,
    )
    return len(unseen)


if __name__ == "__main__":
    splits = Path("projects/arabic-lm/data/splits")
    out = Path("projects/arabic-lm/results/unseen_words_dev.json")
    compute_unseen_dev_words(splits, out)

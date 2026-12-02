"""
Build the full unified v2 training text for tokenizer training (Task 11 R2).

Reads:
- projects/arabic-lm/data/splits/train_wiki.txt (all lines, v2 normalized)
- projects/arabic-lm/data/splits/train_tashkeela.txt (lines until token count equals train_wiki)
Writes:
- projects/arabic-lm/data/splits/train_v2_full.txt (git-ignored)
"""

import logging
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SRC_DIR / "lm") not in sys.path:
    sys.path.insert(0, str(SRC_DIR / "lm"))

from data import PUNCT_SPLIT_REGEX
from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("build_v2_corpus")


def main():
    splits_dir = Path("projects/arabic-lm/data/splits")
    wiki_path = splits_dir / "train_wiki.txt"
    tashkeela_path = splits_dir / "train_tashkeela.txt"
    out_path = splits_dir / "train_v2_full.txt"

    t0 = time.time()
    logger.info("Processing train_wiki.txt into %s...", out_path)

    wiki_tokens = 0
    wiki_lines = 0

    with open(wiki_path, "r", encoding="utf-8") as f_in, open(out_path, "w", encoding="utf-8") as f_out:
        for line in f_in:
            clean = remove_marks(line).replace("ٱ", "ا").strip()
            if not clean:
                continue
            toks = [p for p in PUNCT_SPLIT_REGEX.split(clean) if p and not p.isspace()]
            if not toks:
                continue
            f_out.write(" ".join(toks) + "\n")
            wiki_tokens += len(toks)
            wiki_lines += 1

    logger.info("Wiki complete: %d lines, %d tokens in %.2fs", wiki_lines, wiki_tokens, time.time() - t0)

    t1 = time.time()
    logger.info("Processing train_tashkeela.txt until %d tokens are reached...", wiki_tokens)

    tash_tokens = 0
    tash_lines = 0

    with open(tashkeela_path, "r", encoding="utf-8") as f_in, open(out_path, "a", encoding="utf-8") as f_out:
        for line in f_in:
            if tash_tokens >= wiki_tokens:
                break
            clean = remove_marks(line).replace("ٱ", "ا").strip()
            if not clean:
                continue
            toks = [p for p in PUNCT_SPLIT_REGEX.split(clean) if p and not p.isspace()]
            if not toks:
                continue

            # If this line would exceed the exact target, truncate it
            if tash_tokens + len(toks) > wiki_tokens:
                needed = wiki_tokens - tash_tokens
                toks = toks[:needed]

            f_out.write(" ".join(toks) + "\n")
            tash_tokens += len(toks)
            tash_lines += 1

            if tash_lines % 100000 == 0:
                logger.info("Tashkeela progress: %d / %d tokens (%.1f%%)", tash_tokens, wiki_tokens, tash_tokens / wiki_tokens * 100.0)

    total_tokens = wiki_tokens + tash_tokens
    total_lines = wiki_lines + tash_lines
    total_mb = out_path.stat().st_size / (1024 * 1024)
    logger.info("Successfully built %s: %d total lines, %d total tokens (%.2f MB) in %.2fs",
                out_path, total_lines, total_tokens, total_mb, time.time() - t0)


if __name__ == "__main__":
    main()

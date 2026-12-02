"""
Train BPE 8k v3 tokenizer on full unified v2 text (Task 11 R2).

Trains byte-level BPE on projects/arabic-lm/data/splits/train_v2_full.txt
with vocab_size=8192 (the exact same lines as RP v3).
Saves to projects/arabic-lm/data/tokenizers/bpe8k_v3/
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_bpe8k_v3")


def main():
    parser = argparse.ArgumentParser(description="Train BPE 8k v3 tokenizer.")
    parser.add_argument("--train-text", type=Path, default=Path("projects/arabic-lm/data/splits/train_v2_full.txt"))
    parser.add_argument("--out-dir", type=Path, default=Path("projects/arabic-lm/data/tokenizers/bpe8k_v3"))
    parser.add_argument("--vocab-size", type=int, default=8192)
    args = parser.parse_args()

    t0 = time.time()
    logger.info("Initializing byte-level BPE tokenizer for vocab_size=%d...", args.vocab_size)

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=["<pad>", "<s>", "</s>", "<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    def line_iterator():
        with open(args.train_text, "r", encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if line_str:
                    yield line_str

    logger.info("Training BPE on %s...", args.train_text)
    tokenizer.train_from_iterator(line_iterator(), trainer=trainer)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / "tokenizer.json"
    tokenizer.save(str(out_file))

    elapsed = time.time() - t0
    logger.info("Successfully trained BPE 8k v3 (vocab=%d) in %.2fs. Saved to %s",
                tokenizer.get_vocab_size(), elapsed, out_file)


if __name__ == "__main__":
    main()

"""Byte-level Plain BPE tokenizer for Arabic LM.

Trained on unvowelled text (remove_marks) from train_wiki and train_tashkeela.
Uses HuggingFace tokenizers library with ByteLevel pre-tokenizer and decoder.
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Iterator, List, Optional

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def stream_corpus_unvowelled(
    paths: List[Path],
    max_lines_per_file: Optional[int] = None,
) -> Iterator[str]:
    """Stream lines from corpus paths, removing diacritics on the fly."""
    for path in paths:
        if not path.exists():
            logging.warning("Corpus path %s does not exist, skipping.", path)
            continue
        logging.info("Streaming unvowelled lines from %s...", path.name)
        lines_read = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                clean_line = remove_marks(line).strip()
                if clean_line:
                    yield clean_line
                    lines_read += 1
                    if max_lines_per_file and lines_read >= max_lines_per_file:
                        break
        logging.info("Read %d lines from %s", lines_read, path.name)


def create_byte_level_bpe_tokenizer() -> Tokenizer:
    """Instantiate a byte-level BPE tokenizer."""
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def train_bpe(
    corpus_paths: List[Path],
    vocab_size: int,
    out_path: Path,
    max_lines_per_file: Optional[int] = None,
) -> Tokenizer:
    """Train a byte-level BPE tokenizer and save to out_path."""
    logging.info("Initializing BPE training for vocab_size=%d...", vocab_size)
    t0 = time.time()
    tokenizer = create_byte_level_bpe_tokenizer()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<s>", "</s>", "<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    iterator = stream_corpus_unvowelled(corpus_paths, max_lines_per_file=max_lines_per_file)
    tokenizer.train_from_iterator(iterator, trainer=trainer)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_path))
    elapsed = time.time() - t0
    logging.info(
        "Trained BPE vocab_size=%d (actual vocab=%d) in %.2fs. Saved to %s",
        vocab_size,
        tokenizer.get_vocab_size(),
        elapsed,
        out_path,
    )
    return tokenizer


def load_bpe(path: Path) -> Tokenizer:
    """Load a trained BPE tokenizer from disk."""
    return Tokenizer.from_file(str(path))


def encode_bpe(tokenizer: Tokenizer, text: str) -> List[int]:
    """Encode text to token IDs."""
    return tokenizer.encode(text).ids


def decode_bpe(tokenizer: Tokenizer, ids: List[int]) -> str:
    """Decode token IDs back to text."""
    return tokenizer.decode(ids)


def main():
    parser = argparse.ArgumentParser(description="Train byte-level BPE tokenizers on unvowelled Arabic text.")
    parser.add_argument(
        "--wiki-path",
        type=Path,
        default=Path("projects/arabic-lm/data/splits/train_wiki.txt"),
    )
    parser.add_argument(
        "--tashkeela-path",
        type=Path,
        default=Path("projects/arabic-lm/data/splits/train_tashkeela.txt"),
    )
    parser.add_argument(
        "--vocab-sizes",
        type=int,
        nargs="+",
        default=[8000, 16000, 32000],
        help="Vocabulary sizes to train (default: 8000 16000 32000)",
    )
    parser.add_argument(
        "--max-lines-per-file",
        type=int,
        default=None,
        help="Maximum lines to read per file (default: all)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("projects/arabic-lm/data/tokenizers"),
        help="Output directory for tokenizer files",
    )
    args = parser.parse_args()

    corpus_paths = [args.wiki_path, args.tashkeela_path]

    for vs in args.vocab_sizes:
        out_file = args.out_dir / f"bpe_{vs}.json"
        train_bpe(
            corpus_paths=corpus_paths,
            vocab_size=vs,
            out_path=out_file,
            max_lines_per_file=args.max_lines_per_file,
        )


if __name__ == "__main__":
    main()

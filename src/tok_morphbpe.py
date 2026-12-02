"""MorphBPE-style tokenizer for Arabic LM.

Pre-splits every word at morpheme boundaries (proclitics / stem / enclitic) using
CAMeL Tools morphology, marking non-initial pieces within each word with a '+' prefix
so no BPE merge crosses a linguistic morpheme boundary and words can be perfectly rebuilt.

Reference:
- MorphBPE: Morphology-Aware Tokenization for Efficient LLM Training (arXiv:2502.00894)
  https://github.com/llm-lab-org/MorphBPE (MIT License)
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from camel_tools.disambig.mle import MLEDisambiguator
from camel_tools.utils.dediac import dediac_ar
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

_MLE_DISAMBIGUATOR: Optional[MLEDisambiguator] = None
_SHARED_MORPHEME_CACHE: Dict[str, List[str]] = {}


def get_mle_disambiguator() -> MLEDisambiguator:
    """Lazy load CAMeL MLE disambiguator."""
    global _MLE_DISAMBIGUATOR
    if _MLE_DISAMBIGUATOR is None:
        logging.info("Loading CAMeL MLE Disambiguator for MorphBPE...")
        _MLE_DISAMBIGUATOR = MLEDisambiguator.pretrained("calima-msa-r13")
    return _MLE_DISAMBIGUATOR


def warm_morpheme_cache(
    corpus_paths: List[Path],
    max_lines_per_file: Optional[int] = None,
) -> None:
    """Pre-warm global morpheme cache on all unique vocabulary across corpus paths."""
    global _SHARED_MORPHEME_CACHE
    mle = get_mle_disambiguator()
    unique_words = set()

    for path in corpus_paths:
        if not path.exists():
            continue
        lines_read = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                clean_line = remove_marks(line).strip()
                if clean_line:
                    for w in clean_line.split():
                        if w not in _SHARED_MORPHEME_CACHE:
                            unique_words.add(w)
                    lines_read += 1
                    if max_lines_per_file and lines_read >= max_lines_per_file:
                        break

    uncached = list(unique_words)
    if uncached:
        logging.info("Pre-warming morpheme cache on %d unique words...", len(uncached))
        for i in range(0, len(uncached), 500):
            chunk = uncached[i : i + 500]
            res = mle.disambiguate(chunk)
            for w, d in zip(chunk, res):
                best_a = d.analyses[0].analysis if d.analyses else None
                _SHARED_MORPHEME_CACHE[w] = split_word_morphemes(w, best_a)
        logging.info("Morpheme cache ready with %d words.", len(_SHARED_MORPHEME_CACHE))



def split_word_morphemes(
    word: str,
    analysis: Optional[Dict[str, any]],
) -> List[str]:
    """Segment a surface word into morphemes preserving exact surface character sequence.

    Returns:
        List of morpheme substrings such that ''.join(pieces) == word.
    """
    if not analysis or analysis.get("root") in ("NTWS", "DIGIT", "FOREIGN", None):
        return [word]

    bwtok = analysis.get("bwtok", "")
    tokens = bwtok.split("_")
    proclitics = [t.rstrip("+") for t in tokens if t.endswith("+")]
    enclitics = [t.lstrip("+") for t in tokens if t.startswith("+")]

    unv_prc = [dediac_ar(p).replace("ٱ", "ا") for p in proclitics]
    curr = word
    peeled_prc: List[str] = []
    for p in unv_prc:
        if curr.startswith(p):
            peeled_prc.append(curr[: len(p)])
            curr = curr[len(p) :]
        else:
            break

    unv_enc = [dediac_ar(e).replace("ٱ", "ا") for e in enclitics]
    peeled_enc: List[str] = []
    for e in reversed(unv_enc):
        if curr.endswith(e):
            peeled_enc.insert(0, curr[-len(e) :])
            curr = curr[: -len(e)]
        elif e == "ه" and curr.endswith("ة"):
            peeled_enc.insert(0, "ة")
            curr = curr[:-1]

    stem = curr
    pieces = peeled_prc + [stem] + peeled_enc
    pieces = [p for p in pieces if p]
    if not pieces:
        return [word]
    if "".join(pieces) != word:
        # Fallback to single word if non-matching
        return [word]
    return pieces


class MorphBPETokenizer:
    """Morphology-constrained BPE tokenizer."""

    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer
        self.mle = get_mle_disambiguator()
        self.morpheme_cache: Dict[str, List[str]] = {}

    @classmethod
    def from_file(cls, path: Path) -> "MorphBPETokenizer":
        tok = Tokenizer.from_file(str(path))
        return cls(tok)

    def save(self, path: Path) -> None:
        self.tokenizer.save(str(path))

    def pre_segment_word(self, word: str) -> List[str]:
        """Pre-segment a single word into morphemes with caching."""
        if word in self.morpheme_cache:
            return self.morpheme_cache[word]

        res = self.mle.disambiguate([word])
        best_analysis = res[0].analyses[0].analysis if res[0].analyses else None
        pieces = split_word_morphemes(word, best_analysis)
        self.morpheme_cache[word] = pieces
        return pieces

    def format_morpheme_line(self, line: str) -> str:
        """Transform a line of surface words into morpheme-split text with '+' markings."""
        words = line.strip().split()
        if not words:
            return ""

        formatted_words = []
        for w in words:
            pieces = self.pre_segment_word(w)
            if len(pieces) == 1:
                formatted_words.append(pieces[0])
            else:
                morphemes_str = pieces[0] + " " + " ".join("+" + p for p in pieces[1:])
                formatted_words.append(morphemes_str)

        return " ".join(formatted_words)

    def encode(self, text: str) -> List[int]:
        """Encode surface text to token IDs via morpheme pre-segmentation."""
        unvowelled = remove_marks(text)
        formatted = self.format_morpheme_line(unvowelled)
        return self.tokenizer.encode(formatted).ids

    def decode(self, ids: List[int]) -> str:
        """Decode token IDs back to surface text."""
        raw_decoded = self.tokenizer.decode(ids)
        # Rejoin '+' prefixed morpheme pieces to their base words
        return raw_decoded.replace(" +", "")


def train_morphbpe(
    corpus_paths: List[Path],
    vocab_size: int,
    out_path: Path,
    max_lines_per_file: Optional[int] = None,
) -> MorphBPETokenizer:
    """Train a MorphBPE tokenizer over pre-segmented morpheme pieces."""
    logging.info("Initializing MorphBPE training for vocab_size=%d...", vocab_size)
    t0 = time.time()

    if not _SHARED_MORPHEME_CACHE:
        warm_morpheme_cache(corpus_paths, max_lines_per_file)

    def morpheme_iterator() -> Iterator[str]:
        for path in corpus_paths:
            if not path.exists():
                continue
            logging.info("Streaming morphemes from %s for MorphBPE...", path.name)
            lines_read = 0
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    clean_line = remove_marks(line).strip()
                    if not clean_line:
                        continue
                    words = clean_line.split()
                    formatted_words = []
                    for w in words:
                        pieces = _SHARED_MORPHEME_CACHE.get(w, [w])
                        if len(pieces) == 1:
                            formatted_words.append(pieces[0])
                        else:
                            formatted_words.append(pieces[0] + " " + " ".join("+" + p for p in pieces[1:]))

                    yield " ".join(formatted_words)
                    lines_read += 1
                    if max_lines_per_file and lines_read >= max_lines_per_file:
                        break
            logging.info("Read %d lines from %s", lines_read, path.name)

    base_tok = Tokenizer(models.BPE(unk_token="<unk>"))
    base_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    base_tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<s>", "</s>", "<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    base_tok.train_from_iterator(morpheme_iterator(), trainer=trainer)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    base_tok.save(str(out_path))

    morph_tok = MorphBPETokenizer(base_tok)
    morph_tok.morpheme_cache = dict(_SHARED_MORPHEME_CACHE)
    elapsed = time.time() - t0
    logging.info(
        "Trained MorphBPE vocab_size=%d (actual vocab=%d) in %.2fs. Saved to %s",
        vocab_size,
        base_tok.get_vocab_size(),
        elapsed,
        out_path,
    )
    return morph_tok


def main():
    parser = argparse.ArgumentParser(description="Train MorphBPE tokenizers on unvowelled Arabic text.")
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
    )
    parser.add_argument(
        "--max-lines-per-file",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("projects/arabic-lm/data/tokenizers"),
    )
    args = parser.parse_args()

    corpus_paths = [args.wiki_path, args.tashkeela_path]

    for vs in args.vocab_sizes:
        out_file = args.out_dir / f"morphbpe_{vs}.json"
        train_morphbpe(
            corpus_paths=corpus_paths,
            vocab_size=vs,
            out_path=out_file,
            max_lines_per_file=args.max_lines_per_file,
        )


if __name__ == "__main__":
    main()

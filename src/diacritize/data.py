"""
Dataset and preprocessing pipeline for character-level Arabic diacritization.
Chunks lines at word boundaries to keep sequence lengths uniform and bounded.
"""

from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

logger = logging.getLogger("diacritize_data")

from .char_model import CharVocab, DiacriticVocab


class DiacritizedChunkDataset(Dataset):
    """
    Dataset storing preprocessed character-level chunks:
    Each sample: (input_ids: List[int], target_ids: List[int])
    where target_ids has -100 for space and padding tokens.
    """

    def __init__(self, samples: List[Tuple[List[int], List[int]]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long), len(x)


def pad_chunk_collate(batch: List[Tuple[torch.Tensor, torch.Tensor, int]], pad_idx: int = 0):
    """Pads batch to maximum sequence length."""
    lengths = [item[2] for item in batch]
    max_len = max(lengths)
    batch_size = len(batch)

    padded_x = torch.full((batch_size, max_len), pad_idx, dtype=torch.long)
    padded_y = torch.full((batch_size, max_len), -100, dtype=torch.long)

    for i, (x, y, length) in enumerate(batch):
        padded_x[i, :length] = x
        padded_y[i, :length] = y

    return padded_x, padded_y, torch.tensor(lengths, dtype=torch.long)


def build_chunks_from_file(
    file_path: Path,
    char_vocab: CharVocab,
    diac_vocab: DiacriticVocab,
    max_chunk_len: int = 256,
    max_lines: Optional[int] = None,
) -> List[Tuple[List[int], List[int]]]:
    """
    Reads diacritized Arabic text, clears non-Arabic characters, and chunks into
    sequences of at most max_chunk_len at space boundaries.
    """
    import sys
    helpers_dir = file_path.parent.parent / "helpers"
    if str(helpers_dir) not in sys.path:
        sys.path.insert(0, str(helpers_dir))
    from diacritization_stat import clear_line, get_diacritics_classes

    arabic_letters = char_vocab.arabic_letters
    diac_classes = diac_vocab.classes

    samples: List[Tuple[List[int], List[int]]] = []
    t0 = time.time()

    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    if max_lines is not None:
        lines = lines[:max_lines]

    total_words = 0
    total_letters = 0

    for l_idx, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue

        cl = clear_line(line, arabic_letters, diac_classes)
        words = cl.split()
        if not words:
            continue

        total_words += len(words)

        curr_x: List[int] = []
        curr_y: List[int] = []

        for w in words:
            w_classes = get_diacritics_classes(w, True, arabic_letters, diac_classes, "Fadel")
            w_letters = [ch for ch in w if ch in arabic_letters]
            if len(w_classes) != len(w_letters):
                # Fallback safeguard in case of unexpected alignment mismatch
                continue

            total_letters += len(w_letters)
            w_ids = char_vocab.encode("".join(w_letters))

            need_len = len(w_ids) + (1 if curr_x else 0)
            if curr_x and (len(curr_x) + need_len > max_chunk_len):
                samples.append((curr_x, curr_y))
                curr_x = []
                curr_y = []

            if curr_x:
                curr_x.append(char_vocab.SPACE_IDX)
                curr_y.append(-100)

            curr_x.extend(w_ids)
            curr_y.extend(w_classes)

        if curr_x:
            samples.append((curr_x, curr_y))

    elapsed = time.time() - t0
    logger.info(
        f"Built {len(samples):,} chunks from {len(lines):,} lines ({total_words:,} words, "
        f"{total_letters:,} letters) in {elapsed:.2f}s"
    )
    return samples


def get_cached_dataset(
    file_path: Path,
    cache_path: Path,
    char_vocab: CharVocab,
    diac_vocab: DiacriticVocab,
    max_chunk_len: int = 256,
) -> DiacritizedChunkDataset:
    """Loads dataset from cache if present; otherwise builds and saves cache."""
    if cache_path.exists():
        logger.info(f"Loading cached chunks from {cache_path}...")
        data = torch.load(cache_path, weights_only=False)
        return DiacritizedChunkDataset(data["samples"])

    logger.info(f"Cache not found. Preprocessing {file_path} into chunks...")
    samples = build_chunks_from_file(file_path, char_vocab, diac_vocab, max_chunk_len=max_chunk_len)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"samples": samples, "max_chunk_len": max_chunk_len}, cache_path)
    logger.info(f"Saved {len(samples):,} chunks to {cache_path}")
    return DiacritizedChunkDataset(samples)

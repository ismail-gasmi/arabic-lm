"""
Dataset and vocabulary utilities for Task 22: Small Word Analyzer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

BIO_TAGS = ["O", "B-PRC", "I-PRC", "B-ENC", "I-ENC"]
BIO_TO_ID = {tag: i for i, tag in enumerate(BIO_TAGS)}
ID_TO_BIO = {i: tag for i, tag in enumerate(BIO_TAGS)}


def build_vocabularies(train_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Constructs deterministic vocabularies for:
    - Characters
    - Radicals (r1, r2, r3 share the same radical vocabulary)
    - Pattern classes
    - BIO clitic tags
    """
    chars = set()
    radicals = set(["NO_ROOT", "#"])
    patterns = set(["NO_PATTERN", "OTHER_PATTERN"])

    for item in train_data:
        for c in item["word"]:
            chars.add(c)
        if item.get("r1"):
            radicals.add(item["r1"])
        if item.get("r2"):
            radicals.add(item["r2"])
        if item.get("r3"):
            radicals.add(item["r3"])
        if item.get("pattern_class"):
            patterns.add(item["pattern_class"])

    # Deterministic sorting
    char_list = ["<pad>", "<unk>"] + sorted(chars)
    char_to_id = {c: i for i, c in enumerate(char_list)}

    # Ensure NO_ROOT is 0, # is 1
    other_radicals = sorted(r for r in radicals if r not in ("NO_ROOT", "#"))
    radical_list = ["NO_ROOT", "#"] + other_radicals
    radical_to_id = {r: i for i, r in enumerate(radical_list)}

    # Ensure NO_PATTERN is 0, OTHER_PATTERN is 1
    other_patterns = sorted(p for p in patterns if p not in ("NO_PATTERN", "OTHER_PATTERN"))
    pattern_list = ["NO_PATTERN", "OTHER_PATTERN"] + other_patterns
    pattern_to_id = {p: i for i, p in enumerate(pattern_list)}

    return {
        "char_to_id": char_to_id,
        "id_to_char": {i: c for c, i in char_to_id.items()},
        "radical_to_id": radical_to_id,
        "id_to_radical": {i: r for r, i in radical_to_id.items()},
        "pattern_to_id": pattern_to_id,
        "id_to_pattern": {i: p for p, i in pattern_to_id.items()},
        "bio_to_id": BIO_TO_ID,
        "id_to_bio": ID_TO_BIO,
    }


class WordAnalyzerDataset(Dataset):
    """PyTorch Dataset for Word Analyzer."""

    def __init__(self, data: List[Dict[str, Any]], vocab: Dict[str, Any]):
        self.data = data
        self.char_to_id = vocab["char_to_id"]
        self.radical_to_id = vocab["radical_to_id"]
        self.pattern_to_id = vocab["pattern_to_id"]
        self.bio_to_id = vocab["bio_to_id"]
        self.unk_char_id = self.char_to_id.get("<unk>", 1)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.data[idx]
        word = item["word"]
        char_ids = [self.char_to_id.get(c, self.unk_char_id) for c in word]

        r1_id = self.radical_to_id.get(item.get("r1", "NO_ROOT"), 0)
        r2_id = self.radical_to_id.get(item.get("r2", "NO_ROOT"), 0)
        r3_id = self.radical_to_id.get(item.get("r3", "NO_ROOT"), 0)
        pattern_id = self.pattern_to_id.get(item.get("pattern_class", "OTHER_PATTERN"), 1)

        raw_bio = item.get("bio_tags", ["O"] * len(word))
        # Ensure length matches
        if len(raw_bio) < len(word):
            raw_bio = raw_bio + ["O"] * (len(word) - len(raw_bio))
        elif len(raw_bio) > len(word):
            raw_bio = raw_bio[:len(word)]
        bio_ids = [self.bio_to_id.get(t, 0) for t in raw_bio]

        return {
            "char_ids": char_ids,
            "r1_id": r1_id,
            "r2_id": r2_id,
            "r3_id": r3_id,
            "pattern_id": pattern_id,
            "bio_ids": bio_ids,
            "word": word,
        }


def collate_word_analyzer_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pads character and BIO sequences and batches targets."""
    batch_size = len(batch)
    lengths = [len(item["char_ids"]) for item in batch]
    max_len = max(lengths) if lengths else 0

    padded_chars = torch.zeros(batch_size, max_len, dtype=torch.long)
    padded_bio = torch.full((batch_size, max_len), -100, dtype=torch.long)

    r1_ids = torch.empty(batch_size, dtype=torch.long)
    r2_ids = torch.empty(batch_size, dtype=torch.long)
    r3_ids = torch.empty(batch_size, dtype=torch.long)
    pattern_ids = torch.empty(batch_size, dtype=torch.long)

    for i, item in enumerate(batch):
        seq_len = len(item["char_ids"])
        padded_chars[i, :seq_len] = torch.tensor(item["char_ids"], dtype=torch.long)
        padded_bio[i, :seq_len] = torch.tensor(item["bio_ids"], dtype=torch.long)
        r1_ids[i] = item["r1_id"]
        r2_ids[i] = item["r2_id"]
        r3_ids[i] = item["r3_id"]
        pattern_ids[i] = item["pattern_id"]

    return {
        "char_ids": padded_chars,
        "char_lens": torch.tensor(lengths, dtype=torch.long),
        "r1_ids": r1_ids,
        "r2_ids": r2_ids,
        "r3_ids": r3_ids,
        "pattern_ids": pattern_ids,
        "bio_ids": padded_bio,
    }

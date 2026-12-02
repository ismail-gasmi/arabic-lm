"""
Unit Test for Task 16 Step U1:
Verifies that Lazy FlatLMDataset yields 100% bit-for-bit identical batches
to the original Eager FlatLMDataset across the first 50 batches for both
Plain BPE and Root+Pattern arms.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
from torch.utils.data import DataLoader, Dataset

TEST_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TEST_DIR.parent
SRC_DIR = PROJECT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SRC_DIR / "lm") not in sys.path:
    sys.path.insert(0, str(SRC_DIR / "lm"))

from data import FlatLMDataset, build_sentence_aware_windows, compute_window_characters, flat_collate_fn
from train import load_tokenizer_and_encode_fn

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("test_lazy_dataset")


class EagerFlatLMDataset(Dataset):
    """Old pre-U1 eager implementation that precomputes and caches all sample tensors in __init__."""

    def __init__(
        self,
        windows: List[List[str]],
        encode_fn: Callable[[str], List[int]],
        max_seq_len: int = 512,
        use_state: bool = False,
        use_aux: bool = False,
        tokenizer_obj: Optional[Any] = None,
    ):
        self.windows = windows
        self.encode_fn = encode_fn
        self.max_seq_len = max_seq_len
        self.use_state = use_state
        self.use_aux = use_aux
        self.tokenizer_obj = tokenizer_obj

        self.samples: List[Dict[str, Any]] = []
        for win_idx, win in enumerate(windows):
            text = " ".join(win)
            char_count = compute_window_characters(win)
            tok_ids = encode_fn(text)

            if len(tok_ids) < 2:
                input_ids = torch.tensor(tok_ids if tok_ids else [0], dtype=torch.long)
                targets = torch.tensor([-100], dtype=torch.long)
            else:
                if len(tok_ids) > max_seq_len + 1:
                    tok_ids = tok_ids[: max_seq_len + 1]
                input_ids = torch.tensor(tok_ids[:-1], dtype=torch.long)
                targets = torch.tensor(tok_ids[1:], dtype=torch.long)

            self.samples.append(
                {
                    "input_ids": input_ids,
                    "targets": targets,
                    "char_count": char_count,
                    "num_tokens": len(input_ids),
                    "num_words": len(win),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


def run_batch_identity_test(
    tokenizer_type: str,
    tokenizer_path: Path,
    windows: List[List[str]],
    seed: int = 101,
    num_batches: int = 50,
) -> bool:
    logger.info("Testing batch identity for %s (seed=%d, %d batches)...", tokenizer_type, seed, num_batches)
    tok_obj, encode_fn, vocab_size = load_tokenizer_and_encode_fn(tokenizer_type, tokenizer_path)

    # Instantiate Old (Eager) and New (Lazy)
    ds_old = EagerFlatLMDataset(windows, encode_fn=encode_fn, tokenizer_obj=tok_obj)
    ds_new = FlatLMDataset(windows, encode_fn=encode_fn, tokenizer_obj=tok_obj)

    assert len(ds_old) == len(ds_new), f"Dataset length mismatch: {len(ds_old)} != {len(ds_new)}"

    # DataLoaders with identical seed generators
    loader_old = DataLoader(
        ds_old,
        batch_size=4,
        shuffle=True,
        collate_fn=flat_collate_fn,
        generator=torch.Generator().manual_seed(seed),
    )
    loader_new = DataLoader(
        ds_new,
        batch_size=4,
        shuffle=True,
        collate_fn=flat_collate_fn,
        generator=torch.Generator().manual_seed(seed),
    )

    iter_old = iter(loader_old)
    iter_new = iter(loader_new)

    for b_idx in range(num_batches):
        b_old = next(iter_old)
        b_new = next(iter_new)

        # Check input_ids
        if not torch.equal(b_old["input_ids"], b_new["input_ids"]):
            raise AssertionError(f"Batch {b_idx} input_ids mismatch for {tokenizer_type}!")

        # Check targets
        if not torch.equal(b_old["targets"], b_new["targets"]):
            raise AssertionError(f"Batch {b_idx} targets mismatch for {tokenizer_type}!")

        # Check total_chars
        if b_old["total_chars"] != b_new["total_chars"]:
            raise AssertionError(f"Batch {b_idx} total_chars mismatch: {b_old['total_chars']} != {b_new['total_chars']}!")

        # Check total_tokens
        if b_old["total_tokens"] != b_new["total_tokens"]:
            raise AssertionError(f"Batch {b_idx} total_tokens mismatch: {b_old['total_tokens']} != {b_new['total_tokens']}!")

        # Check num_words
        if b_old["num_words"] != b_new["num_words"]:
            raise AssertionError(f"Batch {b_idx} num_words mismatch: {b_old['num_words']} != {b_new['num_words']}!")

    logger.info("SUCCESS: All %d batches matched bit-for-bit identically for %s!", num_batches, tokenizer_type)
    return True


def main():
    logger.info("Loading sample windows from dev_wiki.txt...")
    dev_path = PROJECT_DIR / "data" / "splits" / "dev_wiki.txt"
    windows, words_count = build_sentence_aware_windows(str(dev_path), max_words=50000, window_size=128)
    logger.info("Loaded %d windows (%d words) for dataset equivalence testing.", len(windows), words_count)

    # 1. Plain BPE 8k
    bpe_path = PROJECT_DIR / "data" / "tokenizers" / "bpe8k_v3" / "tokenizer.json"
    run_batch_identity_test("bpe", bpe_path, windows, seed=101, num_batches=50)

    # 2. Root+Pattern v3
    rp_path = PROJECT_DIR / "data" / "tokenizers" / "rp_tokenizer_v3"
    run_batch_identity_test("rp", rp_path, windows, seed=101, num_batches=50)

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED: Lazy FlatLMDataset is 100% bit-for-bit identical!")
    print("=" * 60)


if __name__ == "__main__":
    main()

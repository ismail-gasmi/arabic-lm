"""Dataset and Data Loading for Arabic LM: Flat and Word-Pooled Arms.

Task 03 - T3:
- Cuts text into windows of 128 words (the exact same windows for every arm).
- Flat arms see the concatenated tokens of those 128 words.
- Pooled arms see 128 word positions, with up to 8 tokens per word + EOW.
- Character count = total unvowelled characters in those windows (spaces between words counted).
  Character count comes from the surface text, never from tokens.
"""

import logging
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

import re

from transforms import remove_marks

PUNCT_SPLIT_REGEX = re.compile(r"([،؛؟!؟\.\,\:\;\(\)\[\]\{\}\<\>«»\"\'\-\/\\\—\–\…\ـ\s])")
SENT_DELIMS = {".", "؟", "!"}


def load_corpus_words(path: str, max_words: Optional[int] = None) -> List[str]:
    """Read corpus, remove diacritics, and extract surface words (legacy whitespace splitting)."""
    words: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            clean = remove_marks(line).replace("ٱ", "ا").strip()
            if not clean:
                continue
            line_words = clean.split()
            words.extend(line_words)
            if max_words and len(words) >= max_words:
                return words[:max_words]
    return words


def load_corpus_words_v2(path: str, max_words: Optional[int] = None) -> List[str]:
    """Read corpus, remove diacritics, and extract words with punctuation isolated as separate words (Task 10 E0).

    Splits punctuation marks into their own tokens, so that 'الصناعة.' yields ['الصناعة', '.'].
    Preserves exact word order and respects max_words constraint.
    """
    words: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            clean = remove_marks(line).replace("ٱ", "ا").strip()
            if not clean:
                continue
            line_tokens = [p for p in PUNCT_SPLIT_REGEX.split(clean) if p and not p.isspace()]
            words.extend(line_tokens)
            if max_words and len(words) >= max_words:
                return words[:max_words]
    return words


def create_128_word_windows(words: List[str], window_size: int = 128) -> List[List[str]]:
    """Cut words into windows of exactly window_size words (discards trailing partial window)."""
    num_windows = len(words) // window_size
    return [words[i * window_size : (i + 1) * window_size] for i in range(num_windows)]


def build_sentence_aware_windows(
    path: str,
    max_words: Optional[int] = None,
    window_size: int = 128,
) -> Tuple[List[List[str]], int]:
    """Build sentence-aware windows from whole sentences (split at . ؟ ! and line breaks).
    
    Task 11 - B0:
    - Text processed via v2 punctuation tokenization (remove_marks, alif normalization).
    - Sentences are delimited by . ؟ ! and line breaks.
    - Sentences packed up to window_size (128) words per window.
    - Never crosses a line break (article boundary).
    - If a single sentence exceeds window_size words, it is chunked into window_size pieces.
    - Returns (windows, total_words).
    """
    windows: List[List[str]] = []
    total_words = 0
    done = False

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if done:
                break
            clean = remove_marks(line).replace("ٱ", "ا").strip()
            if not clean:
                continue
            toks = [p for p in PUNCT_SPLIT_REGEX.split(clean) if p and not p.isspace()]
            if not toks:
                continue
            if max_words is not None and total_words + len(toks) > max_words:
                toks = toks[: max_words - total_words]
                done = True

            # Split line into sentences at sentence delimiters
            sentences: List[List[str]] = []
            cur_s: List[str] = []
            for t in toks:
                cur_s.append(t)
                if t in SENT_DELIMS:
                    sentences.append(cur_s)
                    cur_s = []
            if cur_s:
                sentences.append(cur_s)

            # Pack sentences into windows up to window_size words (never crossing line break)
            cur_win: List[str] = []
            for s in sentences:
                if len(s) > window_size:
                    if cur_win:
                        windows.append(cur_win)
                        cur_win = []
                    for i in range(0, len(s), window_size):
                        chunk = s[i : i + window_size]
                        if len(chunk) == window_size:
                            windows.append(chunk)
                        else:
                            cur_win = list(chunk)
                else:
                    if len(cur_win) + len(s) <= window_size:
                        cur_win.extend(s)
                    else:
                        windows.append(cur_win)
                        cur_win = list(s)
            if cur_win:
                windows.append(cur_win)
                cur_win = []

            total_words += len(toks)

    return windows, total_words


def load_sentence_aware_windows(
    path: str,
    max_words: Optional[int] = None,
    window_size: int = 128,
) -> List[List[str]]:
    """Convenience wrapper returning only the windows list."""
    windows, _ = build_sentence_aware_windows(path, max_words=max_words, window_size=window_size)
    return windows


def compute_window_characters(window: List[str]) -> int:
    """Compute exact surface character count of a window, including spaces between words."""
    if not window:
        return 0
    return sum(len(w) for w in window) + len(window) - 1


class FlatLMDataset(Dataset):
    """Dataset for Flat arms (bpe8k_flat, morphbpe8k_flat, rp_flat, rp_flat_state, rp_flat_aux, rp_flat_state_aux).
    
    Task 16 - U1 Memory Optimization:
    Builds window samples lazily on-the-fly in __getitem__ instead of pre-allocating
    hundreds of thousands of tensor objects upfront in __init__. Eliminates ~1.0-1.5 GB
    of peak RSS on 10M-word datasets while keeping batches 100% bit-for-bit identical.
    """

    def __init__(
        self,
        windows: List[List[str]],
        encode_fn: Callable[[str], List[int]],
        max_seq_len: int = 512,
        use_state: bool = False,
        use_aux: bool = False,
        tokenizer_obj: Optional[Any] = None,
        aux_labels_path: Optional[str] = None,
    ):
        self.windows = windows
        self.encode_fn = encode_fn
        self.max_seq_len = max_seq_len
        self.use_state = use_state
        self.use_aux = use_aux
        self.tokenizer_obj = tokenizer_obj

        # Check if tokenizer is RP
        self.is_rp = (
            tokenizer_obj is not None
            and isinstance(getattr(tokenizer_obj, "token_to_id", None), dict)
            and "[WORD_SEP]" in tokenizer_obj.token_to_id
        )
        self.word_sep_id = tokenizer_obj.token_to_id["[WORD_SEP]"] if self.is_rp else None

        if use_state:
            from structure.causal_state import compute_causal_states
            self.compute_causal_states = compute_causal_states

        self.precomputed_aux = None
        self.seg_fallback = None
        if use_aux:
            aux_p = Path(aux_labels_path) if aux_labels_path else (Path(__file__).resolve().parent.parent.parent / "data" / "precomputed" / "train_wiki_5m_aux_labels.pt")
            if aux_p.exists():
                payload = torch.load(str(aux_p), map_location="cpu")
                self.precomputed_aux = payload.get("windows", [])
                logging.info("Loaded precomputed AUX labels from %s (%d windows)", aux_p, len(self.precomputed_aux))
            else:
                logging.warning("Precomputed AUX labels not found at %s. Initializing segmenter fallback.", aux_p)
                from precompute_aux_labels import extract_aux_labels_for_window
                from structure.segmenter import StructureSegmenter
                self.extract_aux_labels_for_window = extract_aux_labels_for_window
                self.seg_fallback = StructureSegmenter()

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        win = self.windows[idx]
        char_count = compute_window_characters(win)

        if (self.use_state or self.use_aux) and self.is_rp:
            states = self.compute_causal_states(win) if self.use_state else [(0, 0)] * len(win)
            tok_ids: List[int] = []
            tok_states: List[int] = []
            tok_tools: List[int] = []
            tok_classes: List[int] = []
            tok_cases: List[int] = []
            tok_roles: List[int] = []

            if self.use_aux:
                if self.precomputed_aux is not None and idx < len(self.precomputed_aux):
                    w_classes_list = self.precomputed_aux[idx]["classes"].tolist()
                    w_cases_list = self.precomputed_aux[idx]["cases"].tolist()
                    w_roles_list = self.precomputed_aux[idx]["roles"].tolist()
                else:
                    w_classes_list, w_cases_list, w_roles_list = self.extract_aux_labels_for_window(win, self.seg_fallback)

            for i, w in enumerate(win):
                s_id, t_id = states[i]
                w_toks = self.tokenizer_obj.encode(w)

                w_class = w_classes_list[i] if self.use_aux else -100
                w_case = w_cases_list[i] if self.use_aux else -100
                w_role = w_roles_list[i] if self.use_aux else -100

                if i > 0:
                    tok_ids.append(self.word_sep_id)
                    tok_states.append(s_id)
                    tok_tools.append(t_id)
                    tok_classes.append(-100)
                    tok_cases.append(-100)
                    tok_roles.append(-100)

                for tid in w_toks:
                    tok_ids.append(tid)
                    tok_states.append(s_id)
                    tok_tools.append(t_id)
                    tok_classes.append(w_class)
                    tok_cases.append(w_case)
                    tok_roles.append(w_role)

            if len(tok_ids) < 2:
                input_ids = torch.tensor(tok_ids if tok_ids else [0], dtype=torch.long)
                targets = torch.tensor([-100], dtype=torch.long)
                tok_states = tok_states if tok_states else [0]
                tok_tools = tok_tools if tok_tools else [0]
                tok_classes = tok_classes if tok_classes else [-100]
                tok_cases = tok_cases if tok_cases else [-100]
                tok_roles = tok_roles if tok_roles else [-100]
                state_ids_t = torch.tensor(tok_states, dtype=torch.long)
                tool_ids_t = torch.tensor(tok_tools, dtype=torch.long)
                classes_t = torch.tensor(tok_classes, dtype=torch.long)
                cases_t = torch.tensor(tok_cases, dtype=torch.long)
                roles_t = torch.tensor(tok_roles, dtype=torch.long)
            else:
                if len(tok_ids) > self.max_seq_len + 1:
                    tok_ids = tok_ids[: self.max_seq_len + 1]
                    tok_states = tok_states[: self.max_seq_len + 1]
                    tok_tools = tok_tools[: self.max_seq_len + 1]
                    tok_classes = tok_classes[: self.max_seq_len + 1]
                    tok_cases = tok_cases[: self.max_seq_len + 1]
                    tok_roles = tok_roles[: self.max_seq_len + 1]

                input_ids = torch.tensor(tok_ids[:-1], dtype=torch.long)
                targets = torch.tensor(tok_ids[1:], dtype=torch.long)
                state_ids_t = torch.tensor(tok_states[:-1], dtype=torch.long)
                tool_ids_t = torch.tensor(tok_tools[:-1], dtype=torch.long)
                classes_t = torch.tensor(tok_classes[1:], dtype=torch.long)
                cases_t = torch.tensor(tok_cases[1:], dtype=torch.long)
                roles_t = torch.tensor(tok_roles[1:], dtype=torch.long)

            sample = {
                "input_ids": input_ids,
                "targets": targets,
                "char_count": char_count,
                "num_tokens": len(input_ids),
                "num_words": len(win),
            }

            if self.use_state:
                sample["state_ids"] = state_ids_t
                sample["tool_ids"] = tool_ids_t

            if self.use_aux:
                sample["aux_word_class"] = classes_t
                sample["aux_case"] = cases_t
                sample["aux_role"] = roles_t

            return sample

        else:
            text = " ".join(win)
            tok_ids = self.encode_fn(text)

            # Flat causal LM: input is tok_ids[:-1], target is tok_ids[1:]
            if len(tok_ids) < 2:
                input_ids = torch.tensor(tok_ids if tok_ids else [0], dtype=torch.long)
                targets = torch.tensor([-100], dtype=torch.long)
            else:
                # Truncate if longer than max_seq_len
                if len(tok_ids) > self.max_seq_len + 1:
                    tok_ids = tok_ids[: self.max_seq_len + 1]

                input_ids = torch.tensor(tok_ids[:-1], dtype=torch.long)
                targets = torch.tensor(tok_ids[1:], dtype=torch.long)

            return {
                "input_ids": input_ids,
                "targets": targets,
                "char_count": char_count,
                "num_tokens": len(input_ids),
                "num_words": len(win),
            }


def flat_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate flat samples with padding, including optional state_ids, tool_ids, and aux targets."""
    max_len = max(len(s["input_ids"]) for s in batch)
    batch_size = len(batch)

    padded_inputs = torch.full((batch_size, max_len), 0, dtype=torch.long)
    padded_targets = torch.full((batch_size, max_len), -100, dtype=torch.long)
    total_chars = sum(s["char_count"] for s in batch)
    total_tokens = sum(s["num_tokens"] for s in batch)
    total_words = sum(s.get("num_words", 128) for s in batch)

    has_state = "state_ids" in batch[0]
    has_aux = "aux_word_class" in batch[0]

    padded_states = torch.full((batch_size, max_len), 0, dtype=torch.long) if has_state else None
    padded_tools = torch.full((batch_size, max_len), 0, dtype=torch.long) if has_state else None

    padded_classes = torch.full((batch_size, max_len), -100, dtype=torch.long) if has_aux else None
    padded_cases = torch.full((batch_size, max_len), -100, dtype=torch.long) if has_aux else None
    padded_roles = torch.full((batch_size, max_len), -100, dtype=torch.long) if has_aux else None

    for i, s in enumerate(batch):
        l = len(s["input_ids"])
        padded_inputs[i, :l] = s["input_ids"]
        padded_targets[i, :l] = s["targets"]
        if has_state:
            padded_states[i, :l] = s["state_ids"]
            padded_tools[i, :l] = s["tool_ids"]
        if has_aux:
            padded_classes[i, :l] = s["aux_word_class"]
            padded_cases[i, :l] = s["aux_case"]
            padded_roles[i, :l] = s["aux_role"]

    out = {
        "input_ids": padded_inputs,
        "targets": padded_targets,
        "total_chars": total_chars,
        "total_tokens": total_tokens,
        "num_words": total_words,
    }
    if has_state:
        out["state_ids"] = padded_states
        out["tool_ids"] = padded_tools
    if has_aux:
        out["aux_targets"] = {
            "word_class": padded_classes,
            "case": padded_cases,
            "role": padded_roles,
        }
    return out


class PooledLMDataset(Dataset):
    """Dataset for Word-Pooled arms (rp_pooled, bpe8k_pooled)."""

    def __init__(
        self,
        windows: List[List[str]],
        encode_word_fn: Callable[[str], List[int]],
        eow_token_id: int,
        max_tokens_per_word: int = 8,
        num_words: int = 128,
    ):
        self.windows = windows
        self.encode_word_fn = encode_word_fn
        self.eow_token_id = eow_token_id
        self.max_tokens_per_word = max_tokens_per_word
        self.num_words = num_words
        self.truncated_words = 0

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        win = self.windows[idx]
        char_count = compute_window_characters(win)

        # Tensors for 128 words
        word_tok_ids = torch.zeros((self.num_words, self.max_tokens_per_word), dtype=torch.long)
        word_mask = torch.zeros((self.num_words, self.max_tokens_per_word), dtype=torch.float32)

        # Local decoder targets: predicting each token, then EOW
        local_targets = torch.full((self.num_words, 1 + self.max_tokens_per_word), -100, dtype=torch.long)
        target_mask = torch.zeros((self.num_words, 1 + self.max_tokens_per_word), dtype=torch.float32)

        num_tokens_in_window = 0

        for w_idx, w in enumerate(win[: self.num_words]):
            w_toks = self.encode_word_fn(w)
            if not w_toks:
                w_toks = [0]  # UNK fallback

            if len(w_toks) > self.max_tokens_per_word:
                self.truncated_words += 1
                w_toks = w_toks[: self.max_tokens_per_word]

            k = len(w_toks)
            num_tokens_in_window += k

            # Populate word pooling inputs
            word_tok_ids[w_idx, :k] = torch.tensor(w_toks, dtype=torch.long)
            word_mask[w_idx, :k] = 1.0

            # Targets for local decoder
            for j in range(k):
                local_targets[w_idx, j] = w_toks[j]
                target_mask[w_idx, j] = 1.0
            local_targets[w_idx, k] = self.eow_token_id
            target_mask[w_idx, k] = 1.0

        return {
            "word_token_ids": word_tok_ids,
            "word_mask": word_mask,
            "targets": local_targets,
            "target_mask": target_mask,
            "char_count": char_count,
            "num_tokens": num_tokens_in_window,
        }


def pooled_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Collate pooled samples."""
    word_tok_ids = torch.stack([s["word_token_ids"] for s in batch])
    word_mask = torch.stack([s["word_mask"] for s in batch])
    targets = torch.stack([s["targets"] for s in batch])
    target_mask = torch.stack([s["target_mask"] for s in batch])
    total_chars = sum(s["char_count"] for s in batch)
    total_tokens = sum(s["num_tokens"] for s in batch)

    return {
        "word_token_ids": word_tok_ids,
        "word_mask": word_mask,
        "targets": targets,
        "target_mask": target_mask,
        "total_chars": total_chars,
        "total_tokens": total_tokens,
    }

"""In-context scoring of unseen dev words, the same way for every arm (audit fix, Nov 2026).

What was wrong before (`lm/eval_lm.py::evaluate_unseen_words_bpw` and
`eval_unseen_types.py`):

1. Flat arms scored each unseen word ALONE, encoded without its leading space,
   after token id 0 (`<pad>` for the BPE tokenizers) as a fake start token. In
   training a flat BPE model only ever sees words with a leading space (byte-level
   BPE, `add_prefix_space=False`) and never sees `<pad>` as context. So the flat
   score was measured on token sequences the model never trained on.
2. Pooled arms scored the word alone too, but their start-of-window vector IS what
   they see at the start of every training window, so their score was in-distribution.
3. `eval_unseen_types.py` ("in context") built the flat sequence by encoding each
   word separately and concatenating, which deletes every space in the window.
4. Pooled words longer than 8 tokens were scored on their first 8 tokens only;
   flat occurrences past token 512 were skipped. The two arms averaged over
   different sets of occurrences.

What this module does instead:
- Every arm scores the SAME occurrences: an unseen word at word position >= 1 of a
  dev window (position 0 has no context for a flat model), in its real context.
- Flat arms: encode the whole window once (exactly as training does). A word's
  tokens are found by encoding the window prefix up to that word (BPE pre-tokenizes
  on whitespace, so prefix encodings are prefixes of the full encoding; this is
  checked, and occurrences where it fails are skipped and counted).
  Cost = the word's tokens, including the token that carries its leading space.
- Pooled arms: run the whole window; cost = the word's tokens + its end-of-word token.
  So each arm pays for the word plus exactly one word boundary.
- Occurrences an arm can't score (truncation, >8 tokens, no span) are skipped AND
  counted; `compare_arms()` averages every arm over the intersection only.

The helpers at the top don't import torch, so they are unit-tested on any machine.
"""

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

EncodeFn = Callable[[str], List[int]]
METHOD = "in_context_v2"


# ---------------------------------------------------------------------------
# torch-free helpers
# ---------------------------------------------------------------------------

def load_unseen_set(path: Path, group: Optional[str] = None) -> Set[str]:
    path = Path(path)
    if not path.exists():
        return set()
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        if "occurrences" in data:
            if group is not None:
                return {o["word"] for o in data["occurrences"] if o.get("group") == group}
            return {o["word"] for o in data["occurrences"]}
        return set(data.keys())
    return set()


def occurrence_id(win_idx: int, word_idx: int) -> str:
    return f"{win_idx}:{word_idx}"


def candidate_occurrences(windows: Sequence[Sequence[str]], unseen_set: Set[str]) -> List[Tuple[int, int]]:
    """All (window, position) pairs holding an unseen word, excluding position 0."""
    out = []
    for wi, win in enumerate(windows):
        for i, w in enumerate(win):
            if i >= 1 and w in unseen_set:
                out.append((wi, i))
    return out


def word_token_span(
    encode_fn: EncodeFn,
    window: Sequence[str],
    word_idx: int,
    full_tokens: Sequence[int],
) -> Optional[Tuple[int, int]]:
    """Token span [start, end) of window[word_idx] inside encode_fn(" ".join(window)).

    The span includes the leading-space piece of the word. Returns None if the
    tokenizer doesn't have the prefix property at this point.
    """
    before = encode_fn(" ".join(window[:word_idx])) if word_idx > 0 else []
    upto = encode_fn(" ".join(window[: word_idx + 1]))
    n_before, n_upto = len(before), len(upto)
    if list(full_tokens[:n_before]) != list(before) or list(full_tokens[:n_upto]) != list(upto):
        return None
    if n_upto <= n_before:
        return None
    return (n_before, n_upto)


def summarize_occurrences(bits: Dict[str, float]) -> Dict[str, Any]:
    n = len(bits)
    return {
        "unseen_bpw": round(sum(bits.values()) / n, 4) if n else 0.0,
        "unseen_count": n,
    }


def compare_arms(arm_bits: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """Mean bits/word per arm over the occurrences that EVERY arm scored."""
    if not arm_bits:
        return {"n_common": 0, "arms": {}}
    common = set.intersection(*(set(b.keys()) for b in arm_bits.values()))
    out = {}
    for arm, bits in arm_bits.items():
        vals = [bits[o] for o in common]
        out[arm] = {
            "bpw_common": round(sum(vals) / len(vals), 4) if vals else 0.0,
            "n_scored_by_arm": len(bits),
        }
    return {"n_common": len(common), "arms": out}


# ---------------------------------------------------------------------------
# torch scoring
# ---------------------------------------------------------------------------

def score_unseen_in_context(
    model,
    model_type: str,
    encode_fn: EncodeFn,
    windows: Sequence[Sequence[str]],
    unseen_set: Set[str],
    device,
    eow_token_id: Optional[int] = None,
    max_seq_len: int = 512,
    max_tokens_per_word: int = 8,
    target_occurrences: Optional[List[Dict[str, Any]]] = None,
    use_state: bool = False,
    tokenizer_obj: Optional[Any] = None,
) -> Dict[str, Any]:
    """Score candidate occurrences in context. Returns bits per occurrence id."""
    import torch
    import torch.nn.functional as F

    by_window: Dict[int, List[int]] = {}
    if target_occurrences is not None:
        for occ in target_occurrences:
            by_window.setdefault(occ["window_idx"], []).append(occ["word_idx"])
    else:
        for wi, i in candidate_occurrences(windows, unseen_set):
            by_window.setdefault(wi, []).append(i)

    bits: Dict[str, float] = {}
    words: Dict[str, str] = {}
    skipped = {"no_span": 0, "truncated": 0, "too_many_tokens": 0, "empty_encoding": 0}
    ln2 = math.log(2.0)

    was_training = model.training
    model.eval()
    with torch.no_grad():
        for wi, positions in by_window.items():
            win = list(windows[wi])

            if model_type == "flat":
                is_rp = (
                    tokenizer_obj is not None
                    and isinstance(getattr(tokenizer_obj, "token_to_id", None), dict)
                    and "[WORD_SEP]" in tokenizer_obj.token_to_id
                )
                if use_state and is_rp:
                    from structure.causal_state import compute_causal_states
                    states = compute_causal_states(win)
                    tok_ids = []
                    tok_states = []
                    tok_tools = []
                    word_sep_id = tokenizer_obj.token_to_id["[WORD_SEP]"]
                    for idx_w, w in enumerate(win):
                        s_id, t_id = states[idx_w]
                        w_toks = tokenizer_obj.encode(w)
                        if idx_w > 0:
                            tok_ids.append(word_sep_id)
                            tok_states.append(s_id)
                            tok_tools.append(t_id)
                        for tid in w_toks:
                            tok_ids.append(tid)
                            tok_states.append(s_id)
                            tok_tools.append(t_id)
                    full_untrunc = tok_ids
                    full = full_untrunc[: max_seq_len + 1]
                    s_trunc = tok_states[: max_seq_len + 1]
                    t_trunc = tok_tools[: max_seq_len + 1]
                    if len(full) < 2:
                        skipped["truncated"] += len(positions)
                        continue
                    inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
                    s_inp = torch.tensor([s_trunc[:-1]], dtype=torch.long, device=device)
                    t_inp = torch.tensor([t_trunc[:-1]], dtype=torch.long, device=device)
                    logits, _ = model(inp, state_ids=s_inp, tool_ids=t_inp)
                else:
                    full_untrunc = encode_fn(" ".join(win))
                    full = full_untrunc[: max_seq_len + 1]
                    if len(full) < 2:
                        skipped["truncated"] += len(positions)
                        continue
                    inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
                    logits, _ = model(inp)
                logp = F.log_softmax(logits[0], dim=-1)  # row p-1 predicts token p
                for i in positions:
                    span = word_token_span(encode_fn, win, i, full_untrunc)
                    if span is None:
                        skipped["no_span"] += 1
                        continue
                    s, e = span
                    if e > len(full) or s < 1:
                        skipped["truncated"] += 1
                        continue
                    nats = -sum(logp[p - 1, full[p]].item() for p in range(s, e))
                    oid = occurrence_id(wi, i)
                    bits[oid] = nats / ln2
                    words[oid] = win[i]

            elif model_type == "pooled":
                if eow_token_id is None:
                    raise ValueError("pooled scoring needs eow_token_id")
                n = len(win)
                k_max = max_tokens_per_word
                w_ids = torch.zeros((1, n, k_max), dtype=torch.long, device=device)
                w_mask = torch.zeros((1, n, k_max), dtype=torch.float32, device=device)
                enc = []
                for j, w in enumerate(win):
                    toks = encode_fn(w) or [0]  # same UNK fallback as PooledLMDataset
                    enc.append(toks)
                    t = toks[:k_max]
                    w_ids[0, j, : len(t)] = torch.tensor(t, dtype=torch.long, device=device)
                    w_mask[0, j, : len(t)] = 1.0
                logits, _ = model(w_ids, w_mask)  # (1, n, 1 + k_max, V)
                logp = F.log_softmax(logits[0], dim=-1)
                for i in positions:
                    toks = encode_fn(win[i])
                    if not toks:
                        skipped["empty_encoding"] += 1
                        continue
                    if len(toks) > k_max:
                        skipped["too_many_tokens"] += 1
                        continue
                    targets = list(toks) + [eow_token_id]
                    nats = -sum(logp[i, j, t].item() for j, t in enumerate(targets))
                    oid = occurrence_id(wi, i)
                    bits[oid] = nats / ln2
                    words[oid] = win[i]
            else:
                raise ValueError(f"unknown model_type {model_type}")

    if was_training:
        model.train()
    return {"method": METHOD, "bits": bits, "words": words, "skipped": skipped}

"""Evaluate Language Models on Root x Pattern Minimal Pairs (Task 03 - T8).

Scores whether log p(sentence with target) > log p(sentence with distractor),
for each type:
  (a) same root, another common pattern
  (b) same pattern, another common root
  (c) fake root, target's pattern
Chance level is 50.0%.
"""

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.model import GPTDecoder, LMConfig
from lm.pooled import PooledLMConfig, WordPooledLM
from lm.train import load_tokenizer_and_encode_fn
from transforms import remove_marks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def score_sentence_flat(
    model: nn.Module,
    encode_fn,
    sentence: str,
    device: torch.device,
    use_state: bool = False,
    tokenizer_obj: Optional[Any] = None,
) -> float:
    """Compute total log likelihood (nats) of a sentence under flat LM."""
    is_rp = (
        tokenizer_obj is not None
        and isinstance(getattr(tokenizer_obj, "token_to_id", None), dict)
        and "[WORD_SEP]" in tokenizer_obj.token_to_id
    )
    word_sep_id = tokenizer_obj.token_to_id["[WORD_SEP]"] if is_rp else None

    if use_state and is_rp:
        from structure.causal_state import compute_causal_states
        words = sentence.split()
        states = compute_causal_states(words)
        tok_ids = []
        tok_states = []
        tok_tools = []
        for i, w in enumerate(words):
            s_id, t_id = states[i]
            w_toks = tokenizer_obj.encode(w)
            if i > 0:
                tok_ids.append(word_sep_id)
                tok_states.append(s_id)
                tok_tools.append(t_id)
            for tid in w_toks:
                tok_ids.append(tid)
                tok_states.append(s_id)
                tok_tools.append(t_id)

        if len(tok_ids) < 2:
            return 0.0

        inp = torch.tensor([tok_ids[:-1]], dtype=torch.long, device=device)
        tar = torch.tensor([tok_ids[1:]], dtype=torch.long, device=device)
        s_inp = torch.tensor([tok_states[:-1]], dtype=torch.long, device=device)
        t_inp = torch.tensor([tok_tools[:-1]], dtype=torch.long, device=device)

        with torch.no_grad():
            logits, _ = model(inp, state_ids=s_inp, tool_ids=t_inp)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), tar.view(-1), reduction="sum")
            return -loss.item()
    else:
        tok_ids = encode_fn(sentence)
        if len(tok_ids) < 2:
            return 0.0

        inp = torch.tensor([tok_ids[:-1]], dtype=torch.long, device=device)
        tar = torch.tensor([tok_ids[1:]], dtype=torch.long, device=device)

        with torch.no_grad():
            logits, _ = model(inp)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), tar.view(-1), reduction="sum")
            return -loss.item()


def score_sentence_pooled(
    model: nn.Module,
    encode_fn,
    sentence: str,
    device: torch.device,
    eow_token_id: int,
    max_toks_per_word: int = 8,
) -> float:
    """Compute total log likelihood (nats) of a sentence under word-pooled LM."""
    words = sentence.split()
    num_words = len(words)
    if num_words == 0:
        return 0.0

    w_ids = torch.zeros((1, num_words, max_toks_per_word), dtype=torch.long, device=device)
    w_mask = torch.zeros((1, num_words, max_toks_per_word), dtype=torch.float32, device=device)
    targets = torch.full((1, num_words, 1 + max_toks_per_word), -100, dtype=torch.long, device=device)
    t_mask = torch.zeros((1, num_words, 1 + max_toks_per_word), dtype=torch.float32, device=device)

    for i, w in enumerate(words):
        toks = encode_fn(w)[:max_toks_per_word]
        if not toks:
            toks = [0]
        k = len(toks)
        w_ids[0, i, :k] = torch.tensor(toks, dtype=torch.long, device=device)
        w_mask[0, i, :k] = 1.0
        for j in range(k):
            targets[0, i, j] = toks[j]
            t_mask[0, i, j] = 1.0
        targets[0, i, k] = eow_token_id
        t_mask[0, i, k] = 1.0

    with torch.no_grad():
        logits, _ = model(w_ids, w_mask)
        flat_log = logits.view(-1, logits.size(-1))
        flat_tar = targets.view(-1)
        valid = t_mask.view(-1).bool()
        loss = F.cross_entropy(flat_log[valid], flat_tar[valid], reduction="sum")
        return -loss.item()


def evaluate_rp_pairs(
    model_checkpoint_path: Path,
    config_path: Path,
    pairs_jsonl: Path,
    device_name: str = "cpu",
) -> Dict[str, Any]:
    device = torch.device(device_name)
    logging.info("Evaluating minimal pairs from %s on checkpoint %s...", pairs_jsonl, model_checkpoint_path)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    arm_name = cfg.get("arm", config_path.stem)
    model_type = cfg.get("model_type", "flat")
    tokenizer_type = cfg.get("tokenizer_type", "bpe")
    tokenizer_path = Path(cfg.get("tokenizer_path"))

    tok_obj, encode_fn, vocab_size = load_tokenizer_and_encode_fn(tokenizer_type, tokenizer_path)
    use_state = cfg.get("use_state", False)
    use_aux = cfg.get("use_aux", False)

    # Instantiate model
    if model_type == "flat":
        m_cfg = LMConfig(
            d_model=cfg.get("d_model", 128),
            n_layers=cfg.get("n_layers", 4),
            n_heads=cfg.get("n_heads", 4),
            vocab_size=vocab_size,
            max_seq_len=cfg.get("max_seq_len", 512),
            use_state=use_state,
            use_aux=use_aux,
        )
        model = GPTDecoder(m_cfg).to(device)
    else:
        p_cfg = PooledLMConfig(
            d_model=cfg.get("d_model", 128),
            n_layers=cfg.get("n_layers", 4),
            n_heads=cfg.get("n_heads", 4),
            vocab_size=vocab_size,
            max_tokens_per_word=cfg.get("max_tokens_per_word", 8),
            n_local_layers=cfg.get("n_local_layers", 1),
            pattern_mode=cfg.get("pattern_mode", "free"),
            pattern_features_path=cfg.get("pattern_features_path", "projects/arabic-lm/data/pattern_features.json"),
            operator_rank=cfg.get("operator_rank", 8),
            residual_scale=cfg.get("residual_scale", 0.1),
            root_mode=cfg.get("root_mode", "free"),
            root_features_path=cfg.get("root_features_path", "projects/arabic-lm/data/meaning/root_char_features.json"),
            root_residual_scale=cfg.get("root_residual_scale", 0.1),
        )
        model = WordPooledLM(p_cfg).to(device)

    # Load checkpoint
    ckpt = torch.load(model_checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Load pairs
    items = []
    with open(pairs_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))

    total = len(items)
    correct_a = 0
    correct_b = 0
    correct_c = 0

    for it in items:
        sentence = it["sentence"]
        target = it["target_word"]
        w_words = sentence.split()
        target_idx = it.get("target_idx", -1)
        if target_idx < 0 or target_idx >= len(w_words) or w_words[target_idx] != target:
            # Locate target word
            try:
                target_idx = w_words.index(target)
            except ValueError:
                continue

        # Distractor sentences
        words_a = list(w_words)
        words_a[target_idx] = it["distractor_a_same_root"]
        sent_a = " ".join(words_a)

        words_b = list(w_words)
        words_b[target_idx] = it["distractor_b_same_pattern"]
        sent_b = " ".join(words_b)

        words_c = list(w_words)
        words_c[target_idx] = it["distractor_c_fake_root"]
        sent_c = " ".join(words_c)

        # Score sentences
        if model_type == "flat":
            score_target = score_sentence_flat(model, encode_fn, sentence, device, use_state, tok_obj)
            score_a = score_sentence_flat(model, encode_fn, sent_a, device, use_state, tok_obj)
            score_b = score_sentence_flat(model, encode_fn, sent_b, device, use_state, tok_obj)
            score_c = score_sentence_flat(model, encode_fn, sent_c, device, use_state, tok_obj)
        else:
            eow_id = vocab_size
            score_target = score_sentence_pooled(model, encode_fn, sentence, device, eow_id)
            score_a = score_sentence_pooled(model, encode_fn, sent_a, device, eow_id)
            score_b = score_sentence_pooled(model, encode_fn, sent_b, device, eow_id)
            score_c = score_sentence_pooled(model, encode_fn, sent_c, device, eow_id)

        if score_target > score_a:
            correct_a += 1
        if score_target > score_b:
            correct_b += 1
        if score_target > score_c:
            correct_c += 1

    acc_a = (correct_a / total * 100.0) if total > 0 else 0.0
    acc_b = (correct_b / total * 100.0) if total > 0 else 0.0
    acc_c = (correct_c / total * 100.0) if total > 0 else 0.0
    # Audit fix (Nov 2026): acc_overall is types (a + b) only. Type (c) is a fake-root
    # sanity check reported separately.
    acc_overall = ((correct_a + correct_b) / (2 * total) * 100.0) if total > 0 else 0.0

    res = {
        "arm": arm_name,
        "checkpoint": str(model_checkpoint_path),
        "total_items": total,
        "acc_a_same_root": round(acc_a, 2),
        "acc_b_same_pattern": round(acc_b, 2),
        "acc_c_fake_root": round(acc_c, 2),
        "acc_overall": round(acc_overall, 2),
        "status": "not checked by Ismail yet",
    }
    logging.info("RP Pairs Result: %s", res)
    return res


def main():
    parser = argparse.ArgumentParser(description="Evaluate RP minimal pairs.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to checkpoint .pt")
    parser.add_argument("--config", type=Path, default=None, help="Path to config .json")
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("projects/arabic-lm/results/checkpoints"))
    parser.add_argument("--pairs-jsonl", type=Path, default=Path("projects/arabic-lm/data/gold/rp_pairs_dev.jsonl"))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-json", type=Path, default=Path("projects/arabic-lm/results/rp_pairs_eval.json"))
    args = parser.parse_args()

    if args.checkpoint and args.config:
        results = evaluate_rp_pairs(args.checkpoint, args.config, args.pairs_jsonl, args.device)
        print(json.dumps(results, indent=2, ensure_ascii=False))
        if args.out_json:
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump([results], f, indent=2, ensure_ascii=False)
        return

    # Otherwise, evaluate all available checkpoints
    all_results = []
    arms = ["bpe8k_flat", "morphbpe8k_flat", "rp_flat", "rp_pooled", "bpe8k_pooled"]
    configs_dir = Path("projects/arabic-lm/src/lm/configs")

    for arm in arms:
        ckpt_file = args.checkpoints_dir / arm / "checkpoint_latest.pt"
        cfg_file = configs_dir / f"{arm}.json"
        if ckpt_file.exists() and cfg_file.exists():
            logging.info("Evaluating arm %s...", arm)
            res = evaluate_rp_pairs(ckpt_file, cfg_file, args.pairs_jsonl, args.device)
            all_results.append(res)

    print("\n=== RP MINIMAL PAIRS EVALUATION RESULTS ===")
    print(f"{'Arm':<18} | {'Acc A (Root)':<14} | {'Acc B (Pat)':<14} | {'Acc C (Fake)':<14} | {'Overall Acc':<14} | {'Status'}")
    print("-" * 95)
    for r in all_results:
        print(f"{r['arm']:<18} | {r['acc_a_same_root']:<14.2f} | {r['acc_b_same_pattern']:<14.2f} | {r['acc_c_fake_root']:<14.2f} | {r['acc_overall']:<14.2f} | {r['status']}")

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

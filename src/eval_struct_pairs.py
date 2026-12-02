"""Evaluate Language Model Checkpoint on Structure Minimal Pairs (Task 11 B2).

Scores whether log p(sentence with target) > log p(sentence with distractor),
for each structure type in data/gold/struct_pairs_dev.jsonl:
  (g1) ال gate: definite noun + naat inside jar phrase with ال stripped
  (g2) gender agreement: naat's gender flipped with ة
  (g3) جر + verb: noun after preposition replaced by verb of similar frequency
"""

import argparse
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.model import GPTDecoder, LMConfig
from lm.train import load_tokenizer_and_encode_fn
from structure.causal_state import compute_causal_states

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_struct_pairs")


def score_sentence(
    model: GPTDecoder,
    encode_fn,
    sentence_words: List[str],
    device: torch.device,
    use_state: bool = False,
    tokenizer_obj: Optional[Any] = None,
) -> float:
    """Compute total log likelihood (nats) of sentence words under the model."""
    is_rp = (
        tokenizer_obj is not None
        and isinstance(getattr(tokenizer_obj, "token_to_id", None), dict)
        and "[WORD_SEP]" in tokenizer_obj.token_to_id
    )
    word_sep_id = tokenizer_obj.token_to_id["[WORD_SEP]"] if is_rp else None

    if use_state and is_rp:
        states = compute_causal_states(sentence_words)
        tok_ids = []
        tok_states = []
        tok_tools = []
        for i, w in enumerate(sentence_words):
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
        text = " ".join(sentence_words)
        tok_ids = encode_fn(text)
        if len(tok_ids) < 2:
            return 0.0

        inp = torch.tensor([tok_ids[:-1]], dtype=torch.long, device=device)
        tar = torch.tensor([tok_ids[1:]], dtype=torch.long, device=device)

        with torch.no_grad():
            logits, _ = model(inp)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), tar.view(-1), reduction="sum")
            return -loss.item()


def evaluate_struct_pairs(
    checkpoint_path: Path,
    config_path: Path,
    pairs_jsonl: Path,
    device_name: str = "cpu",
) -> Dict[str, Any]:
    device = torch.device(device_name)
    logger.info("Evaluating structure minimal pairs on %s...", checkpoint_path)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    tokenizer_type = cfg.get("tokenizer_type", "bpe")
    tokenizer_path = Path(cfg.get("tokenizer_path"))
    tok_obj, encode_fn, vocab_size = load_tokenizer_and_encode_fn(tokenizer_type, tokenizer_path)

    use_state = cfg.get("use_state", False)
    use_aux = cfg.get("use_aux", False)

    lm_cfg = LMConfig(
        d_model=cfg.get("d_model", 128),
        n_layers=cfg.get("n_layers", 4),
        n_heads=cfg.get("n_heads", 4),
        vocab_size=vocab_size,
        max_seq_len=cfg.get("max_seq_len", 512),
        use_state=use_state,
        use_aux=use_aux,
    )
    model = GPTDecoder(lm_cfg).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    items = []
    with open(pairs_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))

    by_type = {"g1_al_gate": [], "g2_gender_agreement": [], "g3_jar_verb": []}

    for it in items:
        words = it["sentence"].split()
        target_idx = it["target_idx"]
        target = it["target_word"]
        distractor = it["distractor"]

        if target_idx >= len(words) or words[target_idx] != target:
            # Locate
            try:
                target_idx = words.index(target)
            except ValueError:
                continue

        # Correct sentence
        logp_target = score_sentence(model, encode_fn, words, device, use_state, tok_obj)

        # Distractor sentence
        dist_words = list(words)
        dist_words[target_idx] = distractor
        logp_dist = score_sentence(model, encode_fn, dist_words, device, use_state, tok_obj)

        is_correct = 1 if logp_target > logp_dist else 0
        by_type[it["type"]].append(is_correct)

    results = {}
    total_correct = 0
    total_count = 0
    for t_name, scores in by_type.items():
        cnt = len(scores)
        corr = sum(scores)
        acc = (corr / cnt) * 100 if cnt > 0 else 0.0
        results[t_name] = {
            "correct": corr,
            "total": cnt,
            "accuracy_pct": round(acc, 2),
        }
        total_correct += corr
        total_count += cnt

    overall_acc = (total_correct / total_count) * 100 if total_count > 0 else 0.0
    results["overall"] = {
        "correct": total_correct,
        "total": total_count,
        "accuracy_pct": round(overall_acc, 2),
    }

    logger.info("Structure Pairs Results: Overall=%.2f%%, g1=%.2f%%, g2=%.2f%%, g3=%.2f%%",
                overall_acc, results["g1_al_gate"]["accuracy_pct"],
                results["g2_gender_agreement"]["accuracy_pct"],
                results["g3_jar_verb"]["accuracy_pct"])
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate structure minimal pairs on a model checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pairs-jsonl", type=Path, default=Path("projects/arabic-lm/data/gold/struct_pairs_dev.jsonl"))
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    res = evaluate_struct_pairs(args.checkpoint, args.config, args.pairs_jsonl, args.device)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        logger.info("Saved results to %s", args.out_json)


if __name__ == "__main__":
    main()

"""Comprehensive Evaluation Suite for Task 11 Step B2.

Evaluates a completed checkpoint across all pre-registered metrics:
1. Dev BPC on sentence-aware windows (200k words, 5,991 windows of dev_wiki_200k_v2.txt).
   For AUX arms, counts only word-prediction loss.
2. In-context Unseen BPW on unseen_morph_dev_v2.json (Group i occurrences).
3. Minimal Pairs v2 (a, b, and a+b) on data/gold/rp_pairs_dev_v2.jsonl.
4. Structure Minimal Pairs (g1, g2, g3, and overall) on data/gold/struct_pairs_dev.jsonl.
5. Inference latency on CPU: ms per 1,000 words (10 timed repeats).

Outputs results to results/checkpoints/b2/<arm_name>/eval_b2.json.
"""

import argparse
import json
import logging
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eval_rp_pairs import score_sentence_flat
from eval_struct_pairs import score_sentence as score_sentence_struct
from lm.data import (
    FlatLMDataset,
    build_sentence_aware_windows,
    flat_collate_fn,
    load_sentence_aware_windows,
)
from lm.eval_lm import evaluate_bpc_flat
from lm.model import GPTDecoder, LMConfig
from lm.train import load_tokenizer_and_encode_fn
from lm.unseen_scoring import (
    load_unseen_set,
    occurrence_id,
    score_unseen_in_context,
    summarize_occurrences,
)
from structure.causal_state import compute_causal_states

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_b2_suite")


def evaluate_dev_bpc(
    model: nn.Module,
    dev_windows: List[List[str]],
    encode_fn,
    tok_obj,
    use_state: bool,
    use_aux: bool,
    device: torch.device,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Evaluate bits per character on dev windows (word-prediction loss only)."""
    dev_ds = FlatLMDataset(
        dev_windows,
        encode_fn=encode_fn,
        max_seq_len=512,
        use_state=use_state,
        use_aux=use_aux,
        tokenizer_obj=tok_obj,
    )
    dev_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False, collate_fn=flat_collate_fn)
    return evaluate_bpc_flat(model, dev_loader, device=device)


def evaluate_unseen_group_i(
    model: nn.Module,
    all_dev_windows: List[List[str]],
    unseen_morph_path: Path,
    encode_fn,
    tok_obj,
    use_state: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate in-context unseen words BPW for Group (i) occurrences."""
    with open(unseen_morph_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    group_i_occs = [o for o in data["occurrences"] if o.get("group") == "group_i"]
    logger.info("Scoring %d Group (i) occurrences in context...", len(group_i_occs))

    occ_res = score_unseen_in_context(
        model=model,
        model_type="flat",
        encode_fn=encode_fn,
        windows=all_dev_windows,
        unseen_set=set(),
        device=device,
        target_occurrences=group_i_occs,
        use_state=use_state,
        tokenizer_obj=tok_obj,
    )
    summary = summarize_occurrences(occ_res["bits"])
    summary["skipped"] = occ_res["skipped"]
    summary["occurrence_bits"] = occ_res["bits"]
    summary["occurrence_words"] = occ_res["words"]
    return summary


def evaluate_minimal_pairs_v2(
    model: nn.Module,
    pairs_path: Path,
    encode_fn,
    tok_obj,
    use_state: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate minimal pairs v2 (a: same root, b: same pattern) on gold jsonl."""
    items = []
    with open(pairs_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))

    corr_a = 0
    cnt_a = 0
    corr_b = 0
    cnt_b = 0

    for it in items:
        sentence = it["sentence"]
        target = it["target_word"]
        w_words = sentence.split()
        target_idx = it.get("target_idx", -1)
        if target_idx < 0 or target_idx >= len(w_words) or w_words[target_idx] != target:
            try:
                target_idx = w_words.index(target)
            except ValueError:
                continue

        words_a = list(w_words)
        words_a[target_idx] = it["distractor_a_same_root"]
        sent_a = " ".join(words_a)

        words_b = list(w_words)
        words_b[target_idx] = it["distractor_b_same_pattern"]
        sent_b = " ".join(words_b)

        logp_target = score_sentence_flat(model, encode_fn, sentence, device, use_state, tok_obj)
        logp_a = score_sentence_flat(model, encode_fn, sent_a, device, use_state, tok_obj)
        logp_b = score_sentence_flat(model, encode_fn, sent_b, device, use_state, tok_obj)

        if logp_target > logp_a:
            corr_a += 1
        cnt_a += 1

        if logp_target > logp_b:
            corr_b += 1
        cnt_b += 1

    acc_a = (corr_a / cnt_a) * 100 if cnt_a else 0.0
    acc_b = (corr_b / cnt_b) * 100 if cnt_b else 0.0
    total_corr = corr_a + corr_b
    total_cnt = cnt_a + cnt_b
    acc_ab = (total_corr / total_cnt) * 100 if total_cnt else 0.0

    return {
        "type_a": {"correct": corr_a, "total": cnt_a, "accuracy_pct": round(acc_a, 2)},
        "type_b": {"correct": corr_b, "total": cnt_b, "accuracy_pct": round(acc_b, 2)},
        "overall_ab": {"correct": total_corr, "total": total_cnt, "accuracy_pct": round(acc_ab, 2)},
    }


def evaluate_structure_pairs(
    model: nn.Module,
    struct_pairs_path: Path,
    encode_fn,
    tok_obj,
    use_state: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate structure minimal pairs (g1, g2, g3) on gold jsonl."""
    items = []
    with open(struct_pairs_path, "r", encoding="utf-8") as f:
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
            try:
                target_idx = words.index(target)
            except ValueError:
                continue

        logp_target = score_sentence_struct(model, encode_fn, words, device, use_state, tok_obj)

        dist_words = list(words)
        dist_words[target_idx] = distractor
        logp_dist = score_sentence_struct(model, encode_fn, dist_words, device, use_state, tok_obj)

        is_correct = 1 if logp_target > logp_dist else 0
        by_type[it["type"]].append(is_correct)

    results = {}
    tot_corr = 0
    tot_cnt = 0
    for t_name, scores in by_type.items():
        cnt = len(scores)
        corr = sum(scores)
        acc = (corr / cnt) * 100 if cnt > 0 else 0.0
        results[t_name] = {"correct": corr, "total": cnt, "accuracy_pct": round(acc, 2)}
        tot_corr += corr
        tot_cnt += cnt

    overall_acc = (tot_corr / tot_cnt) * 100 if tot_cnt > 0 else 0.0
    results["overall"] = {"correct": tot_corr, "total": tot_cnt, "accuracy_pct": round(overall_acc, 2)}
    return results


def benchmark_cpu_inference(
    model: nn.Module,
    words: List[str],
    encode_fn,
    tok_obj,
    use_state: bool,
    device: torch.device,
    n_words: int = 1000,
    n_repeats: int = 10,
) -> Dict[str, Any]:
    """Measure inference latency per 1,000 words on CPU."""
    eval_words = words[:n_words]
    is_rp = (
        tok_obj is not None
        and isinstance(getattr(tok_obj, "token_to_id", None), dict)
        and "[WORD_SEP]" in tok_obj.token_to_id
    )
    word_sep_id = tok_obj.token_to_id["[WORD_SEP]"] if is_rp else None

    if use_state and is_rp:
        states = compute_causal_states(eval_words)
        tok_ids = []
        tok_states = []
        tok_tools = []
        for i, w in enumerate(eval_words):
            s_id, t_id = states[i]
            w_toks = tok_obj.encode(w)
            if i > 0:
                tok_ids.append(word_sep_id)
                tok_states.append(s_id)
                tok_tools.append(t_id)
            for tid in w_toks:
                tok_ids.append(tid)
                tok_states.append(s_id)
                tok_tools.append(t_id)

        seq_len = 512
        chunks_tok = [tok_ids[i : i + seq_len] for i in range(0, len(tok_ids), seq_len)]
        chunks_s = [tok_states[i : i + seq_len] for i in range(0, len(tok_states), seq_len)]
        chunks_t = [tok_tools[i : i + seq_len] for i in range(0, len(tok_tools), seq_len)]

        tensors = []
        for ct, cs, ctool in zip(chunks_tok, chunks_s, chunks_t):
            if len(ct) > 0:
                tensors.append((
                    torch.tensor([ct], dtype=torch.long, device=device),
                    torch.tensor([cs], dtype=torch.long, device=device),
                    torch.tensor([ctool], dtype=torch.long, device=device),
                ))

        with torch.no_grad():
            for _ in range(3):
                for tinp, sinp, toolinp in tensors:
                    _ = model(tinp, state_ids=sinp, tool_ids=toolinp)

        timings = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            with torch.no_grad():
                for tinp, sinp, toolinp in tensors:
                    _ = model(tinp, state_ids=sinp, tool_ids=toolinp)
            timings.append(time.perf_counter() - t0)

    else:
        text = " ".join(eval_words)
        tok_ids = encode_fn(text)
        seq_len = 512
        chunks = [tok_ids[i : i + seq_len] for i in range(0, len(tok_ids), seq_len)]
        tensors = [torch.tensor([c], dtype=torch.long, device=device) for c in chunks if len(c) > 0]

        with torch.no_grad():
            for _ in range(3):
                for t in tensors:
                    _ = model(t)

        timings = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            with torch.no_grad():
                for t in tensors:
                    _ = model(t)
            timings.append(time.perf_counter() - t0)

    mean_sec = statistics.mean(timings)
    sd_sec = statistics.stdev(timings) if len(timings) > 1 else 0.0
    ms_per_1k = mean_sec * 1000.0

    return {
        "n_words": n_words,
        "n_repeats": n_repeats,
        "ms_per_1000_words": round(ms_per_1k, 2),
        "sd_ms": round(sd_sec * 1000.0, 2),
    }


def evaluate_checkpoint(
    checkpoint_path: Path,
    config_path: Path,
    dev_wiki_path: Path = Path("projects/arabic-lm/data/splits/dev_wiki.txt"),
    unseen_morph_path: Path = Path("projects/arabic-lm/results/unseen_morph_dev_v2.json"),
    rp_pairs_path: Path = Path("projects/arabic-lm/data/gold/rp_pairs_dev_v2.jsonl"),
    struct_pairs_path: Path = Path("projects/arabic-lm/data/gold/struct_pairs_dev.jsonl"),
    device_name: str = "cpu",
) -> Dict[str, Any]:
    """Run full evaluation suite for a single checkpoint."""
    device = torch.device(device_name)
    logger.info("Evaluating checkpoint: %s (config: %s)", checkpoint_path, config_path)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    arm_name = cfg.get("arm", checkpoint_path.parent.name)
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

    # 1. Dev BPC on first 200k words
    summary_path = checkpoint_path.parent / "summary.json"
    summary_data = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            summary_data = json.load(f)

    if "final_dev_bpc" in summary_data and summary_data["final_dev_bpc"] is not None:
        dev_bpc = summary_data["final_dev_bpc"]
        bpc_res = {"bpc": dev_bpc, "source": "summary.json"}
        logger.info("1/5: Dev BPC from summary.json: %.4f", dev_bpc)
    else:
        logger.info("1/5: Evaluating Dev BPC (200k words)...")
        dev_windows_200k = load_sentence_aware_windows(str(dev_wiki_path), max_words=200000, window_size=128)
        bpc_res = evaluate_dev_bpc(model, dev_windows_200k, encode_fn, tok_obj, use_state, use_aux, device)
        dev_bpc = bpc_res["bpc"]
        logger.info("Dev BPC: %.4f", dev_bpc)

    # 2. In-context Unseen Morph Dev v2 Group (i)
    logger.info("2/5: Evaluating In-Context Unseen BPW Group (i)...")
    all_dev_windows = load_sentence_aware_windows(str(dev_wiki_path), window_size=128)
    unseen_res = evaluate_unseen_group_i(model, all_dev_windows, unseen_morph_path, encode_fn, tok_obj, use_state, device)
    logger.info("Unseen BPW Group (i): %.4f (count: %d)", unseen_res["unseen_bpw"], unseen_res["unseen_count"])

    # 3. Minimal Pairs v2
    logger.info("3/5: Evaluating Minimal Pairs v2 (a + b)...")
    rp_pairs_res = evaluate_minimal_pairs_v2(model, rp_pairs_path, encode_fn, tok_obj, use_state, device)
    logger.info("Minimal Pairs v2: a=%.2f%%, b=%.2f%%, overall=%.2f%%",
                rp_pairs_res["type_a"]["accuracy_pct"],
                rp_pairs_res["type_b"]["accuracy_pct"],
                rp_pairs_res["overall_ab"]["accuracy_pct"])

    # 4. Structure Minimal Pairs
    logger.info("4/5: Evaluating Structure Minimal Pairs (g1, g2, g3)...")
    struct_res = evaluate_structure_pairs(model, struct_pairs_path, encode_fn, tok_obj, use_state, device)
    logger.info("Structure Pairs: g1=%.2f%%, g2=%.2f%%, g3=%.2f%%, overall=%.2f%%",
                struct_res["g1_al_gate"]["accuracy_pct"],
                struct_res["g2_gender_agreement"]["accuracy_pct"],
                struct_res["g3_jar_verb"]["accuracy_pct"],
                struct_res["overall"]["accuracy_pct"])

    # 5. CPU Inference latency
    logger.info("5/5: Benchmarking CPU inference latency (1,000 words)...")
    first_1k_words = [w for win in all_dev_windows for w in win][:1000]
    inf_res = benchmark_cpu_inference(model, first_1k_words, encode_fn, tok_obj, use_state, device)
    logger.info("Inference latency: %.2f ms / 1,000 words", inf_res["ms_per_1000_words"])

    results = {
        "arm": arm_name,
        "checkpoint": str(checkpoint_path),
        "dev_bpc": dev_bpc,
        "dev_bpc_details": bpc_res,
        "unseen_group_i": {
            "unseen_bpw": unseen_res["unseen_bpw"],
            "unseen_count": unseen_res["unseen_count"],
            "skipped": unseen_res["skipped"],
        },
        "rp_pairs_v2": rp_pairs_res,
        "struct_pairs": struct_res,
        "inference_latency": inf_res,
        # Keep occurrence bits for cross-arm common intersection computation
        "occurrence_bits": unseen_res["occurrence_bits"],
        "occurrence_words": unseen_res["occurrence_words"],
    }
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate Task 11 B2 Checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    results = evaluate_checkpoint(args.checkpoint, args.config, device_name=args.device)

    out_json = args.out_json if args.out_json else args.checkpoint.parent / "eval_b2.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info("Saved complete B2 evaluation to %s", out_json)

    # Task 11 R3: Write standardized unseen_occurrences.json strictly from Group (i) full dev eval
    occ_json = out_json.parent / "unseen_occurrences.json"
    with open(occ_json, "w", encoding="utf-8") as f:
        json.dump({
            "metadata": {
                "checkpoint": str(args.checkpoint),
                "unseen_count": results["unseen_group_i"]["unseen_count"],
                "unseen_bpw": results["unseen_group_i"]["unseen_bpw"],
                "skipped": results["unseen_group_i"]["skipped"],
            },
            "bits": results["occurrence_bits"],
            "words": results["occurrence_words"],
        }, f, ensure_ascii=False, indent=2)
    logger.info("Saved standardized unseen occurrences to %s (count: %d)",
                occ_json, results["unseen_group_i"]["unseen_count"])


if __name__ == "__main__":
    main()

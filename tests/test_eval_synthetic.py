"""Synthetic unit tests for evaluation logic and schemas (Task 08 - A4).

Replaces outcome-asserting tests with rigorous code tests:
1. score_sentence_flat / minimal pairs logic on a tiny synthetic GPTDecoder:
   Planted logits guarantee sentence A is more probable than sentence B.
   Verifies score_sentence_flat computes correct relative log-likelihoods.
2. T4 / T6 eval output schema validation:
   Validates result structure and field types (schema integrity) without asserting
   result directions or outcome thresholds.
"""

import sys
from pathlib import Path
import json
import torch
import torch.nn as nn
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.model import GPTDecoder, LMConfig
from eval_rp_pairs import score_sentence_flat


def test_eval_rp_pairs_planted_sentence():
    """Verify score_sentence_flat correctly ranks a planted-likely sentence over an unlikely one."""
    torch.manual_seed(42)
    device = torch.device("cpu")
    vocab_size = 10
    cfg = LMConfig(vocab_size=vocab_size, d_model=16, n_layers=1, n_heads=2, max_seq_len=32, tie_embeddings=False)
    model = GPTDecoder(cfg).to(device)
    model.eval()

    # Plant weights in lm_head to strongly favor token 2 after token 1, and heavily penalize token 3
    with torch.no_grad():
        # Ensure token 1 embedding is non-zero so hidden states carry signal
        model.tok_embeddings.weight.data.fill_(1.0)
        model.lm_head.weight.data.zero_()
        model.lm_head.weight.data[2].fill_(5.0)   # token 2 gets positive logits
        model.lm_head.weight.data[3].fill_(-5.0)  # token 3 gets negative logits

    # Dummy encode_fn mapping:
    # "target" -> [1, 2]
    # "distractor" -> [1, 3]
    token_map = {"target": [1, 2], "distractor": [1, 3]}

    def encode_fn(text: str):
        return token_map.get(text, [0, 0])

    log_p_target = score_sentence_flat(model, encode_fn, "target", device)
    log_p_distractor = score_sentence_flat(model, encode_fn, "distractor", device)

    assert log_p_target > log_p_distractor, (
        f"Expected planted target log_p ({log_p_target:.4f}) > distractor ({log_p_distractor:.4f})"
    )
    # The margin should be substantial
    assert (log_p_target - log_p_distractor) > 5.0, (
        f"Expected log_p difference > 5.0 nats, got {log_p_target - log_p_distractor:.4f}"
    )


def test_t4_t6_eval_schemas():
    """Verify evaluation schemas (keys and data types) without asserting result directions."""
    results_dir = SRC_DIR.parent / "results"

    # Schema check for T4 tree intensity eval if present
    t4_file = results_dir / "t4_tree_intensity_eval.json"
    if t4_file.exists():
        with open(t4_file, "r", encoding="utf-8") as f:
            t4_data = json.load(f)
        assert isinstance(t4_data, dict)
        for key in ["arm", "total_params", "non_embedding_params", "training_summary"]:
            assert key in t4_data, f"Missing expected key '{key}' in T4 eval schema"
        assert isinstance(t4_data["arm"], str)
        assert isinstance(t4_data["total_params"], int)
        assert isinstance(t4_data["training_summary"], dict)

    # Schema check for T6 summary if present
    t6_file = results_dir / "t6" / "eval_summary.json"
    if t6_file.exists():
        with open(t6_file, "r", encoding="utf-8") as f:
            t6_data = json.load(f)
        assert isinstance(t6_data, dict)
        for arm_name, metrics in t6_data.items():
            assert isinstance(arm_name, str)
            assert isinstance(metrics, dict)
            for m_key in ["arm", "total_params", "dev_bpc", "unseen_group_i_bpw"]:
                assert m_key in metrics, f"Missing key '{m_key}' in T6 eval for {arm_name}"
                assert isinstance(metrics[m_key], (int, float, str, dict))

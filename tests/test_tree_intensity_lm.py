"""Unit tests for Task 07-T4: Root Tree & Intensity Arm in WordPooledLM."""

import json
from pathlib import Path
import sys
import torch
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.pooled import PooledLMConfig, WordPooledLM

CONFIG_PATH = Path(__file__).resolve().parent.parent / "src" / "lm" / "configs" / "rp_pooled.json"
FEATS_PATH = Path(__file__).resolve().parent.parent / "data" / "meaning" / "root_branch_intensity_features.json"


@pytest.fixture
def tree_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)
    import dataclasses
    valid_keys = {f.name for f in dataclasses.fields(PooledLMConfig)}
    filtered_cfg = {k: v for k, v in cfg_dict.items() if k in valid_keys}
    filtered_cfg["root_mode"] = "tree_intensity"
    filtered_cfg["root_features_path"] = str(FEATS_PATH)
    return PooledLMConfig(**filtered_cfg)


def test_tree_intensity_init_and_shapes(tree_config):
    model = WordPooledLM(tree_config)
    assert model.root_mode == "tree_intensity"
    assert hasattr(model, "c1_embeddings")
    assert hasattr(model, "c1c2_embeddings")
    assert hasattr(model, "weight_embeddings")

    root_embs = model.get_root_embeddings()
    assert root_embs.shape == (WordPooledLM.N_ROOTS, tree_config.d_model)

    all_embs = model.get_all_embeddings()
    assert all_embs.shape == (model.total_vocab, tree_config.d_model)

    total_p, non_emb_p = model.count_params()
    assert total_p > non_emb_p


def test_tree_intensity_forward_and_backward(tree_config):
    model = WordPooledLM(tree_config)
    batch_size = 2
    num_words = 4
    max_toks = tree_config.max_tokens_per_word

    word_tokens = torch.randint(19, 100, (batch_size, num_words, max_toks))
    word_mask = torch.ones((batch_size, num_words, max_toks))
    targets = torch.randint(0, model.total_vocab, (batch_size, num_words, 1 + max_toks))
    target_mask = torch.ones_like(targets)

    logits, loss = model(word_tokens, word_mask, targets, target_mask)
    assert loss is not None
    assert loss.item() > 0.0

    loss.backward()

    # Check gradients
    assert model.c1_embeddings.weight.grad is not None
    assert model.c1c2_embeddings.weight.grad is not None
    assert model.weight_embeddings.weight.grad is not None


def test_novel_root_inference(tree_config):
    model = WordPooledLM(tree_config)
    novel_rep = model.embed_novel_root(["ح", "ز", "ق"])
    assert novel_rep.shape == (tree_config.d_model,)
    assert not torch.isnan(novel_rep).any()

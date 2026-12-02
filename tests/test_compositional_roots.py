"""Unit tests for Task 06-T2: Compositional Root Arm in WordPooledLM."""

import json
from pathlib import Path
import sys
import torch
import torch.nn as nn
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.pooled import PooledLMConfig, WordPooledLM

CONFIG_PATH = Path(__file__).resolve().parent.parent / "src" / "lm" / "configs" / "rp_pooled.json"
ROOT_FEATS_PATH = Path(__file__).resolve().parent.parent / "data" / "meaning" / "root_char_features.json"


@pytest.fixture
def comp_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)
    import dataclasses
    valid_keys = {f.name for f in dataclasses.fields(PooledLMConfig)}
    filtered_cfg = {k: v for k, v in cfg_dict.items() if k in valid_keys}
    filtered_cfg["root_mode"] = "compositional"
    filtered_cfg["root_features_path"] = str(ROOT_FEATS_PATH)
    filtered_cfg["root_residual_scale"] = 0.1
    return PooledLMConfig(**filtered_cfg)


def test_compositional_root_init_and_shapes(comp_config):
    model = WordPooledLM(comp_config)
    assert model.root_mode == "compositional"
    assert hasattr(model, "char_embeddings")
    assert hasattr(model, "root_pos_embeddings")
    assert hasattr(model, "root_proj")
    assert hasattr(model, "root_residuals")

    root_embs = model.get_root_embeddings()
    assert root_embs.shape == (WordPooledLM.N_ROOTS, comp_config.d_model)

    all_embs = model.get_all_embeddings()
    assert all_embs.shape == (model.total_vocab, comp_config.d_model)


def test_compositional_root_forward_and_backward(comp_config):
    model = WordPooledLM(comp_config)
    batch_size = 2
    num_words = 4
    max_toks = comp_config.max_tokens_per_word

    # Create dummy batch with root tokens (e.g. tid 20, 21)
    word_tokens = torch.randint(19, 100, (batch_size, num_words, max_toks))
    word_mask = torch.ones((batch_size, num_words, max_toks))
    targets = torch.randint(0, model.total_vocab, (batch_size, num_words, 1 + max_toks))
    target_mask = torch.ones_like(targets)

    logits, loss = model(word_tokens, word_mask, targets, target_mask)
    assert loss is not None
    assert loss.item() > 0

    loss.backward()
    # Check that gradients flowed into letter embeddings and proj
    assert model.char_embeddings.weight.grad is not None
    assert model.root_pos_embeddings.weight.grad is not None
    assert model.root_residuals.grad is not None


def test_embed_novel_root(comp_config):
    model = WordPooledLM(comp_config)
    # Test novel roots: e.g. ["خ", "ض", "م"] and rare ["ظ", "ف", "ر"]
    v_khdm = model.embed_novel_root(["خ", "ض", "م"])
    assert v_khdm.shape == (comp_config.d_model,)
    assert not torch.isnan(v_khdm).any()

    v_zfr = model.embed_novel_root(["ظ", "ف", "ر"])
    assert v_zfr.shape == (comp_config.d_model,)

    # Different roots must produce different vectors
    cos_sim = torch.cosine_similarity(v_khdm.unsqueeze(0), v_zfr.unsqueeze(0)).item()
    assert abs(cos_sim) < 0.99

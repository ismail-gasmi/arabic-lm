"""
Unit tests for Task 24 Trained Role and Case Tagger.
Covers data preparation, tensor batching, model shapes, loss calculation, and overfit sanity test.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest
import torch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
PROJECT_DIR = SRC_DIR.parent
DATA_DIR = PROJECT_DIR / "data" / "tagger"


def test_tagger_metadata_and_splits():
    meta_path = DATA_DIR / "tagger_meta.json"
    if not meta_path.exists():
        pytest.skip("tagger_meta.json not yet generated")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["splits"]["train"]["sentences"] == 2075
    assert meta["splits"]["dev"]["sentences"] == 909

    assert meta["vocabularies"]["role2id"] == 12
    assert meta["vocabularies"]["case2id"] == 4

    roles = meta["vocab_mappings"]["role2id"]
    expected_roles = [
        "فعل", "فاعل", "نائب فاعل", "مفعول به", "مبتدأ", "خبر",
        "مجرور", "مضاف إليه", "نعت", "معطوف", "أداة", "other"
    ]
    for r in expected_roles:
        assert r in roles

    cases = meta["vocab_mappings"]["case2id"]
    for c in ["Nom", "Acc", "Gen", "NO_CASE"]:
        assert c in cases


def test_tagger_word_fields():
    dev_path = DATA_DIR / "tagger_dev.json"
    if not dev_path.exists():
        pytest.skip("tagger_dev.json not yet generated")

    with open(dev_path, "r", encoding="utf-8") as f:
        dev_data = json.load(f)

    assert len(dev_data) == 909
    sample_sent = dev_data[0]
    assert "words" in sample_sent
    assert len(sample_sent["words"]) > 0

    required_fields = [
        "surface", "chars", "gold_role", "gold_case",
        "pos", "prc0", "prc1", "prc2", "enc0", "gen", "num", "stt",
        "reader_role", "reader_rule_id", "reader_case", "reader_conf",
        "clause_type", "clause_idx", "opener_type", "is_clause_opener"
    ]

    for w in sample_sent["words"][:10]:
        for field in required_fields:
            assert field in w, f"Missing field {field} in word: {w}"
        assert isinstance(w["chars"], list)
        assert isinstance(w["reader_conf"], (int, float))
        assert 0.0 <= w["reader_conf"] <= 1.0


def test_model_forward_and_shapes():
    import sys
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    from tagger.model import RoleTagger, build_tagger_config_from_meta, collate_tagger_batch

    meta_path = DATA_DIR / "tagger_meta.json"
    train_path = DATA_DIR / "tagger_train.json"
    if not meta_path.exists() or not train_path.exists():
        pytest.skip("Data not ready")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(train_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)

    batch = collate_tagger_batch(train_data[:3], meta)
    config = build_tagger_config_from_meta(meta, use_reader_features=True)
    model = RoleTagger(config)
    model.eval()

    with torch.no_grad():
        out = model(
            char_ids=batch["char_ids"],
            char_mask=batch["char_mask"],
            cat_features=batch["cat_features"],
            cont_features=batch["cont_features"],
            word_mask=batch["word_mask"],
            gold_roles=batch["gold_roles"],
            gold_cases=batch["gold_cases"],
        )

    b, s = batch["word_mask"].shape
    assert out["role_logits"].shape == (b, s, 12)
    assert out["case_logits"].shape == (b, s, 4)
    assert "loss" in out
    assert out["loss"].item() > 0.0


def test_model_backward_and_ablation():
    import sys
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    from tagger.model import RoleTagger, build_tagger_config_from_meta, collate_tagger_batch

    meta_path = DATA_DIR / "tagger_meta.json"
    train_path = DATA_DIR / "tagger_train.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(train_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)

    batch = collate_tagger_batch(train_data[:2], meta)
    # Test ablation model without reader features
    config_no_reader = build_tagger_config_from_meta(meta, use_reader_features=False)
    model = RoleTagger(config_no_reader)
    model.train()

    out = model(
        char_ids=batch["char_ids"],
        char_mask=batch["char_mask"],
        cat_features=batch["cat_features"],
        cont_features=batch["cont_features"],
        word_mask=batch["word_mask"],
        gold_roles=batch["gold_roles"],
        gold_cases=batch["gold_cases"],
    )

    loss = out["loss"]
    loss.backward()

    # Check gradients
    assert model.word_bilstm.weight_ih_l0.grad is not None
    assert model.role_head[0].weight.grad is not None
    assert model.case_head[0].weight.grad is not None


def test_overfit_four_sentences():
    import sys
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    from tagger.model import RoleTagger, build_tagger_config_from_meta, collate_tagger_batch

    meta_path = DATA_DIR / "tagger_meta.json"
    train_path = DATA_DIR / "tagger_train.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(train_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)

    torch.manual_seed(42)
    sub_batch = collate_tagger_batch(train_data[:4], meta)
    config = build_tagger_config_from_meta(meta, use_reader_features=True)
    config.dropout = 0.0  # zero dropout for clean overfit test
    model = RoleTagger(config)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    initial_loss = None
    for epoch in range(45):
        optimizer.zero_grad()
        out = model(
            char_ids=sub_batch["char_ids"],
            char_mask=sub_batch["char_mask"],
            cat_features=sub_batch["cat_features"],
            cont_features=sub_batch["cont_features"],
            word_mask=sub_batch["word_mask"],
            gold_roles=sub_batch["gold_roles"],
            gold_cases=sub_batch["gold_cases"],
        )
        loss = out["loss"]
        if initial_loss is None:
            initial_loss = loss.item()
        loss.backward()
        optimizer.step()

    final_loss = loss.item()
    # Loss should drop by at least 85%
    assert final_loss < 0.15 * initial_loss, f"Loss did not overfit: {initial_loss:.4f} -> {final_loss:.4f}"

    # Accuracy on overfit sentences
    model.eval()
    with torch.no_grad():
        out = model(
            char_ids=sub_batch["char_ids"],
            char_mask=sub_batch["char_mask"],
            cat_features=sub_batch["cat_features"],
            cont_features=sub_batch["cont_features"],
            word_mask=sub_batch["word_mask"],
        )
    pred_roles = out["role_logits"].argmax(dim=-1)
    gold_roles = sub_batch["gold_roles"]
    mask = sub_batch["word_mask"]
    role_acc = (pred_roles[mask] == gold_roles[mask]).float().mean().item()
    assert role_acc > 0.95, f"Overfit role accuracy {role_acc:.2%} is below 95%"


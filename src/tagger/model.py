"""
Task 24 Step T2: Trained Role and Case Tagger Model Architecture.

Architecture:
- Word-level input:
  - Character BiLSTM encoder per word (surface characters).
  - Embeddings for CAMeL morphological features (pos, prc0/1/2, enc0, gen, num, stt).
  - Embeddings for Rule-Reader structural features (reader_role, reader_rule_id, reader_case, reader_conf).
  - Embeddings for clause/opener context (clause_type, opener_type, is_clause_opener).
- Sentence-level encoder:
  - 2-layer bidirectional LSTM over the word representation sequence.
- Dual classification heads:
  - Role head: 12 syntactic role classes (ud_roles.py).
  - Case head: 4 syntactic case classes (Nom, Acc, Gen, NO_CASE).
- Modular ablation support:
  - use_reader_features: bool (True for standard hybrid, False for ablation in T3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


@dataclass
class RoleTaggerConfig:
    # Vocabularies
    char_vocab_size: int = 75
    pos_vocab_size: int = 35
    prc0_vocab_size: int = 10
    prc1_vocab_size: int = 15
    prc2_vocab_size: int = 12
    enc0_vocab_size: int = 40
    gen_vocab_size: int = 10
    num_vocab_size: int = 10
    stt_vocab_size: int = 10
    reader_role_vocab_size: int = 15
    reader_case_vocab_size: int = 8
    rule_vocab_size: int = 20
    clause_type_vocab_size: int = 6
    opener_type_vocab_size: int = 25
    num_roles: int = 12
    num_cases: int = 4

    # Embedding Dimensions
    char_emb_dim: int = 32
    char_hidden_dim: int = 32  # bidirectional -> 64 output
    pos_emb_dim: int = 16
    prc0_emb_dim: int = 4
    prc1_emb_dim: int = 4
    prc2_emb_dim: int = 4
    enc0_emb_dim: int = 8
    gen_emb_dim: int = 4
    num_emb_dim: int = 4
    stt_emb_dim: int = 4
    reader_role_emb_dim: int = 8
    reader_case_emb_dim: int = 4
    rule_emb_dim: int = 8
    clause_type_emb_dim: int = 4
    opener_type_emb_dim: int = 8

    # Sentence BiLSTM
    word_hidden_dim: int = 128  # bidirectional -> 256 output
    num_word_layers: int = 2
    dropout: float = 0.2

    # Flags
    use_reader_features: bool = True

    def get_word_input_dim(self) -> int:
        dim = (
            2 * self.char_hidden_dim  # char BiLSTM
            + self.pos_emb_dim
            + self.prc0_emb_dim
            + self.prc1_emb_dim
            + self.prc2_emb_dim
            + self.enc0_emb_dim
            + self.gen_emb_dim
            + self.num_emb_dim
            + self.stt_emb_dim
            + self.clause_type_emb_dim
            + self.opener_type_emb_dim
            + 1  # is_clause_opener
        )
        if self.use_reader_features:
            dim += (
                self.reader_role_emb_dim
                + self.reader_case_emb_dim
                + self.rule_emb_dim
                + 1  # reader_conf
            )
        return dim


class CharBiLSTMEncoder(nn.Module):
    """Encodes character sequences of surface words into fixed-length vectors."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.bilstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=True)

    def forward(self, char_ids: torch.Tensor, char_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
          char_ids: (B, S, max_word_len)
          char_mask: (B, S, max_word_len) bool tensor
        Returns:
          word_char_repr: (B, S, 2 * hidden_dim)
        """
        b, s, w = char_ids.shape
        flat_ids = char_ids.view(b * s, w)
        flat_mask = char_mask.view(b * s, w)

        # Compute lengths per word
        lengths = flat_mask.sum(dim=1).clamp(min=1).cpu()

        embs = self.embedding(flat_ids)  # (b*s, w, emb_dim)
        packed = nn.utils.rnn.pack_padded_sequence(
            embs, lengths, batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.bilstm(packed)
        # h_n shape: (2, b*s, hidden_dim)
        # Concatenate forward and backward final hidden states
        h_out = torch.cat([h_n[0], h_n[1]], dim=-1)  # (b*s, 2*hidden_dim)
        return h_out.view(b, s, -1)


class RoleTagger(nn.Module):
    """Dual-head syntactic role and case tagger for Arabic surface words."""

    def __init__(self, config: RoleTaggerConfig):
        super().__init__()
        self.config = config

        # 1. Character encoder
        self.char_encoder = CharBiLSTMEncoder(
            vocab_size=config.char_vocab_size,
            emb_dim=config.char_emb_dim,
            hidden_dim=config.char_hidden_dim,
        )

        # 2. CAMeL feature embeddings
        self.pos_emb = nn.Embedding(config.pos_vocab_size, config.pos_emb_dim, padding_idx=0)
        self.prc0_emb = nn.Embedding(config.prc0_vocab_size, config.prc0_emb_dim, padding_idx=0)
        self.prc1_emb = nn.Embedding(config.prc1_vocab_size, config.prc1_emb_dim, padding_idx=0)
        self.prc2_emb = nn.Embedding(config.prc2_vocab_size, config.prc2_emb_dim, padding_idx=0)
        self.enc0_emb = nn.Embedding(config.enc0_vocab_size, config.enc0_emb_dim, padding_idx=0)
        self.gen_emb = nn.Embedding(config.gen_vocab_size, config.gen_emb_dim, padding_idx=0)
        self.num_emb = nn.Embedding(config.num_vocab_size, config.num_emb_dim, padding_idx=0)
        self.stt_emb = nn.Embedding(config.stt_vocab_size, config.stt_emb_dim, padding_idx=0)

        # 3. Context embeddings
        self.clause_type_emb = nn.Embedding(config.clause_type_vocab_size, config.clause_type_emb_dim, padding_idx=0)
        self.opener_type_emb = nn.Embedding(config.opener_type_vocab_size, config.opener_type_emb_dim, padding_idx=0)

        # 4. Reader feature embeddings (optional)
        if config.use_reader_features:
            self.reader_role_emb = nn.Embedding(config.reader_role_vocab_size, config.reader_role_emb_dim, padding_idx=0)
            self.reader_case_emb = nn.Embedding(config.reader_case_vocab_size, config.reader_case_emb_dim, padding_idx=0)
            self.rule_emb = nn.Embedding(config.rule_vocab_size, config.rule_emb_dim, padding_idx=0)

        # 5. Sentence-level BiLSTM
        word_input_dim = config.get_word_input_dim()
        self.word_bilstm = nn.LSTM(
            input_size=word_input_dim,
            hidden_size=config.word_hidden_dim,
            num_layers=config.num_word_layers,
            bidirectional=True,
            batch_first=True,
            dropout=config.dropout if config.num_word_layers > 1 else 0.0,
        )

        hidden_out_dim = 2 * config.word_hidden_dim

        # 6. Classification Heads
        self.role_head = nn.Sequential(
            nn.Linear(hidden_out_dim, 128),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(128, config.num_roles),
        )

        self.case_head = nn.Sequential(
            nn.Linear(hidden_out_dim, 64),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(64, config.num_cases),
        )

        self.loss_role_fn = nn.CrossEntropyLoss(ignore_index=-100)
        self.loss_case_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(
        self,
        char_ids: torch.Tensor,
        char_mask: torch.Tensor,
        cat_features: Dict[str, torch.Tensor],
        cont_features: Dict[str, torch.Tensor],
        word_mask: torch.Tensor,
        gold_roles: Optional[torch.Tensor] = None,
        gold_cases: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Args:
          char_ids: (B, S, max_word_len)
          char_mask: (B, S, max_word_len) bool
          cat_features: Dict of feature name -> (B, S)
          cont_features: Dict of feature name -> (B, S, 1)
          word_mask: (B, S) bool
          gold_roles: (B, S) long, ignore_index=-100
          gold_cases: (B, S) long, ignore_index=-100
        """
        char_repr = self.char_encoder(char_ids, char_mask)  # (B, S, 2*char_hidden)

        # Categorical embeddings
        feat_tensors = [
            char_repr,
            self.pos_emb(cat_features["pos"]),
            self.prc0_emb(cat_features["prc0"]),
            self.prc1_emb(cat_features["prc1"]),
            self.prc2_emb(cat_features["prc2"]),
            self.enc0_emb(cat_features["enc0"]),
            self.gen_emb(cat_features["gen"]),
            self.num_emb(cat_features["num"]),
            self.stt_emb(cat_features["stt"]),
            self.clause_type_emb(cat_features["clause_type"]),
            self.opener_type_emb(cat_features["opener_type"]),
            cont_features["is_clause_opener"],
        ]

        if self.config.use_reader_features:
            feat_tensors.extend([
                self.reader_role_emb(cat_features["reader_role"]),
                self.reader_case_emb(cat_features["reader_case"]),
                self.rule_emb(cat_features["reader_rule_id"]),
                cont_features["reader_conf"],
            ])

        word_input = torch.cat(feat_tensors, dim=-1)  # (B, S, word_input_dim)

        # Sentence BiLSTM with pack_padded_sequence
        lengths = word_mask.sum(dim=1).clamp(min=1).cpu()
        packed_input = nn.utils.rnn.pack_padded_sequence(
            word_input, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.word_bilstm(packed_input)
        word_out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)

        # If batch seq_len differs due to padding
        if word_out.size(1) < word_mask.size(1):
            pad_len = word_mask.size(1) - word_out.size(1)
            word_out = F.pad(word_out, (0, 0, 0, pad_len))

        role_logits = self.role_head(word_out)  # (B, S, num_roles)
        case_logits = self.case_head(word_out)  # (B, S, num_cases)

        res: Dict[str, Any] = {
            "role_logits": role_logits,
            "case_logits": case_logits,
        }

        if gold_roles is not None and gold_cases is not None:
            # Flatten for loss
            loss_role = self.loss_role_fn(role_logits.view(-1, self.config.num_roles), gold_roles.view(-1))
            loss_case = self.loss_case_fn(case_logits.view(-1, self.config.num_cases), gold_cases.view(-1))
            total_loss = loss_role + loss_case
            res["loss_role"] = loss_role
            res["loss_case"] = loss_case
            res["loss"] = total_loss

        return res


class TaggerDataset(Dataset):
    """Dataset converting JSON sentence records into tensor batches."""

    def __init__(self, data: List[Dict[str, Any]], meta: Dict[str, Any]):
        self.data = data
        self.vocab = meta["vocab_mappings"]
        self.char2id = self.vocab["char2id"]
        self.role2id = self.vocab["role2id"]
        self.case2id = self.vocab["case2id"]
        self.pos2id = self.vocab["pos2id"]
        self.prc02id = self.vocab["prc02id"]
        self.prc12id = self.vocab["prc12id"]
        self.prc22id = self.vocab["prc22id"]
        self.enc02id = self.vocab["enc02id"]
        self.gen2id = self.vocab["gen2id"]
        self.num2id = self.vocab["num2id"]
        self.stt2id = self.vocab["stt2id"]
        self.reader_role2id = self.vocab["reader_role2id"]
        self.reader_case2id = self.vocab["reader_case2id"]
        self.rule2id = self.vocab["rule2id"]
        self.clause_type2id = self.vocab["clause_type2id"]
        self.opener_type2id = self.vocab["opener_type2id"]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sent = self.data[idx]
        return sent


def collate_tagger_batch(batch: List[Dict[str, Any]], meta: Dict[str, Any]) -> Dict[str, Any]:
    """Collates a list of sentence dicts into padded tensor batch."""
    vocab = meta["vocab_mappings"]
    char2id = vocab["char2id"]
    role2id = vocab["role2id"]
    case2id = vocab["case2id"]
    pos2id = vocab["pos2id"]
    prc02id = vocab["prc02id"]
    prc12id = vocab["prc12id"]
    prc22id = vocab["prc22id"]
    enc02id = vocab["enc02id"]
    gen2id = vocab["gen2id"]
    num2id = vocab["num2id"]
    stt2id = vocab["stt2id"]
    reader_role2id = vocab["reader_role2id"]
    reader_case2id = vocab["reader_case2id"]
    rule2id = vocab["rule2id"]
    clause_type2id = vocab["clause_type2id"]
    opener_type2id = vocab["opener_type2id"]

    batch_size = len(batch)
    lengths = [len(s["words"]) for s in batch]
    max_seq_len = max(lengths)
    max_word_len = max(max(len(w["chars"]) for w in s["words"]) for s in batch)
    max_word_len = max(1, max_word_len)

    char_ids = torch.zeros(batch_size, max_seq_len, max_word_len, dtype=torch.long)
    char_mask = torch.zeros(batch_size, max_seq_len, max_word_len, dtype=torch.bool)
    word_mask = torch.zeros(batch_size, max_seq_len, dtype=torch.bool)

    gold_roles = torch.full((batch_size, max_seq_len), -100, dtype=torch.long)
    gold_cases = torch.full((batch_size, max_seq_len), -100, dtype=torch.long)

    cat_keys = [
        "pos", "prc0", "prc1", "prc2", "enc0", "gen", "num", "stt",
        "clause_type", "opener_type", "reader_role", "reader_case", "reader_rule_id"
    ]
    cat_tensors = {k: torch.zeros(batch_size, max_seq_len, dtype=torch.long) for k in cat_keys}
    is_opener = torch.zeros(batch_size, max_seq_len, 1, dtype=torch.float32)
    reader_conf = torch.zeros(batch_size, max_seq_len, 1, dtype=torch.float32)

    for b_idx, sent in enumerate(batch):
        for w_idx, w in enumerate(sent["words"]):
            word_mask[b_idx, w_idx] = True
            chars = w["chars"]
            for c_idx, c in enumerate(chars):
                char_ids[b_idx, w_idx, c_idx] = char2id.get(c, 1)
                char_mask[b_idx, w_idx, c_idx] = True

            gold_roles[b_idx, w_idx] = role2id.get(w["gold_role"], role2id.get("other", 0))
            gold_cases[b_idx, w_idx] = case2id.get(w["gold_case"], case2id.get("NO_CASE", 0))

            cat_tensors["pos"][b_idx, w_idx] = pos2id.get(w["pos"], 0)
            cat_tensors["prc0"][b_idx, w_idx] = prc02id.get(w["prc0"], 0)
            cat_tensors["prc1"][b_idx, w_idx] = prc12id.get(w["prc1"], 0)
            cat_tensors["prc2"][b_idx, w_idx] = prc22id.get(w["prc2"], 0)
            cat_tensors["enc0"][b_idx, w_idx] = enc02id.get(w["enc0"], 0)
            cat_tensors["gen"][b_idx, w_idx] = gen2id.get(w["gen"], 0)
            cat_tensors["num"][b_idx, w_idx] = num2id.get(w["num"], 0)
            cat_tensors["stt"][b_idx, w_idx] = stt2id.get(w["stt"], 0)
            cat_tensors["clause_type"][b_idx, w_idx] = clause_type2id.get(w["clause_type"], 0)
            cat_tensors["opener_type"][b_idx, w_idx] = opener_type2id.get(w["opener_type"], 0)

            cat_tensors["reader_role"][b_idx, w_idx] = reader_role2id.get(w["reader_role"], 0)
            cat_tensors["reader_case"][b_idx, w_idx] = reader_case2id.get(w["reader_case"], 0)
            cat_tensors["reader_rule_id"][b_idx, w_idx] = rule2id.get(w["reader_rule_id"], 0)

            is_opener[b_idx, w_idx, 0] = float(w["is_clause_opener"])
            reader_conf[b_idx, w_idx, 0] = float(w["reader_conf"])

    return {
        "char_ids": char_ids,
        "char_mask": char_mask,
        "word_mask": word_mask,
        "cat_features": cat_tensors,
        "cont_features": {
            "is_clause_opener": is_opener,
            "reader_conf": reader_conf,
        },
        "gold_roles": gold_roles,
        "gold_cases": gold_cases,
    }


def build_tagger_config_from_meta(meta: Dict[str, Any], use_reader_features: bool = True) -> RoleTaggerConfig:
    """Builds a RoleTaggerConfig with vocabulary sizes extracted from metadata."""
    vocabs = meta["vocabularies"]
    return RoleTaggerConfig(
        char_vocab_size=vocabs["char2id"] + 5,
        pos_vocab_size=vocabs["pos2id"] + 5,
        prc0_vocab_size=vocabs["prc02id"] + 5,
        prc1_vocab_size=vocabs["prc12id"] + 5,
        prc2_vocab_size=vocabs["prc22id"] + 5,
        enc0_vocab_size=vocabs["enc02id"] + 5,
        gen_vocab_size=vocabs["gen2id"] + 5,
        num_vocab_size=vocabs["num2id"] + 5,
        stt_vocab_size=vocabs["stt2id"] + 5,
        reader_role_vocab_size=vocabs["reader_role2id"] + 5,
        reader_case_vocab_size=vocabs["reader_case2id"] + 5,
        rule_vocab_size=vocabs["rule2id"] + 5,
        clause_type_vocab_size=vocabs["clause_type2id"] + 5,
        opener_type_vocab_size=vocabs["opener_type2id"] + 5,
        num_roles=vocabs["role2id"],
        num_cases=vocabs["case2id"],
        use_reader_features=use_reader_features,
    )

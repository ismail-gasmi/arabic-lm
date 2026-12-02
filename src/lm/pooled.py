"""Word-Pooled Language Model (MEGABYTE-style Hierarchical Decoder).

Task 03 - T3 and Task 04 - T6:
Word-pooled model with structured pattern representations:
- Arm A: pattern = one free embedding (pattern_mode = "free").
- Arm B: pattern = sum of learned FEATURE vectors (form, role, shift) + small residual (pattern_mode = "features").
- Arm C: pattern as operator: stem vector = (I + low-rank U_p V_p) applied to root vector (pattern_mode = "operator").
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from lm.model import DecoderBlock, LMConfig, RMSNorm


@dataclass
class PooledLMConfig(LMConfig):
    max_tokens_per_word: int = 8
    n_local_layers: int = 1
    pattern_mode: str = "free"  # "free" (Arm A), "features" (Arm B), "operator" (Arm C)
    pattern_features_path: Optional[str] = "projects/arabic-lm/data/pattern_features.json"
    operator_rank: int = 8
    residual_scale: float = 0.1
    root_mode: str = "free"  # "free" or "compositional"
    root_features_path: Optional[str] = "projects/arabic-lm/data/meaning/root_char_features.json"
    root_residual_scale: float = 0.1


class WordPooledLM(nn.Module):
    """Hierarchical Language Model with Word-Level Pooling, Compositional Roots, and Structured Patterns."""

    ROOT_START_ID: int = 19
    ROOT_END_ID: int = 3760
    N_ROOTS: int = 3741
    PAT_START_ID: int = 3760
    PAT_END_ID: int = 6540
    N_PATTERNS: int = 2780

    def __init__(self, config: PooledLMConfig):
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.max_tokens_per_word = config.max_tokens_per_word
        self.pattern_mode = getattr(config, "pattern_mode", "free")
        self.root_mode = getattr(config, "root_mode", "free")
        self.root_residual_scale = getattr(config, "root_residual_scale", 0.1)

        # EOW (End of Word) is assigned a dedicated special token index
        self.eow_token_id = config.vocab_size  # index right after standard vocab
        self.total_vocab = config.vocab_size + 1

        # Token embeddings
        self.tok_embeddings = nn.Embedding(self.total_vocab, config.d_model)

        # Slot embeddings per position in the word (0 to 7)
        self.slot_embeddings = nn.Embedding(self.max_tokens_per_word, config.d_model)

        # Start of sequence embedding for global decoder
        self.start_word_emb = nn.Parameter(torch.randn(1, 1, config.d_model) * 0.02)

        # Global Decoder (over word representations)
        self.global_blocks = nn.ModuleList([DecoderBlock(config) for _ in range(config.n_layers)])
        self.global_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        # Local Decoder (1-layer transformer over word tokens)
        self.local_blocks = nn.ModuleList([DecoderBlock(config) for _ in range(config.n_local_layers)])
        self.local_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        # Output projection
        self.lm_head = nn.Linear(config.d_model, self.total_vocab, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        # Compositional root representation
        if self.root_mode == "compositional":
            rf_path = Path(getattr(config, "root_features_path", "projects/arabic-lm/data/meaning/root_char_features.json"))
            if not rf_path.exists():
                raise FileNotFoundError(f"Root features file not found: {rf_path}")
            with open(rf_path, "r", encoding="utf-8") as f:
                rf_data = json.load(f)

            self.char_to_id = rf_data["char_to_id"]
            self.n_chars = rf_data["n_chars"]
            self.max_radicals = rf_data["max_radicals"]

            self.char_embeddings = nn.Embedding(self.n_chars, config.d_model, padding_idx=0)
            self.root_pos_embeddings = nn.Embedding(self.max_radicals, config.d_model)

            root_char_ids = torch.zeros((self.N_ROOTS, self.max_radicals), dtype=torch.long)
            root_char_mask = torch.zeros((self.N_ROOTS, self.max_radicals, 1), dtype=torch.float32)

            for tid_str, r_info in rf_data["roots_by_id"].items():
                tid = int(tid_str)
                if self.ROOT_START_ID <= tid < self.ROOT_END_ID:
                    ridx = tid - self.ROOT_START_ID
                    c_ids = r_info["char_ids"]
                    root_char_ids[ridx] = torch.tensor(c_ids, dtype=torch.long)
                    for pos_idx, cid in enumerate(c_ids):
                        if cid > 0:
                            root_char_mask[ridx, pos_idx, 0] = 1.0

            self.register_buffer("root_char_ids", root_char_ids)
            self.register_buffer("root_char_mask", root_char_mask)

            self.root_proj = nn.Sequential(
                nn.Linear(config.d_model, config.d_model),
                nn.GELU(),
                nn.Linear(config.d_model, config.d_model),
            )
            self.root_residuals = nn.Parameter(torch.randn(self.N_ROOTS, config.d_model) * 0.02)

        # Root representation: tree branches + sound intensity
        if self.root_mode == "tree_intensity":
            rf_path = Path(getattr(config, "root_features_path", "projects/arabic-lm/data/meaning/root_branch_intensity_features.json"))
            if not rf_path.exists():
                raise FileNotFoundError(f"Root branch features file not found: {rf_path}")
            with open(rf_path, "r", encoding="utf-8") as f:
                rf_data = json.load(f)

            self.c1_to_id = rf_data["c1_to_id"]
            self.c1c2_to_id = rf_data["c1c2_to_id"]
            self.n_c1 = rf_data["n_c1"]
            self.n_c1c2 = rf_data["n_c1c2"]
            self.max_weight = rf_data["max_weight"]

            self.c1_embeddings = nn.Embedding(self.n_c1, config.d_model, padding_idx=0)
            self.c1c2_embeddings = nn.Embedding(self.n_c1c2, config.d_model, padding_idx=0)
            self.weight_embeddings = nn.Embedding(self.max_weight + 1, config.d_model)

            root_c1_ids = torch.zeros(self.N_ROOTS, dtype=torch.long)
            root_c1c2_ids = torch.zeros(self.N_ROOTS, dtype=torch.long)
            root_weights = torch.zeros(self.N_ROOTS, dtype=torch.long)

            for tid_str, r_info in rf_data["roots_by_id"].items():
                tid = int(tid_str)
                if self.ROOT_START_ID <= tid < self.ROOT_END_ID:
                    ridx = tid - self.ROOT_START_ID
                    root_c1_ids[ridx] = r_info["c1_id"]
                    root_c1c2_ids[ridx] = r_info["c1c2_id"]
                    root_weights[ridx] = r_info["weight"]

            self.register_buffer("root_c1_ids", root_c1_ids)
            self.register_buffer("root_c1c2_ids", root_c1c2_ids)
            self.register_buffer("root_weights", root_weights)

        # Structured pattern representations for Arm B and Arm C
        if self.pattern_mode in ("features", "operator"):
            feat_path = Path(config.pattern_features_path) if config.pattern_features_path else Path("projects/arabic-lm/data/pattern_features.json")
            if not feat_path.exists():
                raise FileNotFoundError(f"Pattern features file not found: {feat_path}")

            with open(feat_path, "r", encoding="utf-8") as f:
                feat_data = json.load(f)

            meta = feat_data["metadata"]
            self.n_forms = meta["n_forms"]
            self.n_roles = meta["n_roles"]
            self.n_shifts = meta["n_shifts"]

            # Build buffer for pattern indices [form_id, role_id, shift_id]
            pat_feats = torch.zeros((self.N_PATTERNS, 3), dtype=torch.long)
            feats_by_id = feat_data["features_by_id"]
            for tid_str, f_vals in feats_by_id.items():
                tid = int(tid_str)
                if self.PAT_START_ID <= tid < self.PAT_END_ID:
                    pat_idx = tid - self.PAT_START_ID
                    pat_feats[pat_idx] = torch.tensor(f_vals, dtype=torch.long)

            self.register_buffer("pat_features", pat_feats)

            self.form_embeddings = nn.Embedding(self.n_forms, config.d_model)
            self.role_embeddings = nn.Embedding(self.n_roles, config.d_model)
            self.shift_embeddings = nn.Embedding(self.n_shifts, config.d_model)
            self.pattern_residuals = nn.Parameter(torch.randn(self.N_PATTERNS, config.d_model) * 0.02)
            self.residual_scale = config.residual_scale

        if self.pattern_mode == "operator":
            self.operator_rank = config.operator_rank
            self.op_u = nn.Linear(config.d_model, config.d_model * self.operator_rank, bias=False)
            self.op_v = nn.Linear(config.d_model, config.d_model * self.operator_rank, bias=False)
            self.op_b = nn.Linear(config.d_model, config.d_model, bias=True)

            nn.init.normal_(self.op_u.weight, std=0.01)
            nn.init.normal_(self.op_v.weight, std=0.01)
            nn.init.zeros_(self.op_b.bias)

        # Counter for words truncated because len > max_tokens_per_word
        self.truncated_word_count = 0

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def get_pattern_embeddings(self) -> torch.Tensor:
        """Compute structured pattern embeddings for all patterns in vocabulary."""
        e_form = self.form_embeddings(self.pat_features[:, 0])
        e_role = self.role_embeddings(self.pat_features[:, 1])
        e_shift = self.shift_embeddings(self.pat_features[:, 2])
        return e_form + e_role + e_shift + self.residual_scale * self.pattern_residuals

    def get_root_embeddings(self) -> torch.Tensor:
        """Compute root embeddings."""
        if self.root_mode == "compositional":
            c_embs = self.char_embeddings(self.root_char_ids)  # (N_ROOTS, max_rads, d_model)
            pos_ids = torch.arange(self.max_radicals, device=self.root_char_ids.device)
            pos_embs = self.root_pos_embeddings(pos_ids).unsqueeze(0)  # (1, max_rads, d_model)

            char_pos = (c_embs + pos_embs) * self.root_char_mask
            sum_chars = char_pos.sum(dim=1)  # (N_ROOTS, d_model)
            h_comp = self.root_proj(sum_chars) + sum_chars

            return h_comp + self.root_residual_scale * self.root_residuals
        elif self.root_mode == "tree_intensity":
            v_free = self.tok_embeddings.weight[self.ROOT_START_ID : self.ROOT_END_ID]
            e_c1 = self.c1_embeddings(self.root_c1_ids)
            e_c1c2 = self.c1c2_embeddings(self.root_c1c2_ids)
            e_w = self.weight_embeddings(self.root_weights)
            return v_free + e_c1 + e_c1c2 + e_w
        else:
            return self.tok_embeddings.weight[self.ROOT_START_ID : self.ROOT_END_ID]

    def embed_novel_root(self, radical_chars: List[str]) -> torch.Tensor:
        """Compute representation for an arbitrary/unseen root from radical characters."""
        if self.root_mode == "compositional":
            device = next(self.parameters()).device
            c_ids = [self.char_to_id.get(c, 0) for c in radical_chars][: self.max_radicals]
            pad_ids = c_ids + [0] * (self.max_radicals - len(c_ids))
            t_ids = torch.tensor(pad_ids, dtype=torch.long, device=device).unsqueeze(0)
            mask = torch.tensor([1.0 if cid > 0 else 0.0 for cid in pad_ids], dtype=torch.float32, device=device).view(1, -1, 1)

            c_embs = self.char_embeddings(t_ids)
            pos_ids = torch.arange(self.max_radicals, device=device).unsqueeze(0)
            pos_embs = self.root_pos_embeddings(pos_ids)

            char_pos = (c_embs + pos_embs) * mask
            sum_chars = char_pos.sum(dim=1)
            h_comp = self.root_proj(sum_chars) + sum_chars
            return h_comp.squeeze(0)
        elif self.root_mode == "tree_intensity":
            device = next(self.parameters()).device
            c1 = radical_chars[0] if len(radical_chars) >= 1 else "#"
            c1c2 = f"{radical_chars[0]}.{radical_chars[1]}" if len(radical_chars) >= 2 else f"{c1}.#"
            from letter_classes import compute_phonetic_weight
            w = compute_phonetic_weight(".".join(radical_chars))
            w = min(max(w, 0), self.max_weight)

            c1_id = self.c1_to_id.get(c1, 0)
            c1c2_id = self.c1c2_to_id.get(c1c2, 0)

            t_c1 = torch.tensor([c1_id], dtype=torch.long, device=device)
            t_c1c2 = torch.tensor([c1c2_id], dtype=torch.long, device=device)
            t_w = torch.tensor([w], dtype=torch.long, device=device)

            e_c1 = self.c1_embeddings(t_c1).squeeze(0)
            e_c1c2 = self.c1c2_embeddings(t_c1c2).squeeze(0)
            e_w = self.weight_embeddings(t_w).squeeze(0)

            v_free_mean = self.tok_embeddings.weight[self.ROOT_START_ID : self.ROOT_END_ID].mean(dim=0)
            return v_free_mean + e_c1 + e_c1c2 + e_w
        else:
            return self.tok_embeddings.weight[self.ROOT_START_ID : self.ROOT_END_ID].mean(dim=0)

    def get_all_embeddings(self) -> torch.Tensor:
        """Return the effective embedding weight matrix (total_vocab, d_model)."""
        if self.root_mode in ("compositional", "tree_intensity") or self.pattern_mode in ("features", "operator"):
            full_emb = self.tok_embeddings.weight.clone()
            if self.root_mode in ("compositional", "tree_intensity"):
                full_emb[self.ROOT_START_ID : self.ROOT_END_ID] = self.get_root_embeddings()
            if self.pattern_mode in ("features", "operator"):
                full_emb[self.PAT_START_ID : self.PAT_END_ID] = self.get_pattern_embeddings()
            return full_emb
        return self.tok_embeddings.weight

    def count_params(self) -> Tuple[int, int]:
        """Return (total_params, non_embedding_params)."""
        total_params = sum(p.numel() for p in self.parameters())
        emb_params = 0

        # Base token embeddings (count only non-compositional/non-structured slots)
        non_special_vocab = self.total_vocab
        if self.root_mode == "compositional":
            non_special_vocab -= self.N_ROOTS
        if self.pattern_mode in ("features", "operator"):
            non_special_vocab -= self.N_PATTERNS
        emb_params += non_special_vocab * self.d_model

        if self.pattern_mode in ("features", "operator"):
            emb_params += (
                self.form_embeddings.weight.numel()
                + self.role_embeddings.weight.numel()
                + self.shift_embeddings.weight.numel()
                + self.pattern_residuals.numel()
            )

        if self.root_mode == "compositional":
            emb_params += (
                self.char_embeddings.weight.numel()
                + self.root_pos_embeddings.weight.numel()
                + sum(p.numel() for p in self.root_proj.parameters())
                + self.root_residuals.numel()
            )
        elif self.root_mode == "tree_intensity":
            emb_params += (
                self.c1_embeddings.weight.numel()
                + self.c1c2_embeddings.weight.numel()
                + self.weight_embeddings.weight.numel()
            )

        emb_params += self.slot_embeddings.weight.numel()
        non_emb_params = total_params - emb_params
        return total_params, non_emb_params

    def pool_word_tokens(
        self,
        word_token_ids: torch.Tensor,
        word_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pool token embeddings for each word into a single word embedding."""
        batch_size, num_words, max_toks = word_token_ids.shape
        emb_weight = self.get_all_embeddings()

        tok_embs = F.embedding(word_token_ids, emb_weight)

        if self.pattern_mode == "operator":
            # Identify words with root + pattern
            is_root = (word_token_ids >= self.ROOT_START_ID) & (word_token_ids < self.ROOT_END_ID) & (word_mask > 0)
            is_pat = (word_token_ids >= self.PAT_START_ID) & (word_token_ids < self.PAT_END_ID) & (word_mask > 0)
            has_rp = is_root.any(dim=-1) & is_pat.any(dim=-1)

            root_idx = is_root.long().argmax(dim=-1)
            pat_idx = is_pat.long().argmax(dim=-1)
            root_ids = torch.gather(word_token_ids, -1, root_idx.unsqueeze(-1)).squeeze(-1)
            pat_ids = torch.gather(word_token_ids, -1, pat_idx.unsqueeze(-1)).squeeze(-1)

            e_r = emb_weight[root_ids]  # (B, W, d)
            e_p = emb_weight[pat_ids]   # (B, W, d)

            U_p = self.op_u(e_p).view(batch_size, num_words, self.d_model, self.operator_rank)
            V_p = self.op_v(e_p).view(batch_size, num_words, self.d_model, self.operator_rank)
            b_p = self.op_b(e_p)

            v_proj = torch.einsum("bwd,bwdr->bwr", e_r, V_p)
            delta = torch.einsum("bwr,bwdr->bwd", v_proj, U_p)
            h_stem = e_r + delta + b_p

            is_clitic = (
                ((word_token_ids >= 3) & (word_token_ids < 19))
                | ((word_token_ids >= 6540) & (word_token_ids < 6572))
            ) & (word_mask > 0)
            clitic_sum = (tok_embs * is_clitic.unsqueeze(-1).float()).sum(dim=2)
            stem_and_clitics = h_stem + clitic_sum

            # Standard slot-based pooling for words without root+pat
            slot_positions = torch.arange(max_toks, device=word_token_ids.device)
            slot_embs = self.slot_embeddings(slot_positions).view(1, 1, max_toks, self.d_model)
            standard_rep = ((tok_embs + slot_embs) * word_mask.unsqueeze(-1)).sum(dim=2)

            word_reps = torch.where(has_rp.unsqueeze(-1), stem_and_clitics, standard_rep)
            word_reps = word_reps * (word_mask.sum(dim=-1, keepdim=True) > 0).float()
            return word_reps
        else:
            slot_positions = torch.arange(max_toks, device=word_token_ids.device)
            slot_embs = self.slot_embeddings(slot_positions).view(1, 1, max_toks, self.d_model)
            combined = (tok_embs + slot_embs) * word_mask.unsqueeze(-1)
            return combined.sum(dim=2)

    def forward(
        self,
        word_token_ids: torch.Tensor,
        word_mask: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass."""
        batch_size, num_words, _ = word_token_ids.shape
        emb_weight = self.get_all_embeddings()

        # 1. Pool token embeddings to word embeddings
        word_reps = self.pool_word_tokens(word_token_ids, word_mask)

        # 2. Causal shift for global model
        start_emb = self.start_word_emb.expand(batch_size, 1, -1)
        shifted_words = torch.cat([start_emb, word_reps[:, :-1, :]], dim=1)

        # 3. Global transformer over words
        h_global = shifted_words
        for block in self.global_blocks:
            h_global = block(h_global)
        h_global = self.global_norm(h_global)

        # 4. Local Decoder
        h_g_flat = h_global.reshape(batch_size * num_words, 1, self.d_model)
        tok_embs = F.embedding(word_token_ids, emb_weight).reshape(
            batch_size * num_words, self.max_tokens_per_word, self.d_model
        )
        local_inputs = torch.cat([h_g_flat, tok_embs], dim=1)

        h_local = local_inputs
        for block in self.local_blocks:
            h_local = block(h_local)
        h_local = self.local_norm(h_local)

        # 5. Project to logits with tied or separate head
        if self.pattern_mode in ("features", "operator") or self.root_mode == "compositional":
            logits = F.linear(h_local, emb_weight)
        else:
            logits = self.lm_head(h_local)
        logits = logits.view(batch_size, num_words, 1 + self.max_tokens_per_word, self.total_vocab)

        loss = None
        if targets is not None and target_mask is not None:
            flat_logits = logits.view(-1, self.total_vocab)
            flat_targets = targets.view(-1)
            flat_mask = target_mask.view(-1).bool()

            valid_logits = flat_logits[flat_mask]
            valid_targets = flat_targets[flat_mask]

            if valid_targets.numel() > 0:
                loss = F.cross_entropy(valid_logits, valid_targets)
            else:
                loss = torch.tensor(0.0, device=word_token_ids.device)

        return logits, loss

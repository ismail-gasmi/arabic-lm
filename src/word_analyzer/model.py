"""
Model architecture for Task 22: Small Word Analyzer.
Character-level BiLSTM with multi-task heads for:
- Radical 1, Radical 2, Radical 3 (Roots)
- Stem Pattern Classification
- Clitic Sequence BIO Tagging
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallWordAnalyzer(nn.Module):
    """
    Character-level encoder (embedding -> 2-layer BiLSTM, hidden 256)
    with multi-task heads:
    1. r1_head: classification over radicals (letters + '#' + NO_ROOT)
    2. r2_head: classification over radicals
    3. r3_head: classification over radicals
    4. pattern_head: classification over pattern classes (freq >= 5 + OTHER + NO_PATTERN)
    5. clitic_head: sequence tagging over characters (O, B-PRC, I-PRC, B-ENC, I-ENC)
    """

    def __init__(
        self,
        num_chars: int,
        num_radicals: int,
        num_patterns: int,
        num_bio_tags: int = 5,
        embed_dim: int = 64,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_chars = num_chars
        self.num_radicals = num_radicals
        self.num_patterns = num_patterns
        self.num_bio_tags = num_bio_tags
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Character Embedding (0 is padding_idx)
        self.char_embed = nn.Embedding(num_chars, embed_dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)

        # 2-layer Bidirectional LSTM
        self.encoder = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        enc_dim = hidden_size * 2  # 512

        # Clitic BIO sequence tagging head (per character)
        self.clitic_head = nn.Linear(enc_dim, num_bio_tags)

        # Word-level heads (from masked max-pooled representation)
        self.r1_head = nn.Linear(enc_dim, num_radicals)
        self.r2_head = nn.Linear(enc_dim, num_radicals)
        self.r3_head = nn.Linear(enc_dim, num_radicals)
        self.pattern_head = nn.Linear(enc_dim, num_patterns)

    def forward(
        self,
        char_ids: torch.Tensor,
        char_lens: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        Args:
            char_ids: LongTensor of shape (batch_size, seq_len)
            char_lens: LongTensor of shape (batch_size,) optional
        Returns:
            Dict containing:
                logits_r1: (batch_size, num_radicals)
                logits_r2: (batch_size, num_radicals)
                logits_r3: (batch_size, num_radicals)
                logits_pattern: (batch_size, num_patterns)
                logits_clitics: (batch_size, seq_len, num_bio_tags)
                word_repr: (batch_size, enc_dim)
        """
        batch_size, seq_len = char_ids.shape

        # Embeddings: (batch_size, seq_len, embed_dim)
        embeds = self.drop(self.char_embed(char_ids))

        # Pack padded sequence if lengths provided for speed and correct LSTM states
        if char_lens is not None:
            # Move lengths to CPU for pack_padded_sequence
            cpu_lens = char_lens.cpu().clamp(min=1)
            packed = nn.utils.rnn.pack_padded_sequence(
                embeds, cpu_lens, batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.encoder(packed)
            enc_out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=seq_len
            )
        else:
            enc_out, _ = self.encoder(embeds)

        enc_out = self.drop(enc_out)  # (batch_size, seq_len, 512)

        # Clitic sequence tagging per character
        logits_clitics = self.clitic_head(enc_out)

        # Masked max-pooling across characters for word representation
        mask = (char_ids != 0).unsqueeze(-1)  # (batch_size, seq_len, 1)
        masked_enc = enc_out.masked_fill(~mask, -1e9)
        word_repr, _ = masked_enc.max(dim=1)

        # Fallback for all-padding edge case
        word_repr = torch.where(
            torch.isneginf(word_repr),
            torch.zeros_like(word_repr),
            word_repr,
        )

        # Word-level classification heads
        logits_r1 = self.r1_head(word_repr)
        logits_r2 = self.r2_head(word_repr)
        logits_r3 = self.r3_head(word_repr)
        logits_pattern = self.pattern_head(word_repr)

        return {
            "logits_r1": logits_r1,
            "logits_r2": logits_r2,
            "logits_r3": logits_r3,
            "logits_pattern": logits_pattern,
            "logits_clitics": logits_clitics,
            "word_repr": word_repr,
        }

    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        r1_ids: torch.Tensor,
        r2_ids: torch.Tensor,
        r3_ids: torch.Tensor,
        pattern_ids: torch.Tensor,
        bio_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Computes multi-task cross-entropy loss.
        """
        loss_r1 = F.cross_entropy(outputs["logits_r1"], r1_ids)
        loss_r2 = F.cross_entropy(outputs["logits_r2"], r2_ids)
        loss_r3 = F.cross_entropy(outputs["logits_r3"], r3_ids)
        loss_root = (loss_r1 + loss_r2 + loss_r3) / 3.0

        loss_pattern = F.cross_entropy(outputs["logits_pattern"], pattern_ids)

        logits_clitics = outputs["logits_clitics"]
        loss_clitics = F.cross_entropy(
            logits_clitics.view(-1, self.num_bio_tags),
            bio_ids.view(-1),
            ignore_index=-100,
        )

        total_loss = loss_root + loss_pattern + loss_clitics

        metrics = {
            "loss_total": total_loss.item(),
            "loss_root": loss_root.item(),
            "loss_r1": loss_r1.item(),
            "loss_r2": loss_r2.item(),
            "loss_r3": loss_r3.item(),
            "loss_pattern": loss_pattern.item(),
            "loss_clitics": loss_clitics.item(),
        }

        return total_loss, metrics

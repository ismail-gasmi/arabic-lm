"""GPT-style Decoder with RMSNorm, RoPE, SwiGLU MLP, and Tied Embeddings.

Task 03 - T3:
Clean, dependency-light PyTorch implementation.
Supports:
- Pre-norm architecture
- RMSNorm
- RoPE (Rotary Position Embeddings)
- SwiGLU MLP
- Tied input/output embeddings
- count_params() reporting total and non-embedding parameters
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LMConfig:
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    vocab_size: int = 8000
    max_seq_len: int = 512
    dim_feedforward: Optional[int] = None
    rope_theta: float = 10000.0
    dropout: float = 0.0
    rms_norm_eps: float = 1e-6
    tie_embeddings: bool = True
    use_state: bool = False
    num_states: int = 9
    num_tools: int = 64
    use_aux: bool = False
    num_word_classes: int = 11
    num_cases: int = 4
    num_roles: int = 7
    aux_loss_weight: float = 0.2

    def __post_init__(self):
        if self.dim_feedforward is None:
            # LLaMA-style 8/3 d_model rounded to multiple of 64
            hidden_dim = int(2 * (4 * self.d_model) / 3)
            hidden_dim = 64 * ((hidden_dim + 63) // 64)
            self.dim_feedforward = hidden_dim


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, dim)
        norm_x = x.pow(2).mean(dim=-1, keepdim=True)
        rsqrt = torch.rsqrt(norm_x + self.eps)
        return x * rsqrt * self.weight


def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos and sin for RoPE embeddings."""
    dim_range = torch.arange(0, head_dim, 2).float()
    inv_freq = 1.0 / (theta ** (dim_range / head_dim))
    positions = torch.arange(max_seq_len).float()
    freqs = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim // 2)
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to queries or keys.

    x: (batch, n_heads, seq_len, head_dim)
    cos, sin: (seq_len, head_dim // 2)
    """
    seq_len = x.shape[2]
    head_dim = x.shape[3]
    cos = cos[:seq_len, :].unsqueeze(0).unsqueeze(1)  # (1, 1, seq_len, head_dim // 2)
    sin = sin[:seq_len, :].unsqueeze(0).unsqueeze(1)

    # Split into even and odd components
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]

    # Rotate
    rx1 = x1 * cos - x2 * sin
    rx2 = x1 * sin + x2 * cos

    out = torch.empty_like(x)
    out[..., 0::2] = rx1
    out[..., 1::2] = rx2
    return out


class CausalSelfAttention(nn.Module):
    def __init__(self, config: LMConfig):
        super().__init__()
        assert config.d_model % config.n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.d_model = config.d_model
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

        # Precompute RoPE tables
        cos, sin = precompute_rope_freqs(self.head_dim, config.max_seq_len, config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE
        q = apply_rope(q, self.rope_cos, self.rope_sin)
        k = apply_rope(k, self.rope_cos, self.rope_sin)

        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Causal mask
        causal_mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=x.device), diagonal=1)
        scores = scores + causal_mask.unsqueeze(0).unsqueeze(1)

        if mask is not None:
            # Custom attention mask if provided
            scores = scores + mask

        probs = F.softmax(scores, dim=-1)
        if self.dropout > 0.0 and self.training:
            probs = F.dropout(probs, p=self.dropout)

        context = torch.matmul(probs, v)  # (batch, n_heads, seq_len, head_dim)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.out_proj(context)


class SwiGLUMLP(nn.Module):
    def __init__(self, config: LMConfig):
        super().__init__()
        dim = config.d_model
        hidden = config.dim_feedforward
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)
        self.dropout = config.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: (silu(gate) * up) * down
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        hidden = gate * up
        if self.dropout > 0.0 and self.training:
            hidden = F.dropout(hidden, p=self.dropout)
        return self.down_proj(hidden)


class DecoderBlock(nn.Module):
    def __init__(self, config: LMConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Pre-norm with residual connections
        x = x + self.attn(self.attn_norm(x), mask=mask)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class GPTDecoder(nn.Module):
    """GPT-style Causal Language Model."""

    def __init__(self, config: LMConfig):
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()

        self.blocks = nn.ModuleList([DecoderBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        # State and Tool Embeddings (Task 11 B1/B2)
        if config.use_state:
            self.state_embeddings = nn.Embedding(config.num_states, config.d_model)
            self.tool_embeddings = nn.Embedding(config.num_tools, config.d_model)
        else:
            self.state_embeddings = None
            self.tool_embeddings = None

        # Auxiliary Prediction Heads (Task 11 B1/B2)
        if config.use_aux:
            self.aux_class_head = nn.Linear(config.d_model, config.num_word_classes)
            self.aux_case_head = nn.Linear(config.d_model, config.num_cases)
            self.aux_role_head = nn.Linear(config.d_model, config.num_roles)
        else:
            self.aux_class_head = None
            self.aux_case_head = None
            self.aux_role_head = None

        # Weight initialization
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def count_params(self) -> Tuple[int, int]:
        """Return (total_params, non_embedding_params)."""
        total_params = sum(p.numel() for p in self.parameters())
        emb_params = self.tok_embeddings.weight.numel()
        if self.state_embeddings is not None:
            emb_params += self.state_embeddings.weight.numel()
        if self.tool_embeddings is not None:
            emb_params += self.tool_embeddings.weight.numel()
        non_emb_params = total_params - emb_params
        return total_params, non_emb_params

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        state_ids: Optional[torch.Tensor] = None,
        tool_ids: Optional[torch.Tensor] = None,
        aux_targets: Optional[Dict[str, torch.Tensor]] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass.

        input_ids: (batch, seq_len)
        targets: optional (batch, seq_len) for cross-entropy loss computation
        Returns:
            (logits, loss)
        """
        x = self.tok_embeddings(input_ids)
        if self.state_embeddings is not None and state_ids is not None:
            x = x + self.state_embeddings(state_ids)
        if self.tool_embeddings is not None and tool_ids is not None:
            x = x + self.tool_embeddings(tool_ids)
        x = self.dropout(x)

        for block in self.blocks:
            x = block(x, mask=mask)

        x_norm = self.final_norm(x)
        logits = self.lm_head(x_norm)

        total_loss = None
        if targets is not None:
            tar_flat = targets.view(-1)
            valid_mask = tar_flat != -100
            if valid_mask.sum() == 0:
                lm_loss = torch.tensor(0.0, device=logits.device, requires_grad=True)
            else:
                lm_loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    tar_flat,
                    ignore_index=-100,
                )
            total_loss = lm_loss

            if self.config.use_aux and aux_targets is not None:
                aux_loss = torch.tensor(0.0, device=logits.device)
                w_class_tar = aux_targets.get("word_class")
                case_tar = aux_targets.get("case")
                role_tar = aux_targets.get("role")

                if w_class_tar is not None and self.aux_class_head is not None:
                    c_logits = self.aux_class_head(x_norm)
                    aux_loss = aux_loss + F.cross_entropy(c_logits.view(-1, c_logits.size(-1)), w_class_tar.view(-1), ignore_index=-100)
                if case_tar is not None and self.aux_case_head is not None:
                    case_logits = self.aux_case_head(x_norm)
                    aux_loss = aux_loss + F.cross_entropy(case_logits.view(-1, case_logits.size(-1)), case_tar.view(-1), ignore_index=-100)
                if role_tar is not None and self.aux_role_head is not None:
                    role_logits = self.aux_role_head(x_norm)
                    aux_loss = aux_loss + F.cross_entropy(role_logits.view(-1, role_logits.size(-1)), role_tar.view(-1), ignore_index=-100)

                total_loss = lm_loss + self.config.aux_loss_weight * aux_loss

        return logits, total_loss

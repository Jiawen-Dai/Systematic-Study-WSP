"""Standalone pre-RMSNorm decoder-only Transformer language model with RoPE.

This module contains the complete model implementation.  It deliberately has
no dependency on the WONN model or any of its layers.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    """Serializable baseline configuration; vocabulary defaults to Llama-3.1."""

    vocab_size: int = 128_256
    max_seq_len: int = 2_048
    d_model: int = 512
    num_layers: int = 12
    num_heads: int = 8
    d_ff: int = 1_408
    linear_bias: bool = False
    embedding_dropout: float = 0.0
    attention_dropout: float = 0.0
    residual_dropout: float = 0.0
    rms_eps: float = 1.0e-6
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True
    ignore_index: int = -100
    rope_base: float = 10_000.0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        positive_ints = {
            "vocab_size": self.vocab_size,
            "max_seq_len": self.max_seq_len,
            "d_model": self.d_model,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "d_ff": self.d_ff,
        }
        for name, value in positive_ints.items():
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        if self.max_seq_len < 2:
            raise ValueError("max_seq_len must be at least 2 for shifted LM loss.")
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by "
                f"num_heads={self.num_heads}."
            )
        if (self.d_model // self.num_heads) % 2 != 0:
            raise ValueError(
                "RoPE requires an even head_dim, got "
                f"{self.d_model // self.num_heads}."
            )
        if not math.isfinite(self.rope_base) or self.rope_base <= 0.0:
            raise ValueError(f"rope_base must be finite and positive, got {self.rope_base}.")
        if not math.isfinite(self.rms_eps) or self.rms_eps <= 0.0:
            raise ValueError(
                f"rms_eps must be finite and positive, got {self.rms_eps}."
            )
        if self.initializer_range <= 0.0:
            raise ValueError(
                f"initializer_range must be positive, got {self.initializer_range}."
            )
        for name in (
            "embedding_dropout",
            "attention_dropout",
            "residual_dropout",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be in [0, 1), got {value}.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "TransformerConfig":
        if "layer_norm_eps" in values:
            raise ValueError(
                "LayerNorm checkpoints are incompatible with this pre-RMSNorm "
                "model; use the original implementation for those checkpoints."
            )
        cleaned = dict(values)
        # Sparse checkpoints retain the pre-copy 440M architecture defaults.
        # New training configurations serialize the complete preset explicitly.
        cleaned.setdefault("d_model", 1024)
        cleaned.setdefault("num_layers", 24)
        cleaned.setdefault("num_heads", 16)
        cleaned.setdefault("d_ff", 2816)
        # Earlier pre-RMSNorm/RoPE checkpoints used biases in attention and FFN.
        cleaned.setdefault("linear_bias", True)
        return cls(**cleaned)


@dataclass
class CausalLMOutput:
    """Minimal causal-language-model output container."""

    loss: Optional[torch.Tensor]
    logits: torch.Tensor


class RMSNorm(nn.Module):
    """RMS-normalize the final dimension while preserving its common mode."""

    def __init__(self, features: int, eps: float = 1.0e-6) -> None:
        super().__init__()
        if features <= 0:
            raise ValueError(f"features must be positive, got {features}.")
        self.features = int(features)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.features:
            raise ValueError(
                f"Expected final dimension {self.features}, got {x.shape[-1]}."
            )
        # Accumulate the mean square in FP32 for stable BF16/FP16 training.
        inv_rms = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + self.eps)
        normalized = x * inv_rms.to(dtype=x.dtype)
        return normalized * self.weight.to(dtype=x.dtype)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with AttractorV1/V2-style 1D RoPE."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.d_model = int(config.d_model)
        self.num_heads = int(config.num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.attention_dropout = float(config.attention_dropout)
        self.rope_base = float(config.rope_base)

        inv_freq = self.rope_base ** (
            -torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim
        )
        self.register_buffer("rope_inv_freq", inv_freq, persistent=False)

        self.qkv_proj = nn.Linear(self.d_model, 3 * self.d_model, bias=config.linear_bias)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=config.linear_bias)
        self.residual_dropout = nn.Dropout(config.residual_dropout)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        """Rotate adjacent even/odd feature pairs, matching AttractorV1/V2."""
        x_even = x[..., ::2]
        x_odd = x[..., 1::2]
        return torch.stack((-x_odd, x_even), dim=-1).flatten(start_dim=-2)

    def _apply_rope(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Compute positions, angles and rotations in FP32, including under AMP.
        positions = torch.arange(q.shape[-2], device=q.device, dtype=torch.float32)
        inv_freq = self.rope_inv_freq.to(device=q.device, dtype=torch.float32)
        frequencies = positions[:, None] * inv_freq[None, :]
        angles = torch.repeat_interleave(frequencies, repeats=2, dim=-1)
        cos = angles.cos()[None, None, :, :]
        sin = angles.sin()[None, None, :, :]

        q_dtype, k_dtype = q.dtype, k.dtype
        q, k = q.float(), k.float()
        q = q * cos + self._rotate_half(q) * sin
        k = k * cos + self._rotate_half(k) * sin
        return q.to(dtype=q_dtype), k.to(dtype=k_dtype)

    def _attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        dropout_p = self.attention_dropout if self.training else 0.0
        if hasattr(F, "scaled_dot_product_attention"):
            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=dropout_p,
                is_causal=True,
            )

        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        sequence_length = scores.shape[-1]
        causal_mask = torch.ones(
            sequence_length,
            sequence_length,
            dtype=torch.bool,
            device=scores.device,
        ).tril()
        scores = scores.masked_fill(
            ~causal_mask.view(1, 1, sequence_length, sequence_length),
            torch.finfo(scores.dtype).min,
        )
        probabilities = torch.softmax(scores, dim=-1)
        probabilities = F.dropout(
            probabilities, p=dropout_p, training=self.training
        )
        return torch.matmul(probabilities, v)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected [B, N, {self.d_model}], got {tuple(x.shape)}."
            )
        batch_size, sequence_length, _ = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.reshape(
                batch_size, sequence_length, self.num_heads, self.head_dim
            ).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)
        # Position information enters only through Q and K; V is not rotated.
        q, k = self._apply_rope(q, k)
        attended = self._attention(q, k, v)
        attended = attended.transpose(1, 2).contiguous().reshape(
            batch_size, sequence_length, self.d_model
        )
        return self.residual_dropout(self.out_proj(attended))


class FeedForward(nn.Module):
    """``D -> d_ff -> D`` SwiGLU; projections are bias-free by default."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=config.linear_bias)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=config.linear_bias)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=config.linear_bias)
        self.residual_dropout = nn.Dropout(config.residual_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.residual_dropout(self.down_proj(gated))


class TransformerBlock(nn.Module):
    """Pre-RMSNorm causal Transformer decoder block."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.d_model, eps=config.rms_eps)
        self.attention = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.rms_eps)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.ffn(self.ffn_norm(x))


class CausalTransformerLM(nn.Module):
    """Pre-RMSNorm, RoPE decoder-only Transformer for next-token prediction."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.embedding_dropout = nn.Dropout(config.embedding_dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.num_layers)
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.rms_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._initialize_module)
        self._scale_residual_projections()
        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    def _initialize_module(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def _scale_residual_projections(self) -> None:
        residual_std = self.config.initializer_range / math.sqrt(
            2.0 * self.config.num_layers
        )
        for block in self.blocks:
            nn.init.normal_(block.attention.out_proj.weight, 0.0, residual_std)
            nn.init.normal_(block.ffn.down_proj.weight, 0.0, residual_std)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> CausalLMOutput:
        if input_ids.ndim != 2:
            raise ValueError(
                f"input_ids must have shape [B, N], got {tuple(input_ids.shape)}."
            )
        if input_ids.dtype not in {torch.int32, torch.int64}:
            raise TypeError(f"input_ids must be integer, got {input_ids.dtype}.")
        if input_ids.shape[1] == 0:
            raise ValueError("input_ids must contain at least one token.")
        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {input_ids.shape[1]} exceeds max_seq_len="
                f"{self.config.max_seq_len}."
            )

        hidden = self.token_embedding(input_ids)
        hidden = self.embedding_dropout(hidden)

        for block in self.blocks:
            hidden = block(hidden)
        logits = self.lm_head(self.final_norm(hidden))

        loss = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError(
                    f"labels must match input_ids shape {tuple(input_ids.shape)}, "
                    f"got {tuple(labels.shape)}."
                )
            if labels.shape[1] < 2:
                raise ValueError("At least two tokens are required for shifted LM loss.")
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous().long()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=self.config.ignore_index,
            )

        return CausalLMOutput(loss=loss, logits=logits)


TransformerText = CausalTransformerLM
TransformerTextConfig = TransformerConfig


__all__ = [
    "CausalLMOutput",
    "CausalSelfAttention",
    "CausalTransformerLM",
    "FeedForward",
    "RMSNorm",
    "TransformerBlock",
    "TransformerConfig",
    "TransformerText",
    "TransformerTextConfig",
]

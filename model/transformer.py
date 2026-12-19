"""Layer normalization, feed-forward network and the Transformer block."""
from __future__ import annotations

import torch
import torch.nn as nn

from config.model_config import ModelConfig
from model.attention import CausalSelfAttention


class LayerNorm(nn.Module):
    """Normalizes each vector to zero mean and unit variance, then scales and shifts.

    Computed in float32 even under fp16 autocast, for numerical stability.
    Matches torch.nn.LayerNorm (checked in evaluation/tests.py).
    """

    def __init__(self, dim: int, eps: float = 1e-5, bias: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        if bias:
            self.bias = nn.Parameter(torch.zeros(dim))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean = xf.mean(dim=-1, keepdim=True)
        var = xf.var(dim=-1, keepdim=True, unbiased=False)
        y = (xf - mean) * torch.rsqrt(var + self.eps)
        y = y * self.weight.float()
        if self.bias is not None:
            y = y + self.bias.float()
        return y.to(x.dtype)


class FeedForward(nn.Module):
    """Position-wise MLP: expand 4x, GELU, project back."""

    def __init__(self, n_embd: int, dropout: float = 0.0, bias: bool = True,
                 expansion: int = 4) -> None:
        super().__init__()
        self.fc = nn.Linear(n_embd, expansion * n_embd, bias=bias)
        self.act = nn.GELU()
        self.proj = nn.Linear(expansion * n_embd, n_embd, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(self.act(self.fc(x))))


class TransformerBlock(nn.Module):
    """Pre-LN block: x + Attention(LN(x)), then x + FeedForward(LN(x))."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config.n_embd, config.n_head, config.block_size,
                                        config.dropout, config.bias)
        self.ln2 = LayerNorm(config.n_embd, bias=config.bias)
        self.ff = FeedForward(config.n_embd, config.dropout, config.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))  # residual connection 1
        x = x + self.ff(self.ln2(x))  # residual connection 2
        return x

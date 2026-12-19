"""Multi-head causal self-attention, written out step by step.

No fused kernel is used here on purpose: every step is visible and testable.
evaluation/tests.py checks this against PyTorch's scaled_dot_product_attention.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int,
                 dropout: float = 0.0, bias: bool = True) -> None:
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd ({n_embd}) must be divisible by n_head ({n_head})")
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.block_size = block_size
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=bias)  # queries, keys, values in one matmul
        self.proj = nn.Linear(n_embd, n_embd, bias=bias)  # mixes the heads back together
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        # mask[i, j] is True where position i may look at position j (j <= i).
        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, block_size, block_size),
                             persistent=False)

    def forward_with_weights(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (output, attention weights before dropout) for inspection and tests."""
        if x.dim() != 3:
            raise ValueError(f"Expected (batch, seq_len, n_embd), got {tuple(x.shape)}")
        B, T, C = x.shape
        if C != self.n_embd:
            raise ValueError(f"Expected n_embd={self.n_embd}, got {C}")
        if T > self.block_size:
            raise ValueError(f"Sequence length {T} exceeds the context size {self.block_size}")

        q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim): each head attends independently.
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))  # (B, H, T, T)
        scores = scores.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        # Softmax in float32 for stability under fp16 autocast. Masked entries become exactly 0.
        weights = F.softmax(scores.float(), dim=-1).to(v.dtype)
        y = self.attn_dropout(weights) @ v  # (B, H, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.proj(y))
        return y, weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_weights(x)[0]

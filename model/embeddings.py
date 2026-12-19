"""Token and positional embeddings (learned lookup tables)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenEmbedding(nn.Module):
    """Token id -> learned vector of size n_embd.

    `weight` has shape (vocab_size, n_embd). The output head can share it
    (weight tying), which is why it is a plain Parameter called `weight`.
    """

    def __init__(self, vocab_size: int, n_embd: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, n_embd))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # Row lookup, same as self.weight[idx]; F.embedding has an efficient backward.
        return F.embedding(idx, self.weight)


class PositionalEmbedding(nn.Module):
    """Position p -> learned vector of size n_embd (absolute, learned positions)."""

    def __init__(self, block_size: int, n_embd: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(block_size, n_embd))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, seq_len: int) -> torch.Tensor:
        if seq_len > self.weight.size(0):
            raise ValueError(
                f"Sequence length {seq_len} exceeds the context size {self.weight.size(0)}")
        return self.weight[:seq_len]  # (T, C), broadcast over the batch

"""AdamW setup and learning-rate schedule."""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


def configure_optimizer(model: nn.Module, weight_decay: float, learning_rate: float,
                        betas: Tuple[float, float] = (0.9, 0.99),
                        eps: float = 1e-8) -> torch.optim.AdamW:
    """AdamW with two groups: matrices get weight decay; biases and LayerNorm weights don't."""
    decay, no_decay = [], []
    for _, p in model.named_parameters():  # a tied weight appears only once here
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, eps=eps)


def get_lr(step: int, learning_rate: float, min_lr: float, warmup_iters: int,
           max_iters: int) -> float:
    """Linear warmup to learning_rate, then cosine decay to min_lr at max_iters."""
    if warmup_iters > 0 and step < warmup_iters:
        return learning_rate * (step + 1) / warmup_iters
    if step >= max_iters:
        return min_lr
    decay_ratio = (step - warmup_iters) / max(1, max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)

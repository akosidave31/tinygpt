"""Early stopping: end a run once validation loss stops improving."""
from __future__ import annotations

import math


class EarlyStopping:
    """Counts evaluations in a row without a new best validation loss.

    update() returns True once that count reaches `patience`. patience=0 turns it off.
    "Better" means strictly lower than the best so far by more than min_delta, the same
    rule the training loop uses to decide when to save best.pt.
    """

    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        if isinstance(patience, bool) or not isinstance(patience, int) or patience < 0:
            raise ValueError(f"patience must be an int >= 0, got {patience!r}")
        if min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {min_delta}")
        self.patience = patience
        self.min_delta = min_delta
        self.best = math.inf
        self.bad_evals = 0

    def update(self, val_loss: float) -> bool:
        """Records one evaluation. Returns True if training should stop now."""
        if val_loss < self.best - self.min_delta:
            self.best = val_loss
            self.bad_evals = 0
        else:
            self.bad_evals += 1
        return self.patience > 0 and self.bad_evals >= self.patience

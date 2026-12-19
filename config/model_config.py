"""Model and training configuration for TinyGPT.

Everything that changes a run lives here, so the config saved inside a
checkpoint is enough to rebuild the exact model and training setup.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Tuple, Type, TypeVar

VERSION = "0.3.0"
VERSION_TAG = "v0.3"

_C = TypeVar("_C")


def _from_dict(cls: Type[_C], d: Dict[str, Any]) -> _C:
    known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(d) - known
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**d)


def _check_int(owner: str, name: str, value: Any, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{owner}.{name} must be an int >= {minimum}, got {value!r}")


@dataclass
class ModelConfig:
    """Shape of the Transformer.

    Defaults: 4 layers, 4 heads, 256-dim, 256-token context. With the 65-character
    Tiny Shakespeare vocabulary that is about 3.24M parameters.
    """

    vocab_size: int = 65
    block_size: int = 256  # maximum context length in tokens
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.1
    bias: bool = True  # biases in Linear and LayerNorm layers
    tie_weights: bool = True  # output head shares the token-embedding matrix

    def __post_init__(self) -> None:
        for name in ("vocab_size", "block_size", "n_layer", "n_head", "n_embd"):
            _check_int("ModelConfig", name, getattr(self, name), 1)
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        return _from_dict(cls, d)


@dataclass
class TrainConfig:
    """How a model is trained. Defaults are the T4 run."""

    seed: int = 1337
    batch_size: int = 64
    max_iters: int = 5000
    eval_interval: int = 250
    eval_iters: int = 100
    log_interval: int = 50
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.99
    grad_clip: float = 1.0  # 0 disables clipping (the norm is still logged)
    val_fraction: float = 0.1
    amp: bool = True  # fp16 mixed precision, used only on CUDA (the T4 has no bf16)
    device: str = "auto"  # "auto", "cpu", "cuda" or "cuda:N"
    # Stop after this many evals in a row without a new best val loss. 0 = off (v0.1.0 behaviour).
    early_stop_patience: int = 0

    def __post_init__(self) -> None:
        for name in ("batch_size", "eval_interval", "eval_iters", "log_interval"):
            _check_int("TrainConfig", name, getattr(self, name), 1)
        for name in ("seed", "max_iters", "warmup_iters", "early_stop_patience"):
            _check_int("TrainConfig", name, getattr(self, name), 0)
        if not 0.0 < self.val_fraction < 1.0:
            raise ValueError(f"val_fraction must be in (0, 1), got {self.val_fraction}")
        if self.learning_rate <= 0 or self.min_lr < 0 or self.min_lr > self.learning_rate:
            raise ValueError("Need learning_rate > 0 and 0 <= min_lr <= learning_rate")
        if self.grad_clip < 0 or self.weight_decay < 0:
            raise ValueError("grad_clip and weight_decay must be >= 0")
        if not (0.0 <= self.beta1 < 1.0 and 0.0 <= self.beta2 < 1.0):
            raise ValueError("beta1 and beta2 must be in [0, 1)")
        if not (self.device in ("auto", "cpu") or self.device.startswith("cuda")):
            raise ValueError(f"device must be 'auto', 'cpu' or 'cuda[:N]', got {self.device!r}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainConfig":
        return _from_dict(cls, d)


# Named setups.
# "t4" / "cpu_smoke": the v0.1 Shakespeare character model (unchanged since v0.1.0).
# "ts_pretrain": v0.3 stage 1, plain English from TinyStories, 512-character context.
# "sft": v0.3 stage 2, chat fine-tuning that starts from a ts_pretrain checkpoint.
# vocab_size is always set from the tokenizer at run time.
PRESETS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "t4": {"model": {}, "train": {}},
    "cpu_smoke": {
        "model": {"block_size": 64, "n_layer": 2, "n_head": 2, "n_embd": 64, "dropout": 0.0},
        "train": {"batch_size": 16, "max_iters": 200, "eval_interval": 50, "eval_iters": 10,
                  "log_interval": 10, "warmup_iters": 20, "amp": False, "device": "cpu"},
    },
    "ts_pretrain": {
        "model": {"block_size": 512, "dropout": 0.0},
        "train": {"batch_size": 32, "max_iters": 8000, "eval_interval": 500, "eval_iters": 50,
                  "log_interval": 100, "warmup_iters": 200},
    },
    "sft": {
        "model": {"block_size": 512, "dropout": 0.1},
        "train": {"batch_size": 32, "max_iters": 2000, "eval_interval": 100, "eval_iters": 1,
                  "log_interval": 50, "learning_rate": 3e-4, "min_lr": 3e-5,
                  "warmup_iters": 50, "early_stop_patience": 5},
    },
}


def get_preset(name: str) -> Tuple[ModelConfig, TrainConfig]:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; choose from {sorted(PRESETS)}")
    preset = PRESETS[name]
    return ModelConfig(**preset["model"]), TrainConfig(**preset["train"])

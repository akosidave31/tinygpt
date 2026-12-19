"""Checkpoints, run folders and code snapshots.

Rules:
- Every training run gets its own folder; a new run never overwrites an old one.
- Files are written to a temporary name and then renamed, so an interrupted save
  cannot leave a half-written best.pt behind.
- A checkpoint holds everything needed to rebuild the model: weights, configs,
  tokenizer, optimizer state, step and best validation loss.
"""
from __future__ import annotations

import json
import os
import time
import zipfile
from typing import Any, Dict, Optional

import torch

from config.model_config import VERSION, ModelConfig, TrainConfig
from data.tokenizer import CharTokenizer
from model.tinygpt import TinyGPT

FORMAT_VERSION = 1
CODE_SUFFIXES = (".py", ".md", ".txt")
SKIP_DIRS = {"checkpoints", "logs", "__pycache__", ".git", ".ipynb_checkpoints"}


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def new_run_dir(root: str, version_tag: str, run_name: Optional[str] = None) -> str:
    """Creates root/version_tag/<run_name or timestamp>. Refuses to reuse an existing folder."""
    name = run_name or time.strftime("run_%Y%m%d_%H%M%S")
    path = os.path.join(root, version_tag, name)
    if os.path.exists(path):
        raise FileExistsError(f"{path} already exists; refusing to overwrite an earlier run")
    os.makedirs(path)
    return path


def snapshot_code(project_root: str, dest_zip: str, max_bytes: int = 256 * 1024) -> int:
    """Zips the project's source files so every run records the code that produced it."""
    count = 0
    with zipfile.ZipFile(dest_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for dirpath, dirnames, filenames in os.walk(project_root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for fn in sorted(filenames):
                full = os.path.join(dirpath, fn)
                if not fn.endswith(CODE_SUFFIXES) or os.path.getsize(full) > max_bytes:
                    continue
                zf.write(full, os.path.relpath(full, project_root))
                count += 1
    return count


def save_checkpoint(path: str, *, model: TinyGPT, model_config: ModelConfig,
                    train_config: TrainConfig, tokenizer: CharTokenizer, step: int,
                    best_val_loss: float, optimizer: Optional[torch.optim.Optimizer] = None,
                    scaler: Any = None, metrics: Optional[Dict[str, Any]] = None) -> None:
    payload = {
        "format_version": FORMAT_VERSION,
        "tinygpt_version": VERSION,
        "torch_version": str(torch.__version__),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "model_config": model_config.to_dict(),
        "train_config": train_config.to_dict(),
        "tokenizer": tokenizer.to_dict(),
        "step": int(step),
        "best_val_loss": float(best_val_loss),
        "metrics": metrics or {},
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str, device: Any = "cpu") -> Dict[str, Any]:
    """Rebuilds the model from a checkpoint. Returns a dict with model, tokenizer, configs, etc."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 1.13 has no weights_only argument
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or payload.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path} is not a TinyGPT checkpoint (format_version {FORMAT_VERSION})")

    model_config = ModelConfig.from_dict(payload["model_config"])
    train_config = TrainConfig.from_dict(payload["train_config"])
    tokenizer = CharTokenizer.from_dict(payload["tokenizer"])
    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError(f"Tokenizer has {tokenizer.vocab_size} tokens but the model expects "
                         f"{model_config.vocab_size}")
    model = TinyGPT(model_config)
    model.load_state_dict(payload["model_state"])
    model.to(torch.device(device))
    model.eval()
    return {
        "model": model,
        "tokenizer": tokenizer,
        "model_config": model_config,
        "train_config": train_config,
        "step": payload["step"],
        "best_val_loss": payload["best_val_loss"],
        "metrics": payload.get("metrics", {}),
        "optimizer_state": payload.get("optimizer_state"),
        "scaler_state": payload.get("scaler_state"),
        "tinygpt_version": payload.get("tinygpt_version"),
        "torch_version": payload.get("torch_version"),
    }

"""Tiny Shakespeare download, train/validation split and batch sampling.

CLI (from the project root):
    python -m data.dataset --download /path/to/tinyshakespeare.txt
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from typing import Optional, Tuple, Union

import torch

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt")
EXPECTED_NUM_CHARS = 1_115_394


def download_tiny_shakespeare(path: str, url: str = TINY_SHAKESPEARE_URL,
                              timeout: float = 60.0) -> str:
    """Download the dataset to `path` once. An existing non-empty file is reused as is."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = resp.read()
    except Exception as exc:  # network errors vary by platform
        raise RuntimeError(f"Could not download Tiny Shakespeare from {url}: {exc}") from exc
    if not payload:
        raise RuntimeError("Downloaded dataset is empty")
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(payload)
    os.replace(tmp, path)
    return path


def load_text(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if not text:
        raise ValueError(f"Dataset is empty: {path}")
    return text


def train_val_split(data: torch.Tensor, val_fraction: float,
                    block_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Contiguous split: the first (1 - val_fraction) of the tokens train, the rest validate.

    Batches are sampled from each part separately, so no training window ever
    contains a validation token.
    """
    if data.dim() != 1:
        raise ValueError(f"Expected a 1-D token tensor, got shape {tuple(data.shape)}")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    n_train = int(len(data) * (1.0 - val_fraction))
    train, val = data[:n_train], data[n_train:]
    for name, part in (("train", train), ("val", val)):
        if len(part) <= block_size + 1:
            raise ValueError(
                f"{name} split has {len(part)} tokens; it needs more than "
                f"block_size + 1 = {block_size + 1}")
    return train, val


def get_batch(data: torch.Tensor, batch_size: int, block_size: int,
              generator: Optional[torch.Generator] = None,
              device: Union[str, torch.device] = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """Random windows from `data`. y is x shifted one token to the left (next-token targets).

    `data` may be int64 or, for large corpora stored one byte per token, uint8; the
    batches are always int64.
    """
    if len(data) <= block_size:
        raise ValueError(f"Need more than {block_size} tokens to sample a batch, got {len(data)}")
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator).tolist()
    x = torch.stack([data[i:i + block_size] for i in starts]).long()
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in starts]).long()
    device = torch.device(device)
    if device.type == "cuda":
        return (x.pin_memory().to(device, non_blocking=True),
                y.pin_memory().to(device, non_blocking=True))
    return x.to(device), y.to(device)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Download and inspect Tiny Shakespeare")
    parser.add_argument("--download", required=True, metavar="PATH")
    args = parser.parse_args(argv)
    path = download_tiny_shakespeare(args.download)
    text = load_text(path)
    note = "" if len(text) == EXPECTED_NUM_CHARS else f"  (WARNING: expected {EXPECTED_NUM_CHARS:,})"
    print(f"path:       {path}")
    print(f"characters: {len(text):,}{note}")
    print(f"unique:     {len(set(text))}")
    print(f"sha256:     {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}...")
    print("preview:")
    print(text[:200])
    return 0


if __name__ == "__main__":
    sys.exit(main())

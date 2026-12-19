"""TinyStories: download a slice and turn it into a stream of token ids (v0.3 stage 1).

TinyStories (Eldan & Li, 2023) is a set of short stories written with the vocabulary of
a 3-4 year old, made so that models under 10M parameters can learn coherent English.
License: CDLA-Sharing-1.0. https://huggingface.co/datasets/roneneldan/TinyStories

Stories are joined with the <|end|> token, the same token that ends a chat turn later.
Token ids are stored one byte per token (the vocabulary has 99 entries).
"""
from __future__ import annotations

import os
import urllib.request
from typing import Callable, Dict, Optional

import torch

from data.text import ascii_ids, normalize_text
from data.tokenizer import CharTokenizer

BASE_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
TRAIN_FILE = "TinyStoriesV2-GPT4-train.txt"  # 2.23 GB; only a prefix is downloaded
VALID_FILE = "TinyStoriesV2-GPT4-valid.txt"  # 22.5 MB
STORY_SEP = "<|endoftext|>"
END_TOKEN = "<|end|>"
_SEP_BYTE = 1  # \x01 never survives normalize_text, so it is free to mark story ends


def download(url: str, path: str, max_bytes: Optional[int] = None, timeout: float = 60.0,
             log: Callable[[str], None] = print) -> str:
    """Streams url to path, stopping after max_bytes. An existing non-empty file is reused."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        log(f"reusing {path} ({os.path.getsize(path) / 2**20:.1f} MiB)")
        return path
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".part"
    request = urllib.request.Request(url, headers={"User-Agent": "TinyGPT/0.3"})
    total, next_report = 0, 50 * 2**20
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp, open(tmp, "wb") as f:
            while max_bytes is None or total < max_bytes:
                chunk = resp.read(2**20)
                if not chunk:
                    break
                if max_bytes is not None:
                    chunk = chunk[:max_bytes - total]
                f.write(chunk)
                total += len(chunk)
                if total >= next_report:
                    log(f"  downloaded {total / 2**20:.0f} MiB")
                    next_report += 50 * 2**20
    except Exception as exc:
        raise RuntimeError(f"Download failed for {url}: {exc}") from exc
    if total == 0:
        raise RuntimeError(f"Downloaded nothing from {url}")
    os.replace(tmp, path)
    log(f"saved {path} ({total / 2**20:.1f} MiB)")
    return path


def stories_to_ids(raw: str, tokenizer: CharTokenizer, truncated: bool) -> Dict[str, object]:
    """Cleans and encodes raw TinyStories text. Each story is followed by <|end|>.

    truncated=True drops the last story, which is cut off when only a prefix was downloaded.
    """
    parts = raw.split(STORY_SEP)
    if truncated and len(parts) > 1:
        parts = parts[:-1]
    stories = []
    for part in parts:
        story = normalize_text(part).strip()
        if story:
            stories.append(story)
    if not stories:
        raise ValueError("No stories found")
    sep = chr(_SEP_BYTE)
    joined = sep.join(stories) + sep
    ids = ascii_ids(joined, tokenizer, extra={_SEP_BYTE: tokenizer.special_id(END_TOKEN)})
    return {"ids": ids, "stories": len(stories), "raw_chars": len(raw)}


def prepare_split(raw_path: str, out_path: str, tokenizer: CharTokenizer, truncated: bool,
                  log: Callable[[str], None] = print) -> Dict[str, int]:
    with open(raw_path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    result = stories_to_ids(raw, tokenizer, truncated)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(result["ids"])
    os.replace(tmp, out_path)
    stats = {"stories": result["stories"], "raw_chars": result["raw_chars"],
             "tokens": len(result["ids"])}
    log(f"{os.path.basename(out_path)}: {stats['stories']:,} stories, "
        f"{stats['tokens']:,} tokens")
    return stats


def load_ids(path: str) -> torch.Tensor:
    """Loads a .bin token file as a uint8 tensor (get_batch turns batches into int64)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Token file not found: {path} (run data.prepare_v03 first)")
    with open(path, "rb") as f:
        buf = bytearray(f.read())
    if not buf:
        raise ValueError(f"Token file is empty: {path}")
    return torch.frombuffer(buf, dtype=torch.uint8)

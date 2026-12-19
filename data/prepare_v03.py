"""Downloads and prepares all v0.3 data into one folder.

From the project root (Colab):
    python -m data.prepare_v03 --data_dir /content/drive/MyDrive/TinyGPT/data/v0.3

Writes:
    tokenizer.json        ASCII + <|user|> <|assistant|> <|end|> (99 tokens)
    ts_train.bin          TinyStories prefix as token ids, one byte per token
    ts_val.bin            TinyStories official validation file, same format
    everyday.jsonl        HuggingFaceTB/everyday-conversations-llama3.1-2k (Apache-2.0)
    own_train.jsonl       our own TinyGPT chats (training wordings)
    own_val.jsonl         our own TinyGPT chats (held-out wordings)
    data_stats.json       sizes and counts
Files that already exist are reused, so a second run is fast.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List

from data import own_chats, tinystories
from data.chat import chat_tokenizer, prepare_sft, read_jsonl, write_jsonl
from training.checkpoint import write_json

EVERYDAY_DATASET = "HuggingFaceTB/everyday-conversations-llama3.1-2k"


def download_everyday(path: str) -> int:
    """Saves the everyday-conversations dataset as JSONL. Needs the `datasets` package
    (preinstalled on Colab, else `pip install datasets`); nothing else in TinyGPT does."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        n = len(read_jsonl(path))
        print(f"reusing {path} ({n:,} conversations)")
        return n
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("The `datasets` package is needed once: pip install datasets") from exc
    ds = load_dataset(EVERYDAY_DATASET)
    rows: List[dict] = []
    for split_name, split in ds.items():
        if "messages" not in split.column_names:
            raise RuntimeError(f"Split {split_name!r} has no 'messages' column; "
                               f"columns are {split.column_names}")
        for row in split:
            rows.append({"messages": [{"role": m["role"], "content": m["content"]}
                                      for m in row["messages"]]})
        print(f"  {split_name}: {len(split):,} conversations")
    n = write_jsonl(path, rows)
    print(f"saved {path} ({n:,} conversations)")
    return n


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Prepare TinyGPT v0.3 data")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--raw_dir", default="/content/tinystories_raw",
                        help="where raw downloads go (not Drive; they can be deleted)")
    parser.add_argument("--train_mb", type=int, default=200,
                        help="MiB of the TinyStories train file to download")
    parser.add_argument("--block_size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args(argv)
    os.makedirs(args.data_dir, exist_ok=True)

    tok = chat_tokenizer()
    tok_path = os.path.join(args.data_dir, "tokenizer.json")
    tok.save(tok_path)
    print(f"tokenizer: {tok.vocab_size} tokens ({tok.num_chars} characters + {tok.specials})")

    stats = {}
    for name, raw_name, max_mb, truncated in (
            ("ts_train", tinystories.TRAIN_FILE, args.train_mb, True),
            ("ts_val", tinystories.VALID_FILE, None, False)):
        out_path = os.path.join(args.data_dir, f"{name}.bin")
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            print(f"reusing {out_path} ({os.path.getsize(out_path):,} tokens)")
            stats[name] = {"tokens": os.path.getsize(out_path)}
            continue
        raw_path = os.path.join(args.raw_dir, raw_name)
        tinystories.download(tinystories.BASE_URL + raw_name, raw_path,
                             max_bytes=max_mb * 2**20 if max_mb else None)
        stats[name] = tinystories.prepare_split(raw_path, out_path, tok, truncated)

    stats["everyday_conversations"] = download_everyday(
        os.path.join(args.data_dir, "everyday.jsonl"))
    stats["own_train"] = write_jsonl(os.path.join(args.data_dir, "own_train.jsonl"),
                                     own_chats.make_conversations(300, args.seed, False))
    stats["own_val"] = write_jsonl(os.path.join(args.data_dir, "own_val.jsonl"),
                                   own_chats.make_conversations(40, args.seed + 1, True))

    _, _, sft_stats = prepare_sft(args.data_dir, tok, args.block_size, args.seed)
    stats["sft"] = sft_stats
    write_json(os.path.join(args.data_dir, "data_stats.json"), stats)
    print("SFT data: " + ", ".join(f"{k} {v:,}" for k, v in sft_stats.items()))
    print(f"done: {args.data_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

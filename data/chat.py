"""Chat format, supervised fine-tuning (SFT) examples and loss masks (v0.3 stage 2).

A conversation is encoded as

    <|user|> text <|end|> <|assistant|> text <|end|> <|user|> ...

Each assistant turn becomes one training example: the turns before it (as many as fit
in the context window) plus the reply itself. The loss is computed only on the reply
and its closing <|end|>. The model is not trained to predict the user's words, so it
learns to answer rather than to imitate the user. Generation stops at <|end|>.
"""
from __future__ import annotations

import json
import os
import random
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch

from data.text import normalize_text
from data.tokenizer import CharTokenizer

USER, ASSISTANT, END = "<|user|>", "<|assistant|>", "<|end|>"
SPECIALS = (USER, ASSISTANT, END)
ROLE_TOKEN = {"user": USER, "assistant": ASSISTANT}
IGNORE_INDEX = -100  # F.cross_entropy skips targets with this value

Turn = Tuple[str, str]  # (role, text)
Example = Tuple[List[int], List[int]]  # (token ids, labels with IGNORE_INDEX where masked)


def chat_tokenizer() -> CharTokenizer:
    """The v0.3 vocabulary: newline + printable ASCII (96 chars) + 3 chat tokens = 99."""
    return CharTokenizer.ascii(SPECIALS)


def clean_conversation(messages: Iterable[Dict[str, str]]) -> Optional[List[Turn]]:
    """[{role, content}, ...] -> [(role, normalized text), ...]. None if unusable.

    System messages are dropped (system prompts arrive in v0.5). Conversations with an
    unknown role, an empty message or no assistant reply are rejected.
    """
    turns: List[Turn] = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            continue
        if role not in ROLE_TOKEN:
            return None
        text = normalize_text(m.get("content") or "").strip()
        if not text:
            return None
        turns.append((role, text))
    if not any(role == "assistant" for role, _ in turns):
        return None
    return turns


def encode_turn(tokenizer: CharTokenizer, role: str, text: str) -> List[int]:
    return ([tokenizer.special_id(ROLE_TOKEN[role])] + tokenizer.encode(text)
            + [tokenizer.special_id(END)])


def build_examples(tokenizer: CharTokenizer, conversations: Sequence[Sequence[Turn]],
                   block_size: int) -> Tuple[List[Example], Dict[str, int]]:
    """One example per assistant turn, trimmed from the front to fit block_size.

    The user turn right before the reply is always kept; if even that pair is too long,
    the example is dropped and counted.
    """
    examples: List[Example] = []
    dropped = 0
    for turns in conversations:
        encoded = [encode_turn(tokenizer, role, text) for role, text in turns]
        for k, (role, _) in enumerate(turns):
            if role != "assistant":
                continue
            min_start = k - 1 if k >= 1 else 0
            start = 0
            # x and y are ids[:-1] and labels[1:], so a window holds block_size + 1 ids.
            while start < min_start and sum(len(e) for e in encoded[start:k + 1]) > block_size + 1:
                start += 1
            ids = [t for e in encoded[start:k + 1] for t in e]
            if len(ids) > block_size + 1:
                dropped += 1
                continue
            n_target = len(encoded[k]) - 1  # the reply and its <|end|>, not the role token
            labels = [IGNORE_INDEX] * (len(ids) - n_target) + ids[len(ids) - n_target:]
            examples.append((ids, labels))
    return examples, {"examples": len(examples), "dropped_too_long": dropped}


def sft_batch(examples: Sequence[Example], indices: Sequence[int], pad_id: int,
              device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Right-padded batch. Padding sits after the real tokens, so causal attention never
    lets it affect them, and its labels are IGNORE_INDEX so it adds nothing to the loss."""
    rows = [examples[i] for i in indices]
    width = max(len(ids) - 1 for ids, _ in rows)
    x = torch.full((len(rows), width), pad_id, dtype=torch.long)
    y = torch.full((len(rows), width), IGNORE_INDEX, dtype=torch.long)
    for r, (ids, labels) in enumerate(rows):
        n = len(ids) - 1
        x[r, :n] = torch.tensor(ids[:-1], dtype=torch.long)
        y[r, :n] = torch.tensor(labels[1:], dtype=torch.long)
    return x.to(device), y.to(device)


def sft_eval_batches(examples: Sequence[Example], batch_size: int,
                     pad_id: int) -> Callable[[torch.device], Iterator]:
    """Fixed, ordered batches over all examples: every evaluation sees the same data."""
    def batches(device: torch.device):
        for i in range(0, len(examples), batch_size):
            yield sft_batch(examples, range(i, min(i + batch_size, len(examples))), pad_id,
                            device)
    return batches


def build_prompt(tokenizer: CharTokenizer, history: Sequence[Turn], user_msg: str,
                 block_size: int) -> List[int]:
    """Token ids for the model to continue: recent turns + the new message + <|assistant|>.

    Older turns are dropped first so a quarter of the window stays free for the reply.
    """
    turns = [(role, normalize_text(text).strip()) for role, text in history]
    turns.append(("user", normalize_text(user_msg).strip()))
    encoded = [encode_turn(tokenizer, role, text) for role, text in turns]
    tail = [tokenizer.special_id(ASSISTANT)]
    budget = block_size - block_size // 4
    kept: List[List[int]] = []
    total = len(tail)
    for e in reversed(encoded):
        if kept and total + len(e) > budget:
            break
        kept.insert(0, e)
        total += len(e)
    ids = [t for e in kept for t in e] + tail
    return ids[-block_size:]


def read_jsonl(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: Iterable[dict]) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def split_conversations(conversations: Sequence, val_fraction: float,
                        seed: int) -> Tuple[list, list]:
    """Splits by whole conversation, so no conversation appears in both sets."""
    order = list(range(len(conversations)))
    random.Random(seed).shuffle(order)
    n_val = max(1, int(len(order) * val_fraction))
    val_ids = set(order[:n_val])
    train = [c for i, c in enumerate(conversations) if i not in val_ids]
    val = [c for i, c in enumerate(conversations) if i in val_ids]
    return train, val


def prepare_sft(data_dir: str, tokenizer: CharTokenizer, block_size: int, seed: int,
                val_fraction: float = 0.1) -> Tuple[List[Example], List[Example], Dict]:
    """Builds the SFT train and val examples from the files data.prepare_v03 wrote.

    everyday.jsonl is split by conversation (seeded). Our own set comes pre-split into
    own_train.jsonl and own_val.jsonl, whose val questions use wordings never trained on.
    """
    def load(name: str) -> List[List[Turn]]:
        convs = []
        for row in read_jsonl(os.path.join(data_dir, name)):
            turns = clean_conversation(row["messages"])
            if turns:
                convs.append(turns)
        return convs

    everyday = load("everyday.jsonl")
    ev_train, ev_val = split_conversations(everyday, val_fraction, seed)
    own_train, own_val = load("own_train.jsonl"), load("own_val.jsonl")
    train_ex, s_train = build_examples(tokenizer, ev_train + own_train, block_size)
    val_ex, s_val = build_examples(tokenizer, ev_val + own_val, block_size)
    stats = {"everyday_conversations": len(everyday), "own_train_conversations": len(own_train),
             "own_val_conversations": len(own_val), "train_examples": s_train["examples"],
             "val_examples": s_val["examples"],
             "dropped_too_long": s_train["dropped_too_long"] + s_val["dropped_too_long"]}
    return train_ex, val_ex, stats

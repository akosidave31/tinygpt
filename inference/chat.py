"""Chat with a fine-tuned (v0.3 SFT) TinyGPT. Works on CPU or GPU.

From the project root:
    python -m inference.chat --ckpt path/to/sft_run/best.pt
"""
from __future__ import annotations

import argparse
import random
import sys
from typing import List, Optional, Sequence, Tuple

import torch

from data.chat import END, USER, Turn, build_prompt
from data.tokenizer import CharTokenizer
from model.tinygpt import TinyGPT
from training.checkpoint import load_checkpoint
from training.train import resolve_device


def chat_reply(model: TinyGPT, tokenizer: CharTokenizer, history: Sequence[Turn],
               user_msg: str, max_new_tokens: int = 300, temperature: float = 0.7,
               top_k: Optional[int] = 40, seed: Optional[int] = None) -> Tuple[str, bool]:
    """Returns (reply, stopped). stopped=False means the reply hit max_new_tokens
    without the model ending its turn."""
    device = next(model.parameters()).device
    ids = build_prompt(tokenizer, history, user_msg, model.config.block_size)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    seed = seed if seed is not None else random.randrange(2 ** 31)
    gen = torch.Generator(device=device).manual_seed(seed)
    end, user = tokenizer.special_id(END), tokenizer.special_id(USER)
    out = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k or None,
                         generator=gen, stop_ids=[end, user])
    new = out[0, x.size(1):].tolist()
    stopped = bool(new) and new[-1] in (end, user)
    if stopped:
        new = new[:-1]
    return tokenizer.decode(new, skip_specials=True).strip(), stopped


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Chat with TinyGPT")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--tokens", type=int, default=300)
    args = parser.parse_args(argv)

    loaded = load_checkpoint(args.ckpt, device=resolve_device(args.device))
    model, tok = loaded["model"], loaded["tokenizer"]
    print(f"TinyGPT ready (step {loaded['step']}, val {loaded['best_val_loss']:.4f}). "
          "Commands: :reset  :temp 0.5  :quit")
    history: List[Turn] = []
    temperature = args.temperature
    while True:
        try:
            msg = input("\nYou: ").strip()
        except EOFError:
            break
        if not msg:
            continue
        if msg in (":quit", ":q"):
            break
        if msg == ":reset":
            history = []
            print("(conversation cleared)")
            continue
        if msg.startswith(":temp "):
            temperature = float(msg.split()[1])
            print(f"(temperature {temperature})")
            continue
        reply, stopped = chat_reply(model, tok, history, msg, args.tokens, temperature,
                                    args.top_k)
        print(f"\nTinyGPT: {reply}" + ("" if stopped else "  [cut off]"))
        history += [("user", msg), ("assistant", reply)]
    return 0


if __name__ == "__main__":
    sys.exit(main())

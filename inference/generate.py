"""Text generation from a saved checkpoint. Works on CPU or GPU.

From the project root:
    python -m inference.generate --ckpt path/to/best.pt --prompt "ROMEO:" --tokens 500
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Optional, Tuple

import torch

from data.tokenizer import CharTokenizer
from model.tinygpt import TinyGPT
from training.checkpoint import load_checkpoint
from training.train import resolve_device


def generate_text(model: TinyGPT, tokenizer: CharTokenizer, prompt: str,
                  max_new_tokens: int = 300, temperature: float = 0.8,
                  top_k: Optional[int] = 40, seed: int = 42) -> Tuple[str, int]:
    """Returns (prompt + generated text, number of prompt characters dropped as unknown)."""
    device = next(model.parameters()).device
    ids = tokenizer.encode(prompt, strict=False)
    dropped = len(prompt) - len(ids)
    if not ids:  # empty prompt: start from a newline if the vocabulary has one
        ids = [tokenizer.stoi["\n"]] if "\n" in tokenizer.stoi else [0]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    out = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k, generator=gen)
    return tokenizer.decode(out[0].tolist()), dropped


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate text with TinyGPT")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40, help="0 disables top-k filtering")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    loaded = load_checkpoint(args.ckpt, device=device)
    model, tok = loaded["model"], loaded["tokenizer"]
    print(f"checkpoint step {loaded['step']} | best val {loaded['best_val_loss']:.4f} | "
          f"{model.num_parameters():,} params | device {device}")
    t0 = time.time()
    text, dropped = generate_text(model, tok, args.prompt, args.tokens, args.temperature,
                                  args.top_k if args.top_k > 0 else None, args.seed)
    dt = time.time() - t0
    if dropped:
        print(f"warning: dropped {dropped} prompt character(s) not in the vocabulary")
    print(f"generated {args.tokens} tokens in {dt:.2f}s ({args.tokens / max(dt, 1e-9):.0f} tok/s)")
    print("-" * 72)
    print(text)
    print("-" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())

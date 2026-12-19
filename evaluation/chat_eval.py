"""Instruction-following checks: the pretrained base model vs the chat (SFT) model.

All prompts are held-out wordings never used in training (see data/own_chats.py). For
each prompt, several seeded samples are drawn and scored on:
- stop rate: the reply ends with <|end|> on its own instead of running on
- keyword hit: the reply contains an expected word (for example "TinyGPT" for the name)
Keyword checks are a rough signal, not a measure of quality; the printed replies are
the real evidence.

From the project root:
    python -m evaluation.chat_eval --base path/pretrain/best.pt --sft path/sft/best.pt
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Any, Dict, List, Sequence

from data.own_chats import held_out_prompts
from inference.chat import chat_reply
from training.checkpoint import load_checkpoint, write_json
from training.train import resolve_device

OPEN_PROMPTS = [
    "What is a good way to start the morning?",
    "Why do plants need water?",
    "Can you tell me a short story about a cat?",
]


def keyword_hit(reply: str, keywords: Sequence[str]) -> bool:
    """True if any keyword appears as whole words (case-insensitive)."""
    text = " " + re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]+", " ", reply.lower())) + " "
    return any(f" {k.lower()} " in text for k in keywords)


def score_model(model, tok, samples: int, max_new_tokens: int, temperature: float,
                top_k: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for name, prompt, keywords in held_out_prompts():
        hits = stops = 0
        lengths: List[int] = []
        first = ""
        for seed in range(samples):
            reply, stopped = chat_reply(model, tok, [], prompt, max_new_tokens, temperature,
                                        top_k, seed=seed)
            stops += int(stopped)
            hits += int(keyword_hit(reply, keywords))
            lengths.append(len(reply))
            if seed == 0:
                first = reply
        rows.append({"check": name, "prompt": prompt, "keyword_hits": hits, "stops": stops,
                     "samples": samples, "mean_chars": sum(lengths) / len(lengths),
                     "sample_reply": first})
    total = samples * len(rows)
    return {"rows": rows,
            "stop_rate": sum(r["stops"] for r in rows) / total,
            "keyword_rate": sum(r["keyword_hits"] for r in rows) / total}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="TinyGPT chat evaluation")
    parser.add_argument("--base", required=True, help="pretrained (stage 1) checkpoint")
    parser.add_argument("--sft", required=True, help="chat fine-tuned (stage 2) checkpoint")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    device = resolve_device(args.device)

    results: Dict[str, Any] = {"settings": vars(args)}
    models = {}
    for label, path in (("base", args.base), ("sft", args.sft)):
        loaded = load_checkpoint(path, device=device)
        models[label] = (loaded["model"], loaded["tokenizer"])
        print(f"scoring {label} ({path}) ...", flush=True)
        results[label] = score_model(loaded["model"], loaded["tokenizer"], args.samples,
                                     args.tokens, args.temperature, args.top_k)

    n = args.samples
    print(f"\n{'check':<10} {'base hit':>9} {'base stop':>10} {'sft hit':>8} {'sft stop':>9}")
    for b, s in zip(results["base"]["rows"], results["sft"]["rows"]):
        print(f"{b['check']:<10} {b['keyword_hits']:>6}/{n} {b['stops']:>7}/{n} "
              f"{s['keyword_hits']:>5}/{n} {s['stops']:>6}/{n}")
    for label in ("base", "sft"):
        r = results[label]
        print(f"{label}: stop rate {r['stop_rate']:.0%} | keyword rate {r['keyword_rate']:.0%}")

    print("\nSFT replies to held-out prompts (seed 0):")
    for row in results["sft"]["rows"]:
        print(f"\nYou: {row['prompt']}\nTinyGPT: {row['sample_reply']}")
    print("\nSFT replies to open questions (seed 0):")
    model, tok = models["sft"]
    results["open"] = []
    for prompt in OPEN_PROMPTS:
        reply, stopped = chat_reply(model, tok, [], prompt, args.tokens, args.temperature,
                                    args.top_k, seed=0)
        results["open"].append({"prompt": prompt, "reply": reply, "stopped": stopped})
        print(f"\nYou: {prompt}\nTinyGPT: {reply}" + ("" if stopped else "  [cut off]"))

    out_path = os.path.join(os.path.dirname(os.path.abspath(args.sft)), "chat_eval.json")
    write_json(out_path, results)
    print(f"\nsaved {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

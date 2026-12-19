"""v0.3 stage 2: supervised fine-tuning (SFT) on chats, starting from a pretrained model.

From the project root:
    python -u -m training.sft --data_dir /path/data/v0.3 \\
        --base_ckpt /path/checkpoints/v0.3/pretrain_<...>/best.pt --out_root /path/checkpoints

Only the assistant's replies are trained on (see data/chat.py). Writes
<out_root>/v0.3/sft_<timestamp>/ and LATEST_SFT.txt on success.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import replace
from typing import Any, Callable, Dict, Optional, Sequence

import torch

from config.model_config import ModelConfig, TrainConfig, get_preset
from data.chat import END, Example, prepare_sft, sft_batch, sft_eval_batches
from data.tokenizer import CharTokenizer
from training.checkpoint import load_checkpoint
from training.train import Batch, describe_overrides, fit, launch

TRAIN_EVAL_EXAMPLES = 512  # fixed sample of training examples used to report train loss


def train_sft(model_config: ModelConfig, train_config: TrainConfig, tokenizer: CharTokenizer,
              train_examples: Sequence[Example], val_examples: Sequence[Example], run_dir: str,
              log: Callable[[str], None] = print,
              init_state: Optional[Dict[str, torch.Tensor]] = None,
              extra_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not train_examples or not val_examples:
        raise ValueError("SFT needs at least one train and one val example")
    cfg = train_config
    pad = tokenizer.special_id(END)

    def train_batch(gen: torch.Generator, device: torch.device) -> Batch:
        idx = torch.randint(len(train_examples), (cfg.batch_size,), generator=gen).tolist()
        return sft_batch(train_examples, idx, pad, device)

    stride = max(1, len(train_examples) // TRAIN_EVAL_EXAMPLES)
    train_eval = list(train_examples)[::stride][:TRAIN_EVAL_EXAMPLES]
    eval_sets = {"train": sft_eval_batches(train_eval, cfg.batch_size, pad),
                 "val": sft_eval_batches(val_examples, cfg.batch_size, pad)}
    extra = {"train_examples": len(train_examples), "val_examples": len(val_examples),
             **(extra_metrics or {})}
    return fit(model_config, cfg, tokenizer, train_batch, eval_sets, run_dir, log, stage="sft",
               init_state=init_state, extra_metrics=extra,
               data_info=f"{len(train_examples):,} train / {len(val_examples):,} val examples "
                         "(loss on assistant replies only)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="TinyGPT v0.3 chat fine-tuning")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--base_ckpt", required=True)
    parser.add_argument("--out_root", required=True)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--max_iters", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--early_stop_patience", type=int, default=None)
    args = parser.parse_args(argv)

    base = load_checkpoint(args.base_ckpt)
    tok = CharTokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))
    if base["tokenizer"] != tok:
        raise ValueError("The base checkpoint's tokenizer differs from the one in --data_dir")
    preset_model, cfg = get_preset("sft")
    overrides = {k: v for k, v in (("max_iters", args.max_iters), ("seed", args.seed),
                                   ("device", args.device),
                                   ("early_stop_patience", args.early_stop_patience))
                 if v is not None}
    if overrides:
        cfg = replace(cfg, **overrides)
    dropout = args.dropout if args.dropout is not None else preset_model.dropout
    if args.dropout is not None:
        overrides["dropout"] = args.dropout
    model_cfg = replace(base["model_config"], dropout=dropout)

    train_ex, val_ex, stats = prepare_sft(args.data_dir, tok, model_cfg.block_size, cfg.seed)
    init_state = base["model"].state_dict()
    header = [f"stage: sft | base: {args.base_ckpt} (step {base['step']}, "
              f"val {base['best_val_loss']:.4f})",
              "sft data: " + ", ".join(f"{k} {v:,}" for k, v in stats.items()),
              f"overrides: {describe_overrides(overrides)}"]
    run_name = args.run_name or time.strftime("sft_%Y%m%d_%H%M%S")
    return launch(args.out_root, run_name, "LATEST_SFT.txt", header,
                  lambda run_dir, log: train_sft(model_cfg, cfg, tok, train_ex, val_ex, run_dir,
                                                 log, init_state=init_state,
                                                 extra_metrics={"base_checkpoint": args.base_ckpt,
                                                                **stats}))


if __name__ == "__main__":
    sys.exit(main())

"""v0.3 stage 1: learn plain English from TinyStories.

From the project root (after data.prepare_v03):
    python -u -m training.pretrain --data_dir /path/data/v0.3 --out_root /path/checkpoints

Writes <out_root>/v0.3/pretrain_<timestamp>/ and LATEST_PRETRAIN.txt on success.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import replace

from config.model_config import get_preset
from data.tinystories import load_ids
from data.tokenizer import CharTokenizer
from training.train import describe_overrides, launch, train_lm


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="TinyGPT v0.3 pretraining on TinyStories")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out_root", required=True)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--max_iters", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    model_cfg, cfg = get_preset("ts_pretrain")
    overrides = {k: v for k, v in (("max_iters", args.max_iters), ("seed", args.seed),
                                   ("device", args.device)) if v is not None}
    if overrides:
        cfg = replace(cfg, **overrides)
    tok = CharTokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))
    model_cfg = replace(model_cfg, vocab_size=tok.vocab_size)
    train_data = load_ids(os.path.join(args.data_dir, "ts_train.bin"))
    val_data = load_ids(os.path.join(args.data_dir, "ts_val.bin"))
    for name, data in (("train", train_data), ("val", val_data)):
        if int(data.max()) >= tok.vocab_size:
            raise ValueError(f"{name} token file has ids outside the vocabulary; "
                             "re-run data.prepare_v03")

    run_name = args.run_name or time.strftime("pretrain_%Y%m%d_%H%M%S")
    return launch(args.out_root, run_name, "LATEST_PRETRAIN.txt",
                  [f"stage: pretrain (TinyStories) | overrides: {describe_overrides(overrides)}"],
                  lambda run_dir, log: train_lm(model_cfg, cfg, tok, train_data, val_data,
                                                run_dir, log, stage="pretrain"))


if __name__ == "__main__":
    sys.exit(main())

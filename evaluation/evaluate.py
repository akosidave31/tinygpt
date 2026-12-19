"""Re-evaluates a saved checkpoint and checks it against the loss stored at save time.

From the project root:
    v0.1 character model:   python -m evaluation.evaluate --ckpt .../best.pt --data tinyshakespeare.txt --check_stored
    v0.3 pretrain or SFT:   python -m evaluation.evaluate --ckpt .../best.pt --data_dir .../data/v0.3 --check_stored

The checkpoint records its stage, which decides how the validation set is rebuilt.
With the same device type and eval settings as training, the recomputed val loss
should match the stored one; a mismatch means the reload is broken.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, Optional

import torch

from data.chat import END, prepare_sft, sft_eval_batches
from data.dataset import load_text, train_val_split
from data.tinystories import load_ids
from training.checkpoint import load_checkpoint
from training.train import evaluate_batches, lm_eval_batches, resolve_device


def evaluate_checkpoint(ckpt_path: str, data_path: Optional[str] = None,
                        data_dir: Optional[str] = None, device: str = "auto",
                        eval_iters: Optional[int] = None,
                        batch_size: Optional[int] = None) -> Dict[str, Any]:
    dev = resolve_device(device)
    loaded = load_checkpoint(ckpt_path, device=dev)
    model, tok = loaded["model"], loaded["tokenizer"]
    mcfg, tcfg = loaded["model_config"], loaded["train_config"]
    stage = loaded["metrics"].get("stage", "char_lm")  # v0.1 checkpoints have no stage
    use_amp = bool(tcfg.amp and dev.type == "cuda")
    iters = eval_iters or tcfg.eval_iters
    bs = batch_size or tcfg.batch_size

    if stage == "char_lm":
        if not data_path:
            raise ValueError("--data (the Tiny Shakespeare text file) is needed for this checkpoint")
        data = torch.tensor(tok.encode(load_text(data_path)), dtype=torch.long)
        _, val_data = train_val_split(data, tcfg.val_fraction, mcfg.block_size)
        batches = lm_eval_batches(val_data, bs, mcfg.block_size, iters, tcfg.seed + 1)
        same = iters == tcfg.eval_iters and bs == tcfg.batch_size
    elif stage == "pretrain":
        if not data_dir:
            raise ValueError("--data_dir is needed for a v0.3 checkpoint")
        val_data = load_ids(os.path.join(data_dir, "ts_val.bin"))
        batches = lm_eval_batches(val_data, bs, mcfg.block_size, iters, tcfg.seed + 1)
        same = iters == tcfg.eval_iters and bs == tcfg.batch_size
    elif stage == "sft":
        if not data_dir:
            raise ValueError("--data_dir is needed for a v0.3 checkpoint")
        _, val_examples, _ = prepare_sft(data_dir, tok, mcfg.block_size, tcfg.seed)
        batches = sft_eval_batches(val_examples, bs, tok.special_id(END))
        same = bs == tcfg.batch_size
    else:
        raise ValueError(f"Unknown checkpoint stage {stage!r}")

    val_loss = evaluate_batches(model, batches(dev), dev, use_amp)
    trained_on = loaded["metrics"].get("device_type")
    return {
        "stage": stage,
        "checkpoint_step": loaded["step"],
        "parameters": model.num_parameters(),
        "device": str(dev),
        "trained_on": trained_on,
        "eval_iters": iters if stage != "sft" else "all val examples",
        "batch_size": bs,
        "val_loss": val_loss,
        "stored_best_val_loss": loaded["best_val_loss"],
        "same_settings_as_training": same and trained_on == dev.type,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a TinyGPT checkpoint")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data", default=None, help="text file (v0.1 character model)")
    parser.add_argument("--data_dir", default=None, help="prepared data folder (v0.3)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--eval_iters", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--check_stored", action="store_true",
                        help="fail if the recomputed val loss differs from the stored value")
    parser.add_argument("--tolerance", type=float, default=1e-2)
    args = parser.parse_args(argv)

    r = evaluate_checkpoint(args.ckpt, args.data, args.data_dir, args.device, args.eval_iters,
                            args.batch_size)
    for key, value in r.items():
        print(f"{key:>26}: {value}")
    if not args.check_stored:
        return 0
    if not r["same_settings_as_training"]:
        print("reload check: SKIPPED (device type or eval settings differ from training)")
        return 2
    diff = abs(r["val_loss"] - r["stored_best_val_loss"])
    ok = diff <= args.tolerance
    print(f"reload check: |recomputed - stored| = {diff:.6f} (tolerance {args.tolerance}) -> "
          f"{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

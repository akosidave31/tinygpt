"""Re-evaluates a saved checkpoint and checks it against the loss stored at save time.

From the project root:
    python -m evaluation.evaluate --ckpt path/to/best.pt --data path/to/tinyshakespeare.txt --check_stored

With the same device type and eval settings as training, the recomputed
validation loss should match the stored one. A mismatch means the reload is
broken (wrong weights, tokenizer, split or config).
"""
from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, Optional

import torch

from data.dataset import load_text, train_val_split
from training.checkpoint import load_checkpoint
from training.train import estimate_loss, resolve_device


def evaluate_checkpoint(ckpt_path: str, data_path: str, device: str = "auto",
                        eval_iters: Optional[int] = None,
                        batch_size: Optional[int] = None) -> Dict[str, Any]:
    dev = resolve_device(device)
    loaded = load_checkpoint(ckpt_path, device=dev)
    model, tok = loaded["model"], loaded["tokenizer"]
    mcfg, tcfg = loaded["model_config"], loaded["train_config"]

    data = torch.tensor(tok.encode(load_text(data_path)), dtype=torch.long)
    _, val_data = train_val_split(data, tcfg.val_fraction, mcfg.block_size)
    use_amp = bool(tcfg.amp and dev.type == "cuda")
    iters = eval_iters or tcfg.eval_iters
    bs = batch_size or tcfg.batch_size
    losses = estimate_loss(model, {"val": val_data}, bs, mcfg.block_size, iters, dev, use_amp,
                           seed=tcfg.seed + 1)  # same eval seed as training
    trained_on = loaded["metrics"].get("device_type")
    return {
        "checkpoint_step": loaded["step"],
        "parameters": model.num_parameters(),
        "device": str(dev),
        "trained_on": trained_on,
        "eval_iters": iters,
        "batch_size": bs,
        "val_loss": losses["val"],
        "stored_best_val_loss": loaded["best_val_loss"],
        "same_settings_as_training": (iters == tcfg.eval_iters and bs == tcfg.batch_size
                                      and trained_on == dev.type),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a TinyGPT checkpoint")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--eval_iters", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--check_stored", action="store_true",
                        help="fail if the recomputed val loss differs from the stored value")
    parser.add_argument("--tolerance", type=float, default=1e-2)
    args = parser.parse_args(argv)

    r = evaluate_checkpoint(args.ckpt, args.data, args.device, args.eval_iters, args.batch_size)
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

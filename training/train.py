"""TinyGPT v0.1 training loop.

From the project root:
    python -u -m training.train --preset t4 --data /path/tinyshakespeare.txt --out_root /path/checkpoints

Each run writes to <out_root>/v0.1/run_<timestamp>/:
    best.pt, last.pt, config.json, tokenizer.json, metrics.json, train.log, code_snapshot.zip
"""
from __future__ import annotations

import argparse
import contextlib
import math
import os
import random
import sys
import time
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional

import torch

from config.model_config import VERSION, VERSION_TAG, ModelConfig, TrainConfig, get_preset
from data.dataset import download_tiny_shakespeare, get_batch, load_text, train_val_split
from data.tokenizer import CharTokenizer
from model.tinygpt import TinyGPT
from training.checkpoint import new_run_dir, save_checkpoint, snapshot_code, write_json
from training.early_stopping import EarlyStopping
from training.optimizer import configure_optimizer, get_lr

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no GPU is available "
                           "(Colab: Runtime > Change runtime type > T4 GPU)")
    return device


def autocast_context(device: torch.device, enabled: bool):
    """fp16 autocast on CUDA; a no-op everywhere else."""
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # older PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def gpu_peak_mib(device: torch.device) -> Optional[float]:
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / 2 ** 20


@torch.no_grad()
def estimate_loss(model: TinyGPT, splits: Dict[str, torch.Tensor], batch_size: int,
                  block_size: int, eval_iters: int, device: torch.device, use_amp: bool,
                  seed: int) -> Dict[str, float]:
    """Mean loss over eval_iters batches per split, with dropout off.

    Each split's generator is re-seeded every call, so every evaluation sees the
    same batches and the numbers are comparable across steps and after reloading.
    """
    was_training = model.training
    model.eval()
    out: Dict[str, float] = {}
    try:
        for name, data in splits.items():
            gen = torch.Generator().manual_seed(seed)
            total = 0.0
            for _ in range(eval_iters):
                x, y = get_batch(data, batch_size, block_size, generator=gen, device=device)
                with autocast_context(device, use_amp):
                    _, loss = model(x, y)
                total += loss.item()
            out[name] = total / eval_iters
    finally:
        model.train(was_training)
    return out


def train(model_config: ModelConfig, train_config: TrainConfig, text: str, run_dir: str,
          log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Trains a TinyGPT on `text` and writes checkpoints and metrics into run_dir."""
    cfg = train_config
    os.makedirs(run_dir, exist_ok=True)
    t_start = time.time()
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    use_amp = bool(cfg.amp and device.type == "cuda")

    tokenizer = CharTokenizer.fit(text)
    model_config = replace(model_config, vocab_size=tokenizer.vocab_size)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    train_data, val_data = train_val_split(data, cfg.val_fraction, model_config.block_size)
    tokenizer.save(os.path.join(run_dir, "tokenizer.json"))
    write_json(os.path.join(run_dir, "config.json"),
               {"tinygpt_version": VERSION, "model": model_config.to_dict(),
                "train": cfg.to_dict()})

    model = TinyGPT(model_config).to(device)
    n_params = model.num_parameters()
    optimizer = configure_optimizer(model, cfg.weight_decay, cfg.learning_rate,
                                    (cfg.beta1, cfg.beta2))
    scaler = make_grad_scaler(use_amp)
    batch_gen = torch.Generator().manual_seed(cfg.seed)
    eval_seed = cfg.seed + 1
    tokens_per_step = cfg.batch_size * model_config.block_size
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    log(f"TinyGPT {VERSION} | device {device_name} | fp16 AMP {'on' if use_amp else 'off'} "
        f"| torch {torch.__version__}")
    log(f"data: {len(text):,} chars | vocab {tokenizer.vocab_size} | "
        f"train {len(train_data):,} tokens | val {len(val_data):,} tokens")
    log(f"model: {n_params:,} parameters ({n_params / 1e6:.2f}M) | {model_config.n_layer} layers, "
        f"{model_config.n_head} heads, {model_config.n_embd} dim, context {model_config.block_size}")
    log(f"training: {cfg.max_iters} steps x batch {cfg.batch_size} x {model_config.block_size} "
        f"tokens | lr {cfg.learning_rate:g} -> {cfg.min_lr:g} | seed {cfg.seed}")
    patience_txt = (f"after {cfg.early_stop_patience} evals "
                    f"({cfg.early_stop_patience * cfg.eval_interval:,} steps) without improvement"
                    if cfg.early_stop_patience else "off")
    log(f"regularization: dropout {model_config.dropout} | weight decay {cfg.weight_decay} | "
        f"early stop {patience_txt}")
    log(f"sanity: a random model should start near ln({tokenizer.vocab_size}) = "
        f"{math.log(tokenizer.vocab_size):.3f}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: List[Dict[str, float]] = []
    best_val, best_step = math.inf, -1
    stopper = EarlyStopping(cfg.early_stop_patience)
    stopped_early = False
    model.train()
    t_loop = time.time()
    t_window, steps_in_window = t_loop, 0

    def checkpoint_metrics() -> Dict[str, Any]:
        return {"history": list(history), "device_type": device.type}

    for step in range(cfg.max_iters + 1):
        lr = get_lr(step, cfg.learning_rate, cfg.min_lr, cfg.warmup_iters, cfg.max_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if step % cfg.eval_interval == 0 or step == cfg.max_iters:
            losses = estimate_loss(model, {"train": train_data, "val": val_data}, cfg.batch_size,
                                   model_config.block_size, cfg.eval_iters, device, use_amp,
                                   eval_seed)
            if not all(math.isfinite(v) for v in losses.values()):
                raise FloatingPointError(f"Non-finite eval loss at step {step}: {losses}")
            history.append({"step": step, "train_loss": losses["train"],
                            "val_loss": losses["val"], "lr": lr})
            note = ""
            if losses["val"] < best_val:
                best_val, best_step = losses["val"], step
                save_checkpoint(os.path.join(run_dir, "best.pt"), model=model,
                                model_config=model_config, train_config=cfg, tokenizer=tokenizer,
                                step=step, best_val_loss=best_val, optimizer=optimizer,
                                scaler=scaler, metrics=checkpoint_metrics())
                note = " | saved best.pt"
            save_checkpoint(os.path.join(run_dir, "last.pt"), model=model,
                            model_config=model_config, train_config=cfg, tokenizer=tokenizer,
                            step=step, best_val_loss=best_val, optimizer=optimizer,
                            scaler=scaler, metrics=checkpoint_metrics())
            mem = gpu_peak_mib(device)
            mem_txt = f" | peak GPU mem {mem:.0f} MiB" if mem is not None else ""
            log(f"[eval] step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                f"| lr {lr:.2e}{mem_txt}{note}")
            if stopper.update(losses["val"]):
                stopped_early = True
                log(f"[early stop] no val improvement in {cfg.early_stop_patience} evals; "
                    f"stopping at step {step} (best val {best_val:.4f} at step {best_step})")
                break
            t_window, steps_in_window = time.time(), 0  # keep eval time out of ms/iter

        if step == cfg.max_iters:
            break

        x, y = get_batch(train_data, cfg.batch_size, model_config.block_size,
                         generator=batch_gen, device=device)
        with autocast_context(device, use_amp):
            _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at step {step}: {loss.item()}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)  # so clipping sees the true gradient size
        max_norm = cfg.grad_clip if cfg.grad_clip > 0 else float("inf")
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        scaler.step(optimizer)  # skipped automatically if fp16 gradients overflowed
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        steps_in_window += 1

        if step % cfg.log_interval == 0:
            loss_val = loss.item()
            now = time.time()
            dt = max((now - t_window) / max(1, steps_in_window), 1e-9)
            log(f"iter {step:5d} | loss {loss_val:.4f} | lr {lr:.2e} | grad norm "
                f"{float(grad_norm):.3f} | {dt * 1000:.1f} ms/iter | {tokens_per_step / dt:,.0f} tok/s")
            t_window, steps_in_window = now, 0

    train_time = time.time() - t_loop
    mem = gpu_peak_mib(device)
    final = history[-1]
    metrics: Dict[str, Any] = {
        "tinygpt_version": VERSION,
        "torch_version": str(torch.__version__),
        "device": device_name,
        "amp_fp16": use_amp,
        "parameters": n_params,
        "dropout": model_config.dropout,
        "early_stop_patience": cfg.early_stop_patience,
        "stopped_early": stopped_early,
        "last_step": final["step"],
        "vocab_size": tokenizer.vocab_size,
        "train_tokens": len(train_data),
        "val_tokens": len(val_data),
        "max_iters": cfg.max_iters,
        "tokens_per_step": tokens_per_step,
        "train_time_sec": round(train_time, 1),
        "total_time_sec": round(time.time() - t_start, 1),
        "peak_gpu_mem_mib": round(mem, 1) if mem is not None else None,
        "final_train_loss": final["train_loss"],
        "final_val_loss": final["val_loss"],
        "best_val_loss": best_val,
        "best_step": best_step,
        "history": history,
    }
    write_json(os.path.join(run_dir, "metrics.json"), metrics)
    log("-" * 72)
    mem_txt = f" | peak GPU mem {mem:.0f} MiB" if mem is not None else ""
    stop_txt = f" | stopped early at step {final['step']}" if stopped_early else ""
    log(f"done in {train_time / 60:.1f} min | best val {best_val:.4f} at step {best_step} | "
        f"final train {final['train_loss']:.4f} val {final['val_loss']:.4f}{mem_txt}{stop_txt}")
    return metrics


def _make_logger(path: str):
    handle = open(path, "a", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        handle.write(msg + "\n")
        handle.flush()

    return log, handle


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train TinyGPT v0.1")
    parser.add_argument("--preset", default="t4", choices=["t4", "cpu_smoke"])
    parser.add_argument("--data", default=os.path.join(PROJECT_ROOT, "data", "tinyshakespeare.txt"))
    parser.add_argument("--out_root", default=os.path.join(PROJECT_ROOT, "checkpoints"))
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--max_iters", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--early_stop_patience", type=int, default=None,
                        help="evals without val improvement before stopping; 0 = off")
    args = parser.parse_args(argv)

    model_cfg, train_cfg = get_preset(args.preset)
    overrides = {k: v for k, v in (("max_iters", args.max_iters), ("device", args.device),
                                   ("seed", args.seed),
                                   ("early_stop_patience", args.early_stop_patience))
                 if v is not None}
    if overrides:
        train_cfg = replace(train_cfg, **overrides)
    if args.dropout is not None:
        model_cfg = replace(model_cfg, dropout=args.dropout)
        overrides["dropout"] = args.dropout

    download_tiny_shakespeare(args.data)
    text = load_text(args.data)
    run_dir = new_run_dir(args.out_root, VERSION_TAG, args.run_name)
    n_files = snapshot_code(PROJECT_ROOT, os.path.join(run_dir, "code_snapshot.zip"))
    log, handle = _make_logger(os.path.join(run_dir, "train.log"))
    try:
        log(f"run dir: {run_dir}")
        changed = ", ".join(f"{k}={v}" for k, v in overrides.items()) or "none"
        log(f"preset: {args.preset} | overrides: {changed} | code snapshot: {n_files} files")
        train(model_cfg, train_cfg, text, run_dir, log=log)
    except KeyboardInterrupt:
        log("Interrupted. best.pt and last.pt hold the last saved state.")
        return 130
    except Exception as exc:
        log(f"ERROR: {type(exc).__name__}: {exc}")
        raise
    finally:
        handle.close()

    pointer = os.path.join(args.out_root, VERSION_TAG, "LATEST_RUN.txt")
    with open(pointer, "w", encoding="utf-8") as f:
        f.write(run_dir + "\n")
    print(f"LATEST_RUN.txt -> {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""TinyGPT training loop.

fit() is the one loop every stage uses: warmup + cosine LR, AdamW, fp16 autocast on CUDA,
gradient clipping, fixed evaluation sets, best/last checkpoints and early stopping.
Callers only say how to draw a training batch and which batches to evaluate on:

- train():     v0.1 Shakespeare character model from a text file (the CLI below)
- train_lm():  any token stream, e.g. TinyStories (training/pretrain.py)
- train_sft(): chat fine-tuning with a masked loss (training/sft.py)

CLI for the v0.1 character model, from the project root:
    python -u -m training.train --preset t4 --data /path/tinyshakespeare.txt --out_root /path/checkpoints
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
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from config.model_config import VERSION, VERSION_TAG, ModelConfig, TrainConfig, get_preset
from data.dataset import download_tiny_shakespeare, get_batch, load_text, train_val_split
from data.tokenizer import CharTokenizer
from model.tinygpt import TinyGPT
from training.checkpoint import new_run_dir, save_checkpoint, snapshot_code, write_json
from training.early_stopping import EarlyStopping
from training.optimizer import configure_optimizer, get_lr

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IGNORE_INDEX = -100  # targets with this value are not trained on (see data/chat.py)

Batch = Tuple[torch.Tensor, torch.Tensor]
BatchFn = Callable[[torch.Generator, torch.device], Batch]
EvalFn = Callable[[torch.device], Iterable[Batch]]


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
def evaluate_batches(model: TinyGPT, batches: Iterable[Batch], device: torch.device,
                     use_amp: bool) -> float:
    """Mean loss per target token over the batches, with dropout off.

    Weighting by target tokens matters for SFT, where batches hold different numbers of
    unmasked targets; for plain language modeling every batch has the same count.
    """
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    try:
        for x, y in batches:
            with autocast_context(device, use_amp):
                _, loss = model(x, y)
            n = int((y != IGNORE_INDEX).sum().item())
            total += loss.item() * n
            count += n
    finally:
        model.train(was_training)
    if count == 0:
        raise ValueError("Evaluation batches contain no target tokens")
    return total / count


def lm_eval_batches(data: torch.Tensor, batch_size: int, block_size: int, eval_iters: int,
                    seed: int) -> EvalFn:
    """eval_iters random windows, re-seeded on every call so each evaluation (and every
    reload check later) sees exactly the same batches."""
    def batches(device: torch.device):
        gen = torch.Generator().manual_seed(seed)
        for _ in range(eval_iters):
            yield get_batch(data, batch_size, block_size, generator=gen, device=device)
    return batches


def estimate_loss(model: TinyGPT, splits: Dict[str, torch.Tensor], batch_size: int,
                  block_size: int, eval_iters: int, device: torch.device, use_amp: bool,
                  seed: int) -> Dict[str, float]:
    """Language-model loss per split (kept for evaluate.py and older notebooks)."""
    return {name: evaluate_batches(model, lm_eval_batches(data, batch_size, block_size,
                                                          eval_iters, seed)(device),
                                   device, use_amp)
            for name, data in splits.items()}


def fit(model_config: ModelConfig, train_config: TrainConfig, tokenizer: CharTokenizer,
        train_batch: BatchFn, eval_sets: Dict[str, EvalFn], run_dir: str,
        log: Callable[[str], None] = print, *, stage: str = "char_lm",
        init_state: Optional[Dict[str, torch.Tensor]] = None,
        extra_metrics: Optional[Dict[str, Any]] = None, data_info: str = "") -> Dict[str, Any]:
    """Trains a TinyGPT and writes best.pt, last.pt, config.json, tokenizer.json and
    metrics.json into run_dir. eval_sets must have "train" and "val" entries; best.pt
    and early stopping follow the "val" loss."""
    cfg = train_config
    if "train" not in eval_sets or "val" not in eval_sets:
        raise ValueError("eval_sets needs 'train' and 'val' entries")
    if model_config.vocab_size != tokenizer.vocab_size:
        raise ValueError(f"Model vocab {model_config.vocab_size} != tokenizer vocab "
                         f"{tokenizer.vocab_size}")
    os.makedirs(run_dir, exist_ok=True)
    t_start = time.time()
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    use_amp = bool(cfg.amp and device.type == "cuda")
    tokenizer.save(os.path.join(run_dir, "tokenizer.json"))
    write_json(os.path.join(run_dir, "config.json"),
               {"tinygpt_version": VERSION, "stage": stage, "model": model_config.to_dict(),
                "train": cfg.to_dict()})

    model = TinyGPT(model_config)
    if init_state is not None:
        model.load_state_dict(init_state)
    model = model.to(device)
    n_params = model.num_parameters()
    optimizer = configure_optimizer(model, cfg.weight_decay, cfg.learning_rate,
                                    (cfg.beta1, cfg.beta2))
    scaler = make_grad_scaler(use_amp)
    batch_gen = torch.Generator().manual_seed(cfg.seed)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    log(f"TinyGPT {VERSION} | stage {stage} | device {device_name} | "
        f"fp16 AMP {'on' if use_amp else 'off'} | torch {torch.__version__}")
    if data_info:
        log(f"data: {data_info}")
    log(f"model: {n_params:,} parameters ({n_params / 1e6:.2f}M) | {model_config.n_layer} layers, "
        f"{model_config.n_head} heads, {model_config.n_embd} dim, context {model_config.block_size}"
        f" | vocab {model_config.vocab_size}")
    log(f"training: {cfg.max_iters} steps x batch {cfg.batch_size} | "
        f"lr {cfg.learning_rate:g} -> {cfg.min_lr:g} | seed {cfg.seed}")
    patience_txt = (f"after {cfg.early_stop_patience} evals "
                    f"({cfg.early_stop_patience * cfg.eval_interval:,} steps) without improvement"
                    if cfg.early_stop_patience else "off")
    log(f"regularization: dropout {model_config.dropout} | weight decay {cfg.weight_decay} | "
        f"early stop {patience_txt}")
    if init_state is None:
        log(f"sanity: a random model should start near ln({model_config.vocab_size}) = "
            f"{math.log(model_config.vocab_size):.3f}")
    else:
        log("starting from pretrained weights")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: List[Dict[str, float]] = []
    best_val, best_step = math.inf, -1
    stopper = EarlyStopping(cfg.early_stop_patience)
    stopped_early = False
    tokens_seen = 0
    model.train()
    t_loop = time.time()
    t_window, steps_in_window, tokens_in_window = t_loop, 0, 0

    def checkpoint_metrics() -> Dict[str, Any]:
        return {"history": list(history), "device_type": device.type, "stage": stage}

    def save(name: str, step: int) -> None:
        save_checkpoint(os.path.join(run_dir, name), model=model, model_config=model_config,
                        train_config=cfg, tokenizer=tokenizer, step=step,
                        best_val_loss=best_val, optimizer=optimizer, scaler=scaler,
                        metrics=checkpoint_metrics())

    for step in range(cfg.max_iters + 1):
        lr = get_lr(step, cfg.learning_rate, cfg.min_lr, cfg.warmup_iters, cfg.max_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if step % cfg.eval_interval == 0 or step == cfg.max_iters:
            losses = {name: evaluate_batches(model, fn(device), device, use_amp)
                      for name, fn in eval_sets.items()}
            if not all(math.isfinite(v) for v in losses.values()):
                raise FloatingPointError(f"Non-finite eval loss at step {step}: {losses}")
            history.append({"step": step, "train_loss": losses["train"],
                            "val_loss": losses["val"], "lr": lr})
            note = ""
            if losses["val"] < best_val:
                best_val, best_step = losses["val"], step
                save("best.pt", step)
                note = " | saved best.pt"
            save("last.pt", step)
            mem = gpu_peak_mib(device)
            mem_txt = f" | peak GPU mem {mem:.0f} MiB" if mem is not None else ""
            log(f"[eval] step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                f"| lr {lr:.2e}{mem_txt}{note}")
            if stopper.update(losses["val"]):
                stopped_early = True
                log(f"[early stop] no val improvement in {cfg.early_stop_patience} evals; "
                    f"stopping at step {step} (best val {best_val:.4f} at step {best_step})")
                break
            t_window, steps_in_window, tokens_in_window = time.time(), 0, 0

        if step == cfg.max_iters:
            break

        x, y = train_batch(batch_gen, device)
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
        tokens_in_window += x.numel()
        tokens_seen += x.numel()

        if step % cfg.log_interval == 0:
            loss_val = loss.item()
            now = time.time()
            elapsed = max(now - t_window, 1e-9)
            log(f"iter {step:5d} | loss {loss_val:.4f} | lr {lr:.2e} | grad norm "
                f"{float(grad_norm):.3f} | {elapsed * 1000 / max(1, steps_in_window):.1f} ms/iter"
                f" | {tokens_in_window / elapsed:,.0f} tok/s")
            t_window, steps_in_window, tokens_in_window = now, 0, 0

    train_time = time.time() - t_loop
    mem = gpu_peak_mib(device)
    final = history[-1]
    metrics: Dict[str, Any] = {
        "tinygpt_version": VERSION,
        "stage": stage,
        "torch_version": str(torch.__version__),
        "device": device_name,
        "amp_fp16": use_amp,
        "parameters": n_params,
        "dropout": model_config.dropout,
        "early_stop_patience": cfg.early_stop_patience,
        "stopped_early": stopped_early,
        "last_step": final["step"],
        "vocab_size": tokenizer.vocab_size,
        "max_iters": cfg.max_iters,
        "tokens_seen": tokens_seen,
        "train_time_sec": round(train_time, 1),
        "total_time_sec": round(time.time() - t_start, 1),
        "peak_gpu_mem_mib": round(mem, 1) if mem is not None else None,
        "final_train_loss": final["train_loss"],
        "final_val_loss": final["val_loss"],
        "best_val_loss": best_val,
        "best_step": best_step,
        **(extra_metrics or {}),
        "history": history,
    }
    write_json(os.path.join(run_dir, "metrics.json"), metrics)
    log("-" * 72)
    mem_txt = f" | peak GPU mem {mem:.0f} MiB" if mem is not None else ""
    stop_txt = f" | stopped early at step {final['step']}" if stopped_early else ""
    log(f"done in {train_time / 60:.1f} min | best val {best_val:.4f} at step {best_step} | "
        f"final train {final['train_loss']:.4f} val {final['val_loss']:.4f}{mem_txt}{stop_txt}")
    return metrics


def train_lm(model_config: ModelConfig, train_config: TrainConfig, tokenizer: CharTokenizer,
             train_data: torch.Tensor, val_data: torch.Tensor, run_dir: str,
             log: Callable[[str], None] = print, *, stage: str = "char_lm",
             init_state: Optional[Dict[str, torch.Tensor]] = None,
             extra_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Next-token training on token streams (random windows of block_size)."""
    cfg, T = train_config, model_config.block_size

    def train_batch(gen: torch.Generator, device: torch.device) -> Batch:
        return get_batch(train_data, cfg.batch_size, T, generator=gen, device=device)

    eval_seed = cfg.seed + 1
    eval_sets = {"train": lm_eval_batches(train_data, cfg.batch_size, T, cfg.eval_iters, eval_seed),
                 "val": lm_eval_batches(val_data, cfg.batch_size, T, cfg.eval_iters, eval_seed)}
    extra = {"train_tokens": len(train_data), "val_tokens": len(val_data),
             **(extra_metrics or {})}
    return fit(model_config, cfg, tokenizer, train_batch, eval_sets, run_dir, log, stage=stage,
               init_state=init_state, extra_metrics=extra,
               data_info=f"train {len(train_data):,} tokens | val {len(val_data):,} tokens")


def train(model_config: ModelConfig, train_config: TrainConfig, text: str, run_dir: str,
          log: Callable[[str], None] = print) -> Dict[str, Any]:
    """v0.1 character model: vocabulary from the text, contiguous 90/10 split."""
    tokenizer = CharTokenizer.fit(text)
    model_config = replace(model_config, vocab_size=tokenizer.vocab_size)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    train_data, val_data = train_val_split(data, train_config.val_fraction, model_config.block_size)
    log(f"text: {len(text):,} chars | vocab {tokenizer.vocab_size}")
    return train_lm(model_config, train_config, tokenizer, train_data, val_data, run_dir, log)


def _make_logger(path: str):
    handle = open(path, "a", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        handle.write(msg + "\n")
        handle.flush()

    return log, handle


def launch(out_root: str, run_name: Optional[str], pointer_name: str,
           header: Sequence[str], body: Callable[[str, Callable[[str], None]], Any]) -> int:
    """Shared CLI wrapper: new run folder, code snapshot, train.log, and a pointer file
    (written only after success) naming the finished run."""
    run_dir = new_run_dir(out_root, VERSION_TAG, run_name)
    n_files = snapshot_code(PROJECT_ROOT, os.path.join(run_dir, "code_snapshot.zip"))
    log, handle = _make_logger(os.path.join(run_dir, "train.log"))
    try:
        log(f"run dir: {run_dir}")
        for line in header:
            log(line)
        log(f"code snapshot: {n_files} files")
        body(run_dir, log)
    except KeyboardInterrupt:
        log("Interrupted. best.pt and last.pt hold the last saved state.")
        return 130
    except Exception as exc:
        log(f"ERROR: {type(exc).__name__}: {exc}")
        raise
    finally:
        handle.close()
    pointer = os.path.join(out_root, VERSION_TAG, pointer_name)
    with open(pointer, "w", encoding="utf-8") as f:
        f.write(run_dir + "\n")
    print(f"{pointer_name} -> {run_dir}")
    return 0


def describe_overrides(overrides: Dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in overrides.items()) or "none"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train the TinyGPT v0.1 character model")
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
    return launch(args.out_root, args.run_name, "LATEST_RUN.txt",
                  [f"preset: {args.preset} | overrides: {describe_overrides(overrides)}"],
                  lambda run_dir, log: train(model_cfg, train_cfg, text, run_dir, log=log))


if __name__ == "__main__":
    sys.exit(main())

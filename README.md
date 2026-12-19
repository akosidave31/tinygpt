# TinyGPT

A small GPT-style character language model built from scratch in PyTorch.
The goal is to understand and control the whole language-model pipeline,
not to compete with large commercial models.

**Current version: v0.1.1.** v0.1.0 is verified on a Colab T4 (results below).
v0.1.1 adds early stopping and command-line overrides. It counts as verified only after
its own test run passes.

## v0.1 at a glance

| Item | Value |
|---|---|
| Data | Tiny Shakespeare, 1,115,394 characters |
| Tokenizer | Character-level, 65-character vocabulary built from the dataset |
| Model | 4 layers, 4 heads, 256-dim embeddings, 256-token context |
| Parameters | 3,241,728 |
| Training | AdamW, warmup then cosine learning rate, gradient clipping, fp16 mixed precision on CUDA |
| Default run (`t4` preset) | 5,000 steps, batch of 64 x 256 tokens, eval every 250 steps, dropout 0.1 |

## Verified results: v0.1.0 (run_20261219_113639, Tesla T4)

| Measure | Value |
|---|---|
| Unit tests | 35 of 35 passed |
| Training time | 602.8 s for 5,000 steps |
| Peak GPU memory | 1,494.8 MiB |
| Best val loss | 1.4647 at step 2,500 (`best.pt`) |
| Final train / val loss | 0.8717 / 1.5271 at step 5,000 |
| Reload check | Recomputed val loss equals the stored value |
| Generation | 188 tokens/s on the T4, 66 tokens/s on CPU |

Validation loss stopped improving at step 2,500 while training loss kept falling.
The model overfits after that point, and v0.1.1 addresses this.

## Project layout

```
TinyGPT/
├── config/model_config.py    ModelConfig, TrainConfig, presets (t4, cpu_smoke)
├── data/tokenizer.py         CharTokenizer
├── data/dataset.py           download, contiguous train/val split, batch sampling
├── model/embeddings.py       token and learned positional embeddings
├── model/attention.py        multi-head causal self-attention (explicit mask)
├── model/transformer.py      LayerNorm, feed-forward, pre-LN Transformer block
├── model/tinygpt.py          full model, loss, sampling
├── training/optimizer.py     AdamW parameter groups, LR schedule
├── training/early_stopping.py  stop when val loss stops improving
├── training/checkpoint.py    run folders, atomic saves, loading, code snapshots
├── training/train.py         training loop and CLI
├── evaluation/evaluate.py    re-evaluate a checkpoint, reload check
├── evaluation/tests.py       unit and integration tests
├── inference/generate.py     text generation CLI (CPU or GPU)
├── README.md
└── requirements.txt
```

The `safety/` package arrives in v0.2. It will sit outside the model code.

## Running it

**Colab (T4):** upload the notebook for the version you want, choose Runtime > Change runtime
type > T4 GPU, and run the cells in order. Checkpoints, logs and the dataset go to
`MyDrive/TinyGPT/` on Google Drive.

**Linux, from the project folder:**

```
python -m unittest -v evaluation.tests
python -u -m training.train --preset cpu_smoke      # use --preset t4 on a GPU
python -u -m training.train --preset t4 --dropout 0.2 --early_stop_patience 4
python -m inference.generate --ckpt checkpoints/v0.1.1/<run>/best.pt --prompt "ROMEO:"
python -m evaluation.evaluate --ckpt checkpoints/v0.1.1/<run>/best.pt --data data/tinyshakespeare.txt --check_stored
```

Training flags: `--max_iters`, `--seed`, `--device`, `--dropout`, `--early_stop_patience`
(0 = off). The `t4` preset stays exactly as in v0.1.0, so a run with no flags reproduces the
baseline.

## Architecture

```
token ids -> token embedding + positional embedding -> dropout
          -> 4 x [ x + Attention(LayerNorm(x)) ; x + FeedForward(LayerNorm(x)) ]
          -> final LayerNorm -> linear head (shares the token-embedding matrix) -> logits
```

**Written in this project:** tokenizer, embedding tables, multi-head causal attention,
LayerNorm, feed-forward block, Transformer block, output head, loss wiring, training loop,
LR schedule, early stopping, checkpointing and sampling.

**Taken from PyTorch:** tensors and autograd, `nn.Linear`, GELU, dropout, cross-entropy,
AdamW, and fp16 autocast with `GradScaler`.

## Design decisions

- **Vocabulary built from the full text.** It is only the list of characters, not statistics,
  so building it from the full text leaks nothing. It also means validation text never
  contains unknown characters.
- **Contiguous 90/10 split.** The first 90% of the text trains and the last 10% validates.
  Batches are drawn from each part separately, so no training window contains validation text.
- **Fixed evaluation batches.** Every evaluation uses the same seeded batches. Losses are then
  comparable across steps, and a reloaded checkpoint reproduces its stored loss.
- **Pre-LN blocks.** LayerNorm comes before attention and the feed-forward layer. This trains
  more stably than post-LN and needs less tuning.
- **Explicit attention.** The mask, softmax and head split are written out so they can be
  inspected and tested. Cost: memory grows with context length squared. A fused kernel is a
  v0.4 item, and the tests already compare this code against PyTorch's fused version.
- **Weight tying.** The output head reuses the token-embedding matrix. That saves vocab x dim
  parameters, a small saving at character level, and is standard GPT practice.
- **fp16 mixed precision on CUDA.** The T4 has fast fp16 tensor cores but no bf16.
  `GradScaler` keeps small fp16 gradients from rounding to zero. LayerNorm, softmax and the
  loss run in float32.
- **Early stopping (v0.1.1).** The run ends after N evaluations in a row without a new best
  val loss. It uses the same "strictly lower" rule as `best.pt`, so it never changes which
  weights are kept, only how long the run lasts. The LR schedule is still planned over
  `max_iters`, so a stopped run never reaches the final low learning rate.
- **Checkpoints.** Each run gets its own folder, so a new run never overwrites an older one.
  Files are written to a temporary name and then renamed, so an interrupted save cannot
  corrupt `best.pt`. Each run also stores its config, tokenizer, metrics, log and a zip of the
  code that produced it. Loading uses `weights_only=True`. v0.1.1 code still loads v0.1.0
  checkpoints.

## Tests (evaluation/tests.py)

Tokenizer round trip, unknown characters and save/load · contiguous split, no val leakage,
shifted targets, reproducible batches · LayerNorm against `torch.nn.LayerNorm` · attention
against `scaled_dot_product_attention` · causal mask: future tokens cannot change earlier
logits, and future attention weights are exactly 0 · forward shapes and input validation ·
initial loss near ln(vocab) · gradients reach every parameter · weight tying · default size
between 1M and 5M parameters · overfitting one batch · generation shape, range, determinism
and context cropping · checkpoint round trip (identical logits, tokenizer, config, optimizer
state) · end-to-end CPU training run · CPU reproducibility · early stopping, as a unit and
inside a real run · GPU: CPU/GPU agreement, fp16 AMP steps, CUDA generation.

## Known limitations

- Character-level: the model has no notion of words and spends capacity on spelling.
- Tiny Shakespeare is small (about 1.0M training tokens for 3.24M parameters), so the model
  overfits. `best.pt` keeps the lowest-val-loss weights.
- Generation has no KV cache: each new token re-runs the whole context.
- GPU runs are not bit-for-bit reproducible because some CUDA kernels are nondeterministic.
  CPU runs are, and a test checks that.
- `best.pt` is chosen by val loss and the same val loss is reported; a held-out test split is planned.
- No resume command yet. Optimizer state is saved, so v0.4 can add one.
- No safety layer yet (v0.2).

## Roadmap

v0.2 safety and guardrails · v0.3 instruction tuning · v0.4 better language modeling
(subword tokenizer, fused attention, resume, scaling) · v0.5 TinyGPT assistant.

## Changelog

- **v0.1.1 (2026-12-19):** early stopping (`early_stop_patience`, off by default),
  `--dropout` and `--early_stop_patience` flags, dropout and stop details in `metrics.json`,
  6 new tests. Runs go to `checkpoints/v0.1.1/`. No change to the model or the default run.
- **v0.1.0 (2026-12-19):** first build from scratch; verified on a Colab T4 (results above).
  No earlier notebook existed, so nothing was replaced.

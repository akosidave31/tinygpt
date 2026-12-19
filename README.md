# TinyGPT

A small GPT-style language model built from scratch in PyTorch.
The goal is to understand and control the whole language-model pipeline,
not to compete with large commercial models.

**Current version: v0.3.0 (chat).** Built, not yet verified. It counts as verified only
after its test run passes.

## Versions

| Version | What | Status |
|---|---|---|
| v0.1.0 | Character model on Tiny Shakespeare, 3.24M parameters | Verified: 35/35 tests, best val 1.4647 |
| v0.1.1 | Early stopping, dropout 0.2 | Verified: 41/41 tests, best val 1.4395 |
| v0.2 | Safety and guardrails | Skipped for now; planned as a separate `safety/` package |
| v0.3.0 | Plain English (TinyStories), then chat fine-tuning | This version |

## v0.3: how TinyGPT learns to chat

1. **Stage 1, pretraining:** the same 4-layer, 256-dim architecture, now with a 512-character
   context, learns plain English from a 200 MiB slice of TinyStories. TinyStories is short
   stories written with a small child's vocabulary, made for models under 10M parameters.
2. **Stage 2, supervised fine-tuning (SFT):** starting from the stage 1 weights, the model
   trains on short conversations. These are 2.2k everyday chats from
   HuggingFaceTB/everyday-conversations-llama3.1-2k, plus our own set about TinyGPT itself:
   its name, its maker, what it can and cannot do, and saying "I don't know".
3. **Evaluation:** the base and chat models answer held-out questions, worded in ways never
   seen in training. The checks are whether the reply ends on its own (stop rate) and whether
   it contains an expected word (for example "TinyGPT" when asked its name).

**Tokenizer (99 tokens):** newline + the 95 printable ASCII characters, plus `<|user|>`,
`<|assistant|>` and `<|end|>`. Text is normalized first: curly quotes and dashes become ASCII,
accents are stripped, and emoji and other scripts are dropped. Special tokens can't be typed:
the text `<|end|>` encodes as 7 ordinary characters.

**Chat format:** `<|user|>Hi!<|end|><|assistant|>Hello! How can I help?<|end|>`. Generation
stops at `<|end|>`.

## Project layout

```
TinyGPT/
├── config/model_config.py      ModelConfig, TrainConfig, presets: t4, cpu_smoke, ts_pretrain, sft
├── data/tokenizer.py           CharTokenizer (+ special tokens, ASCII vocabulary)
├── data/text.py                text normalization, fast byte-level encoding
├── data/dataset.py             Tiny Shakespeare, contiguous split, batch sampling
├── data/tinystories.py         TinyStories download and token files (v0.3 stage 1)
├── data/chat.py                chat format, SFT examples and loss masks, prompts (v0.3 stage 2)
├── data/own_chats.py           our own TinyGPT conversations + held-out wordings
├── data/prepare_v03.py         downloads and prepares all v0.3 data (CLI)
├── model/embeddings.py         token and learned positional embeddings
├── model/attention.py          multi-head causal self-attention (explicit mask)
├── model/transformer.py        LayerNorm, feed-forward, pre-LN Transformer block
├── model/tinygpt.py            full model, loss with masking, sampling with stop tokens
├── training/optimizer.py       AdamW parameter groups, LR schedule
├── training/early_stopping.py  stop when val loss stops improving
├── training/checkpoint.py      run folders, atomic saves, loading, code snapshots
├── training/train.py           the shared training loop (fit) + v0.1 character CLI
├── training/pretrain.py        v0.3 stage 1 CLI
├── training/sft.py             v0.3 stage 2 CLI
├── evaluation/evaluate.py      re-evaluate any checkpoint, reload check
├── evaluation/chat_eval.py     base vs chat model on held-out prompts
├── evaluation/tests.py         unit and integration tests
├── inference/generate.py       free text generation (CPU or GPU)
├── inference/chat.py           chat (CPU or GPU)
├── README.md
└── requirements.txt
```

## Running it

**Colab (T4):** upload `TinyGPT_v0_3.ipynb`, choose Runtime > Change runtime type > T4 GPU,
and run the cells in order. Data, checkpoints and logs go to `MyDrive/TinyGPT/` on Drive.

**Linux, from the project folder:**

```
python -m unittest -v evaluation.tests
python -m data.prepare_v03 --data_dir data/v0.3 --raw_dir /tmp/tinystories_raw
python -u -m training.pretrain --data_dir data/v0.3 --out_root checkpoints
python -u -m training.sft --data_dir data/v0.3 --base_ckpt checkpoints/v0.3/<pretrain run>/best.pt --out_root checkpoints
python -m evaluation.chat_eval --base checkpoints/v0.3/<pretrain run>/best.pt --sft checkpoints/v0.3/<sft run>/best.pt
python -m inference.chat --ckpt checkpoints/v0.3/<sft run>/best.pt
```

The v0.1 character model still trains with `python -u -m training.train --preset t4`.

## Architecture

```
token ids -> token embedding + positional embedding -> dropout
          -> 4 x [ x + Attention(LayerNorm(x)) ; x + FeedForward(LayerNorm(x)) ]
          -> final LayerNorm -> linear head (shares the token-embedding matrix) -> logits
```

v0.3 keeps this exactly. Only the vocabulary (99) and the context (512) change, giving
3,315,968 parameters.

**Written in this project:** tokenizer, text cleaning, embedding tables, multi-head causal
attention, LayerNorm, feed-forward block, Transformer block, output head, loss masking,
training loop, LR schedule, early stopping, checkpointing, sampling, chat formatting and
evaluation.

**Taken from PyTorch:** tensors and autograd, `nn.Linear`, GELU, dropout, cross-entropy,
AdamW, fp16 autocast with `GradScaler`. The `datasets` package is used once, to download
the everyday-conversations set.

## Design decisions

- **One training loop for every stage.** `fit()` takes a "draw a training batch" function and
  fixed evaluation batches. The v0.1 character model, TinyStories pretraining and SFT all run
  through it, so AMP, clipping, checkpoints and early stopping behave the same everywhere.
- **Fixed ASCII vocabulary (v0.3).** Building the vocabulary from the data gave 65 characters
  for Shakespeare, with no digits and few symbols. Chat needs a stable alphabet that every
  stage shares.
- **One byte per token on disk.** 99 tokens fit in a byte, so 200 MiB of stories stays
  200 MiB on Drive and loads in seconds.
- **Pretraining without dropout, SFT with 0.1.** Pretraining sees each story less than once,
  so there is nothing to overfit. SFT reuses about 2.4k conversations many times.
- **Lower learning rate for SFT** (3e-4 vs 1e-3), so fine-tuning adjusts the pretrained
  weights instead of overwriting them.
- **Loss only on the assistant's replies.** The model learns to answer, not to imitate the
  user. Each reply is one example with as much earlier conversation as fits; the question
  right before it is always kept.
- **Right padding.** With causal attention, padding after the real tokens cannot affect them
  (a test checks this), and its labels are masked out of the loss.
- **Held-out wordings.** Each of our own topics keeps one question wording out of training.
  The validation set and chat_eval use only those, so the checks measure generalization.
- **From v0.1:** contiguous or official validation splits, fixed evaluation batches, pre-LN
  blocks, explicit attention, weight tying, fp16 mixed precision on the T4, per-run folders,
  atomic saves, code snapshots and `weights_only` loading. Older checkpoints still load and
  pass reload checks.

## Tests (evaluation/tests.py)

**v0.1:** tokenizer, data split, LayerNorm and attention against PyTorch, causal mask
leakage, shapes, gradients, weight tying, overfitting one batch, generation, checkpoints,
training loop, CPU reproducibility, early stopping, GPU.

**v0.3:**
- chat vocabulary layout, and special tokens that text cannot forge
- text normalization, and fast encoding equal to normal encoding
- TinyStories preparation and loading
- SFT examples and loss masks, trimming and dropping long examples, padding invisible to real tokens
- conversation split, prompt building, held-out wordings never trained on
- stop tokens, presets
- pretrained weights loading into fine-tuning
- a tiny end-to-end SFT run that must answer two questions exactly and stop

## Known limitations

- Still tiny (3.3M parameters, character-level): answers are short, simple and often wrong
  or made up. Saying "I don't know" is trained only for a few kinds of questions.
- The keyword checks in chat_eval are a rough signal. Read the printed replies.
- English and ASCII only. The model remembers about 512 characters of conversation.
- No safety layer (v0.2 was skipped). Replies are not filtered. The training data is
  children's stories and everyday conversations, but nothing checks the output.
- Generation has no KV cache.
- GPU runs are not bit-for-bit reproducible; CPU runs are.
- Data licenses: TinyStories is CDLA-Sharing-1.0; everyday-conversations is Apache-2.0.

## Roadmap

v0.2 safety and guardrails (later) · v0.4 better language modeling (subword tokenizer, fused
attention, KV cache, resume, scaling) · v0.5 TinyGPT assistant (system instructions,
conversation history, chat UI, local inference).

## Changelog

- **v0.3.0 (2026-12-19):**
  - New: chat tokenizer with special tokens, text normalization, TinyStories pretraining
    (512 context), chat SFT with masked loss, our own TinyGPT chat set, stop tokens in
    generation, chat inference, chat evaluation, stage-aware reload checks.
  - Changed: the training loop is refactored into a shared `fit()`; v0.1 behaviour is
    unchanged. Runs go to `checkpoints/v0.3/`.
- **v0.1.1 (2026-12-19):** early stopping, `--dropout` and `--early_stop_patience` flags.
  Dropout 0.2 lowered best val loss from 1.4647 to 1.4395.
- **v0.1.0 (2026-12-19):** first build from scratch, verified on a Colab T4.

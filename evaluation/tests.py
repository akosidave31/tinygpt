"""Unit and integration tests for TinyGPT v0.1.

From the project root:
    python -m unittest -v evaluation.tests

CPU tests always run. GPU tests run only when CUDA is available (otherwise
they are reported as skipped, not passed).
"""
from __future__ import annotations

import math
import os
import tempfile
import unittest

import torch
import torch.nn.functional as F

from config.model_config import ModelConfig, TrainConfig
from data.dataset import get_batch, train_val_split
from data.tokenizer import CharTokenizer
from model.attention import CausalSelfAttention
from model.tinygpt import TinyGPT
from model.transformer import LayerNorm
from training.checkpoint import load_checkpoint, save_checkpoint
from training.early_stopping import EarlyStopping
from training.optimizer import configure_optimizer, get_lr
from training.train import make_grad_scaler
from training.train import train as run_training

SAMPLE_TEXT = (
    "First Citizen:\nBefore we proceed any further, hear me speak.\n\n"
    "All:\nSpeak, speak.\n\n"
    "First Citizen:\nYou are all resolved rather to die than to famish?\n\n"
    "All:\nResolved. resolved.\n\n"
) * 20
HAS_CUDA = torch.cuda.is_available()


def tiny_model(seed: int = 0, **overrides):
    tok = CharTokenizer.fit(SAMPLE_TEXT)
    kwargs = dict(vocab_size=tok.vocab_size, block_size=16, n_layer=2, n_head=2, n_embd=32,
                  dropout=0.0)
    kwargs.update(overrides)
    cfg = ModelConfig(**kwargs)
    torch.manual_seed(seed)
    model = TinyGPT(cfg)
    model.eval()
    return model, tok, cfg


def random_tokens(vocab_size: int, shape, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(vocab_size, shape, generator=gen)


class TestTokenizer(unittest.TestCase):
    def setUp(self):
        self.tok = CharTokenizer.fit(SAMPLE_TEXT)

    def test_roundtrip(self):
        ids = self.tok.encode(SAMPLE_TEXT)
        self.assertEqual(self.tok.decode(ids), SAMPLE_TEXT)
        self.assertTrue(all(0 <= i < self.tok.vocab_size for i in ids))

    def test_vocab_is_sorted_unique_and_deterministic(self):
        self.assertEqual(self.tok.chars, sorted(set(SAMPLE_TEXT)))
        self.assertEqual(CharTokenizer.fit(SAMPLE_TEXT).chars, self.tok.chars)

    def test_unknown_characters(self):
        with self.assertRaises(ValueError):
            self.tok.encode("@#~")
        self.assertEqual(self.tok.encode("e@r", strict=False), self.tok.encode("er"))

    def test_decode_rejects_out_of_range_ids(self):
        with self.assertRaises(ValueError):
            self.tok.decode([self.tok.vocab_size])
        with self.assertRaises(ValueError):
            self.tok.decode([-1])

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tokenizer.json")
            self.tok.save(path)
            loaded = CharTokenizer.load(path)
        self.assertEqual(loaded, self.tok)
        self.assertEqual(loaded.decode(loaded.encode("All:\n")), "All:\n")


class TestData(unittest.TestCase):
    def test_split_is_contiguous_and_disjoint(self):
        data = torch.arange(1000)
        train, val = train_val_split(data, 0.1, block_size=16)
        self.assertEqual((len(train), len(val)), (900, 100))
        self.assertTrue(torch.equal(torch.cat([train, val]), data))
        self.assertEqual(train[-1].item() + 1, val[0].item())

    def test_split_too_small_raises(self):
        with self.assertRaises(ValueError):
            train_val_split(torch.arange(30), 0.1, block_size=16)

    def test_targets_are_inputs_shifted_by_one(self):
        x, y = get_batch(torch.arange(500), 8, 16, generator=torch.Generator().manual_seed(0))
        self.assertEqual(tuple(x.shape), (8, 16))
        self.assertTrue(torch.equal(y, x + 1))

    def test_val_batches_come_only_from_val(self):
        train, val = train_val_split(torch.arange(1000), 0.1, block_size=16)
        x, y = get_batch(val, 64, 16, generator=torch.Generator().manual_seed(1))
        self.assertGreaterEqual(x.min().item(), val[0].item())
        self.assertLessEqual(y.max().item(), val[-1].item())
        x, y = get_batch(train, 64, 16, generator=torch.Generator().manual_seed(2))
        self.assertLessEqual(y.max().item(), train[-1].item())

    def test_batches_are_reproducible(self):
        data = torch.arange(500)
        a = get_batch(data, 4, 16, generator=torch.Generator().manual_seed(3))
        b = get_batch(data, 4, 16, generator=torch.Generator().manual_seed(3))
        self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))


class TestLayerNorm(unittest.TestCase):
    def test_matches_torch_layernorm(self):
        torch.manual_seed(0)
        ours, ref = LayerNorm(32), torch.nn.LayerNorm(32)
        with torch.no_grad():
            w, b = torch.randn(32), torch.randn(32)
            ours.weight.copy_(w)
            ours.bias.copy_(b)
            ref.weight.copy_(w)
            ref.bias.copy_(b)
        x = torch.randn(4, 7, 32) * 3 + 1
        torch.testing.assert_close(ours(x), ref(x), atol=1e-5, rtol=1e-5)


class TestAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.attn = CausalSelfAttention(n_embd=32, n_head=4, block_size=16, dropout=0.0)
        self.attn.eval()
        self.x = torch.randn(2, 10, 32)

    @unittest.skipUnless(hasattr(F, "scaled_dot_product_attention"), "needs torch >= 2.0")
    def test_matches_pytorch_reference(self):
        attn, x = self.attn, self.x
        B, T, C = x.shape
        with torch.no_grad():
            ours = attn(x)
            q, k, v = attn.qkv(x).split(C, dim=2)
            q, k, v = [t.view(B, T, 4, C // 4).transpose(1, 2) for t in (q, k, v)]
            ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            ref = attn.proj(ref.transpose(1, 2).reshape(B, T, C))
        torch.testing.assert_close(ours, ref, atol=1e-5, rtol=1e-4)

    def test_weights_are_causal_and_normalised(self):
        with torch.no_grad():
            _, w = self.attn.forward_with_weights(self.x)
        T = self.x.size(1)
        self.assertEqual(tuple(w.shape), (2, 4, T, T))
        future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        self.assertEqual(w[..., future].abs().max().item(), 0.0)
        torch.testing.assert_close(w.sum(dim=-1), torch.ones(2, 4, T))

    def test_rejects_too_long_sequence(self):
        with self.assertRaises(ValueError):
            self.attn(torch.randn(1, 17, 32))


class TestModel(unittest.TestCase):
    def test_forward_shapes(self):
        model, _, cfg = tiny_model()
        x = random_tokens(cfg.vocab_size, (3, cfg.block_size))
        logits, loss = model(x)
        self.assertEqual(tuple(logits.shape), (3, cfg.block_size, cfg.vocab_size))
        self.assertIsNone(loss)
        logits, loss = model(x[:, :5], x[:, 1:6])
        self.assertEqual(tuple(logits.shape), (3, 5, cfg.vocab_size))
        self.assertEqual(loss.dim(), 0)
        self.assertTrue(torch.isfinite(loss))

    def test_rejects_bad_inputs(self):
        model, _, cfg = tiny_model()
        with self.assertRaises(ValueError):
            model(random_tokens(cfg.vocab_size, (1, cfg.block_size + 1)))
        with self.assertRaises(ValueError):
            model(random_tokens(cfg.vocab_size, (cfg.block_size,)))
        x = random_tokens(cfg.vocab_size, (2, 8))
        with self.assertRaises(ValueError):
            model(x, x[:, :4])

    def test_initial_loss_is_near_uniform(self):
        model, _, cfg = tiny_model()
        x = random_tokens(cfg.vocab_size, (8, cfg.block_size), seed=1)
        y = random_tokens(cfg.vocab_size, (8, cfg.block_size), seed=2)
        _, loss = model(x, y)
        self.assertAlmostEqual(loss.item(), math.log(cfg.vocab_size), delta=0.25)

    def test_no_future_token_leakage(self):
        model, _, cfg = tiny_model()
        T, V = cfg.block_size, cfg.vocab_size
        x = random_tokens(V, (2, T), seed=3)
        with torch.no_grad():
            base, _ = model(x)
            for t in (0, 3, 8, T - 2):
                x2 = x.clone()
                shift = random_tokens(V - 1, (2, T - t - 1), seed=10 + t) + 1
                x2[:, t + 1:] = (x[:, t + 1:] + shift) % V  # every future token changes
                out, _ = model(x2)
                torch.testing.assert_close(out[:, :t + 1], base[:, :t + 1], atol=1e-6, rtol=0)
                self.assertFalse(torch.allclose(out[:, t + 1:], base[:, t + 1:]),
                                 "logits after the change should differ")

    def test_past_tokens_affect_later_logits(self):
        model, _, cfg = tiny_model()
        x = random_tokens(cfg.vocab_size, (1, cfg.block_size), seed=4)
        x2 = x.clone()
        x2[0, 0] = (x[0, 0] + 1) % cfg.vocab_size
        with torch.no_grad():
            a, _ = model(x)
            b, _ = model(x2)
        self.assertFalse(torch.allclose(a[0, -1], b[0, -1]))

    def test_backward_reaches_every_parameter(self):
        model, _, cfg = tiny_model()
        model.train()
        x = random_tokens(cfg.vocab_size, (4, cfg.block_size), seed=5)
        y = random_tokens(cfg.vocab_size, (4, cfg.block_size), seed=6)
        _, loss = model(x, y)
        loss.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, f"{name} has no gradient")
            self.assertTrue(torch.isfinite(p.grad).all(), f"{name} has a non-finite gradient")
            self.assertGreater(p.grad.abs().sum().item(), 0.0, f"{name} gradient is all zeros")

    def test_weight_tying(self):
        model, _, cfg = tiny_model()
        self.assertIs(model.lm_head.weight, model.tok_emb.weight)
        untied, _, _ = tiny_model(tie_weights=False)
        self.assertIsNot(untied.lm_head.weight, untied.tok_emb.weight)
        self.assertEqual(untied.num_parameters() - model.num_parameters(),
                         cfg.vocab_size * cfg.n_embd)

    def test_default_size_is_1m_to_5m_params(self):
        n = TinyGPT(ModelConfig(vocab_size=65)).num_parameters()
        self.assertGreaterEqual(n, 1_000_000)
        self.assertLessEqual(n, 5_000_000)

    def test_can_overfit_one_batch(self):
        model, tok, cfg = tiny_model(n_embd=64)
        model.train()
        data = torch.tensor(tok.encode(SAMPLE_TEXT), dtype=torch.long)
        x, y = get_batch(data, 4, cfg.block_size, generator=torch.Generator().manual_seed(0))
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
        first = model(x, y)[1].item()
        for _ in range(300):
            _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        final = model(x, y)[1].item()
        self.assertLess(final, 0.5 * first, f"loss only went from {first:.3f} to {final:.3f}")


class TestGeneration(unittest.TestCase):
    def test_shapes_range_and_determinism(self):
        model, tok, cfg = tiny_model()
        prompt = torch.tensor([tok.encode("First")], dtype=torch.long)

        def run(seed, **kw):
            return model.generate(prompt, 20, generator=torch.Generator().manual_seed(seed), **kw)

        a = run(1, temperature=1.0, top_k=5)
        self.assertEqual(tuple(a.shape), (1, prompt.size(1) + 20))
        self.assertTrue(torch.equal(a[:, :prompt.size(1)], prompt))
        self.assertGreaterEqual(a.min().item(), 0)
        self.assertLess(a.max().item(), cfg.vocab_size)
        self.assertTrue(torch.equal(a, run(1, temperature=1.0, top_k=5)))
        self.assertTrue(torch.equal(run(1, temperature=0.0), run(2, temperature=0.0)))
        self.assertTrue(tok.decode(a[0].tolist()).startswith("First"))

    def test_long_prompt_is_cropped_to_context(self):
        model, _, cfg = tiny_model()
        long_prompt = random_tokens(cfg.vocab_size, (1, cfg.block_size * 2), seed=7)
        out = model.generate(long_prompt, 5, temperature=0.0)
        self.assertEqual(out.size(1), cfg.block_size * 2 + 5)

    def test_restores_training_mode_and_validates_args(self):
        model, _, _ = tiny_model()
        model.train()
        start = torch.zeros(1, 1, dtype=torch.long)
        model.generate(start, 3, temperature=0.0)
        self.assertTrue(model.training)
        with self.assertRaises(ValueError):
            model.generate(start, 3, temperature=-1.0)
        with self.assertRaises(ValueError):
            model.generate(start, 3, top_k=0)


class TestCheckpoint(unittest.TestCase):
    def test_save_load_roundtrip(self):
        model, tok, cfg = tiny_model()
        model.train()
        opt = configure_optimizer(model, 0.1, 1e-3)
        x = random_tokens(cfg.vocab_size, (2, cfg.block_size), seed=8)
        _, loss = model(x, x)
        loss.backward()
        opt.step()
        model.eval()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ckpt.pt")
            save_checkpoint(path, model=model, model_config=cfg, train_config=TrainConfig(),
                            tokenizer=tok, step=7, best_val_loss=1.25, optimizer=opt,
                            metrics={"note": "test"})
            self.assertTrue(os.path.exists(path))
            self.assertFalse(os.path.exists(path + ".tmp"))
            loaded = load_checkpoint(path)
        m2 = loaded["model"]
        with torch.no_grad():
            self.assertTrue(torch.equal(model(x)[0], m2(x)[0]))
        self.assertEqual(loaded["tokenizer"], tok)
        self.assertEqual(loaded["model_config"], cfg)
        self.assertEqual(loaded["step"], 7)
        self.assertAlmostEqual(loaded["best_val_loss"], 1.25)
        self.assertIs(m2.lm_head.weight, m2.tok_emb.weight)  # tying survives the reload
        opt2 = configure_optimizer(m2, 0.1, 1e-3)
        opt2.load_state_dict(loaded["optimizer_state"])
        self.assertEqual(len(opt2.state), len(opt.state))

    def test_missing_or_foreign_files_fail_clearly(self):
        with self.assertRaises(FileNotFoundError):
            load_checkpoint("/nonexistent/ckpt.pt")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "other.pt")
            torch.save({"foo": 1}, path)
            with self.assertRaises(ValueError):
                load_checkpoint(path)


class TestOptimizer(unittest.TestCase):
    def test_lr_schedule(self):
        lr, mn, warm, total = 1e-3, 1e-4, 10, 100
        self.assertAlmostEqual(get_lr(0, lr, mn, warm, total), lr / warm)
        self.assertAlmostEqual(get_lr(warm - 1, lr, mn, warm, total), lr)
        self.assertAlmostEqual(get_lr(warm, lr, mn, warm, total), lr)
        self.assertAlmostEqual(get_lr(total, lr, mn, warm, total), mn)
        values = [get_lr(s, lr, mn, warm, total) for s in range(warm, total + 1)]
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))

    def test_param_groups(self):
        model, _, _ = tiny_model()
        opt = configure_optimizer(model, 0.1, 1e-3)
        decay, no_decay = opt.param_groups
        self.assertTrue(all(p.dim() >= 2 for p in decay["params"]))
        self.assertTrue(all(p.dim() < 2 for p in no_decay["params"]))
        self.assertEqual(no_decay["weight_decay"], 0.0)
        total = sum(p.numel() for g in opt.param_groups for p in g["params"])
        self.assertEqual(total, model.num_parameters())


class TestEarlyStopping(unittest.TestCase):
    def test_stops_after_patience_bad_evals(self):
        stopper = EarlyStopping(patience=3)
        results = [stopper.update(v) for v in (3.0, 2.0, 2.5, 2.4, 2.1)]
        self.assertEqual(results, [False, False, False, False, True])
        self.assertEqual(stopper.best, 2.0)

    def test_improvement_resets_the_count(self):
        stopper = EarlyStopping(patience=2)
        results = [stopper.update(v) for v in (3.0, 2.9, 3.0, 2.8, 3.0, 3.0)]
        self.assertEqual(results, [False, False, False, False, False, True])

    def test_equal_loss_is_not_an_improvement(self):
        stopper = EarlyStopping(patience=1)
        self.assertFalse(stopper.update(2.0))
        self.assertTrue(stopper.update(2.0))

    def test_patience_zero_never_stops(self):
        stopper = EarlyStopping(patience=0)
        self.assertFalse(any(stopper.update(5.0 + i) for i in range(100)))

    def test_rejects_bad_settings(self):
        with self.assertRaises(ValueError):
            EarlyStopping(patience=-1)
        with self.assertRaises(ValueError):
            EarlyStopping(patience=2, min_delta=-0.1)
        with self.assertRaises(ValueError):
            TrainConfig(early_stop_patience=-1)


class TestTrainingLoop(unittest.TestCase):
    """Runs the real training loop on CPU with a tiny model and a tiny text."""

    @staticmethod
    def _train(run_dir, max_iters=40, seed=1337, text=SAMPLE_TEXT * 3, patience=0):
        mcfg = ModelConfig(block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
        tcfg = TrainConfig(seed=seed, batch_size=8, max_iters=max_iters, eval_interval=10,
                           eval_iters=5, log_interval=10, warmup_iters=5, learning_rate=3e-3,
                           min_lr=3e-4, amp=False, device="cpu", early_stop_patience=patience)
        return run_training(mcfg, tcfg, text, run_dir, log=lambda msg: None)

    def test_early_stopping_ends_the_run(self):
        # Train text is only "ab"; val text only uses characters the train text never has.
        # Learning "ab" can only make val loss worse, so the run must stop at the first
        # eval after step 0 when patience is 1.
        text = "ab" * 4500 + ("cdefgh" * 200)[:1000]
        with tempfile.TemporaryDirectory() as d:
            m = self._train(d, max_iters=40, text=text, patience=1)
            self.assertTrue(os.path.exists(os.path.join(d, "best.pt")))
            last = load_checkpoint(os.path.join(d, "last.pt"))
        self.assertTrue(m["stopped_early"])
        self.assertEqual([h["step"] for h in m["history"]], [0, 10])
        self.assertEqual(m["best_step"], 0)
        self.assertEqual(m["last_step"], 10)
        self.assertEqual(last["step"], 10)

    def test_end_to_end_run(self):
        with tempfile.TemporaryDirectory() as d:
            m = self._train(d)
            for name in ("best.pt", "last.pt", "config.json", "tokenizer.json", "metrics.json"):
                self.assertTrue(os.path.exists(os.path.join(d, name)), name)
            loaded = load_checkpoint(os.path.join(d, "best.pt"))
        hist = m["history"]
        self.assertFalse(m["stopped_early"])
        self.assertEqual([h["step"] for h in hist], [0, 10, 20, 30, 40])
        self.assertTrue(all(math.isfinite(h["train_loss"]) and math.isfinite(h["val_loss"])
                            for h in hist))
        self.assertLess(hist[-1]["train_loss"], hist[0]["train_loss"])
        self.assertAlmostEqual(loaded["best_val_loss"], m["best_val_loss"], places=6)
        self.assertEqual(m["parameters"], loaded["model"].num_parameters())

    def test_cpu_training_is_reproducible(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            a = self._train(d1, max_iters=10)
            b = self._train(d2, max_iters=10)
        for ha, hb in zip(a["history"], b["history"]):
            self.assertAlmostEqual(ha["train_loss"], hb["train_loss"], places=6)
            self.assertAlmostEqual(ha["val_loss"], hb["val_loss"], places=6)


@unittest.skipUnless(HAS_CUDA, "CUDA not available")
class TestGPU(unittest.TestCase):
    def test_cuda_matches_cpu(self):
        model, _, cfg = tiny_model()
        x = random_tokens(cfg.vocab_size, (2, cfg.block_size), seed=9)
        with torch.no_grad():
            cpu_out, _ = model(x)
            gpu_out, _ = model.to("cuda")(x.cuda())
        torch.testing.assert_close(gpu_out.cpu(), cpu_out, atol=1e-4, rtol=1e-4)

    def test_fp16_amp_training_steps(self):
        model, _, cfg = tiny_model()
        model = model.cuda().train()
        opt = configure_optimizer(model, 0.1, 1e-3)
        scaler = make_grad_scaler(True)
        x = random_tokens(cfg.vocab_size, (4, cfg.block_size), seed=10).cuda()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits, loss = model(x, x)
            self.assertEqual(logits.dtype, torch.float16)
            self.assertTrue(torch.isfinite(loss))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)  # skips the step if fp16 gradients overflowed
            scaler.update()
            opt.zero_grad(set_to_none=True)
        for name, p in model.named_parameters():
            self.assertTrue(torch.isfinite(p).all(), f"{name} became non-finite")
        self.assertGreater(torch.cuda.max_memory_allocated(), 0)

    def test_cuda_generation(self):
        model, _, _ = tiny_model()
        model = model.cuda()
        gen = torch.Generator(device="cuda").manual_seed(0)
        out = model.generate(torch.zeros(1, 1, dtype=torch.long, device="cuda"), 10, top_k=5,
                             generator=gen)
        self.assertEqual(tuple(out.shape), (1, 11))
        self.assertEqual(out.device.type, "cuda")


if __name__ == "__main__":
    unittest.main(verbosity=2)

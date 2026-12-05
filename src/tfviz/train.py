"""Training loop for one run: AdamW on infinite fresh synthetic data, with live metrics and checkpoints.

Global context
--------------
Each run (a `RunSpec` from config.py) trains a fresh model on sequences sampled on the fly from the
generative process in data.py, so the model never sees the same training batch twice and the
held-out splits (different SeedSequence spawn keys) are never part of training. Every `eval_every`
steps it logs validation metrics on the first 1,000 validation sequences (loss per mask, the gain
fraction G, previous-token and induction scores per head) to `metrics.jsonl` (source of truth) and
TensorBoard (live dashboard: `uv run tensorboard --logdir logs/tb`). 40 requested log-spaced checkpoints (38 distinct steps after rounding)
are saved for the training time-lapse in the web app (induction heads form abruptly; Olsson et al.
2022, https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html).
"""

from __future__ import annotations

import json
from dataclasses import replace
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from tfviz import config as cfgmod
from tfviz import data, metrics, oracles
from tfviz.model import build_model, get_device, save_weights
from tfviz.paths import LOGS, ORACLES

log = logging.getLogger("tfviz.train")

VAL_MONITOR_N = 1000  # validation sequences used for live monitoring during training


def lr_at(step: int, t: cfgmod.TrainCfg) -> float:
    """Learning rate at `step`: linear warmup to t.lr, then cosine decay to t.lr * min_lr_frac."""
    if step < t.warmup:
        return t.lr * (step + 1) / t.warmup
    progress = (step - t.warmup) / max(1, t.steps - t.warmup)
    return t.lr * (t.min_lr_frac + (1 - t.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * progress)))


def checkpoint_steps(total: int, n: int) -> list[int]:
    """About n log-spaced checkpoint steps in [0, total], always including 0 (init) and total (final)."""
    pts = np.unique(np.round(np.logspace(0, math.log10(total), n - 1)).astype(int))
    return sorted({0, *pts.tolist(), total})


class ValMonitor:
    """Cheap validation metrics on a fixed val subset, using precomputed oracle arrays for the masks."""

    def __init__(self, n: int = VAL_MONITOR_N):
        from tfviz.pipeline import load_split

        self.tokens = load_split("val").tokens[:n]
        cache = ORACLES / "val_arrays.npz"
        if cache.exists():  # written by the `oracles` phase
            arr = {k: v[:n] for k, v in np.load(cache).items() if k != "lam_ih"}
        else:  # e.g. fresh CI checkout: compute the oracle quantities for this subset only
            p_bayes, pi = oracles.bayes_probs(self.tokens, data.P_REP)
            arr = {"nll_bigram": oracles.token_nll(oracles.bigram_probs(self.tokens), self.tokens),
                   "nll_bayes": oracles.token_nll(p_bayes, self.tokens)}
            arr |= {f"mask_{k}": v for k, v in oracles.masks(self.tokens, pi).items()}
        self.masks = {k: arr[f"mask_{k}"] for k in ("E", "F", "S1", "A")}
        self.nll_bigram = arr["nll_bigram"]
        self.nll_bayes = arr["nll_bayes"]

    @torch.no_grad()
    def __call__(self, model) -> dict:
        device = next(model.parameters()).device
        logits, cache = model.run_with_cache(
            torch.as_tensor(self.tokens, device=device), names_filter=lambda n: n.endswith("hook_pattern")
        )
        lp = torch.log_softmax(logits.double(), -1)[:, :-1].cpu().numpy()
        nll = oracles.token_nll(np.exp(lp), self.tokens)
        out = {f"loss_{k}": float(nll[m].mean()) for k, m in self.masks.items()}
        E = self.masks["E"]
        out["G"] = oracles.gain_fraction(self.nll_bigram[E].mean(), self.nll_bayes[E].mean(), nll[E].mean())
        for layer in range(model.cfg.n_layers):
            pat = cache[f"blocks.{layer}.attn.hook_pattern"].double().cpu().numpy()
            out[f"prev_L{layer}"] = metrics.prev_token_score(pat).tolist()
            out[f"isgram_L{layer}"] = metrics.induction_score_gram(pat, self.tokens, E).tolist()
        return out


def train_run(spec: cfgmod.RunSpec, out_dir: Path, device: str | None = None, steps: int | None = None) -> dict:
    """Train one model and write config.json, metrics.jsonl, checkpoints/ and final.safetensors to out_dir.

    `steps` overrides spec.train.steps (used only by smoke tests; the override is recorded in config.json).
    Returns the final validation metrics.
    """
    t = spec.train if steps is None else replace(spec.train, steps=steps)
    device = device or get_device()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps({"spec": spec.to_dict(), "spec_hash": cfgmod.spec_hash(spec), "steps_override": steps,
                    "device": device}, indent=2) + "\n", encoding="utf-8", newline="\n")

    model = build_model(spec.arch, spec.seed, device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=t.lr, betas=t.betas, weight_decay=t.weight_decay)
    rng = data.train_rng(spec.seed)  # spawn key (0, seed): disjoint from val/test keys
    monitor = ValMonitor()
    ckpts = set(checkpoint_steps(t.steps, t.n_checkpoints))
    writer = SummaryWriter(log_dir=str(LOGS / "tb" / spec.run_id))
    metrics_f = open(out_dir / "metrics.jsonl", "w", encoding="utf-8", newline="\n")

    def log_eval(step: int, train_loss: float | None) -> dict:
        model.eval()
        m = monitor(model)
        model.train()
        rec = {"step": step, "tokens_seen": step * t.batch_size * (spec.arch.n_ctx - 1), "lr": lr_at(step, t),
               "train_loss": train_loss, **m}
        metrics_f.write(json.dumps(rec) + "\n")
        metrics_f.flush()
        for k, v in m.items():
            if isinstance(v, list):
                for h, x in enumerate(v):
                    writer.add_scalar(f"{k}/H{h}", x, step)
            else:
                writer.add_scalar(k, v, step)
        if train_loss is not None:
            writer.add_scalar("train_loss", train_loss, step)
        return rec

    chunk = 50  # sample 50 batches at once (vectorised numpy), then slice
    buf, buf_i = None, chunk
    t0 = time.perf_counter()
    last = log_eval(0, None)
    save_weights(model, out_dir / "checkpoints" / "step_000000.safetensors")
    model.train()
    running = []
    for step in range(1, t.steps + 1):
        if buf_i == chunk:  # refill the batch buffer
            buf = data.sample_training(rng, chunk * t.batch_size, spec.arch.n_ctx, spec.data.p_rep, spec.data.kind).tokens
            buf = torch.as_tensor(buf, device=device).view(chunk, t.batch_size, -1)
            buf_i = 0
        x = buf[buf_i]
        buf_i += 1
        for gparam in opt.param_groups:
            gparam["lr"] = lr_at(step - 1, t)
        logits = model(x)[:, :-1]  # predict tokens 1..T-1 from prefixes
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, t.grad_clip)
        opt.step()
        running.append(loss.item())
        if step % t.eval_every == 0 or step in ckpts:
            last = log_eval(step, float(np.mean(running)))
            running = []
            if step in ckpts:
                save_weights(model, out_dir / "checkpoints" / f"step_{step:06d}.safetensors")
            if step % (t.eval_every * 4) == 0 or step == t.steps:
                el = time.perf_counter() - t0
                log.info("%s step %d/%d train=%.4f val_A=%.4f val_E=%.4f G=%.3f | %.0fs elapsed, ETA %.0fs",
                         spec.run_id, step, t.steps, last["train_loss"], last["loss_A"], last["loss_E"], last["G"],
                         el, el / step * (t.steps - step))
    save_weights(model, out_dir / "final.safetensors")
    metrics_f.close()
    writer.close()
    log.info("%s done in %.0fs: val_A=%.4f G=%.3f", spec.run_id, time.perf_counter() - t0, last["loss_A"], last["G"])
    return last

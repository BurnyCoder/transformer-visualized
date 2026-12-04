"""Manual float64 numpy forward pass of our bias-free, LayerNorm-free transformers (audit only).

Global context
--------------
The audit (audit.py) re-derives every decision-relevant number without TransformerLens, metrics.py, circuits.py or
ablations.py. This module is the forward pass it uses, written from the equations of Elhage et al. 2021
(https://transformer-circuits.pub/2021/framework/index.html): no LayerNorm, no biases. The 1/sqrt(d_head) scaling
is from Vaswani et al. 2017 (https://arxiv.org/abs/1706.03762, §3.2.1) and TransformerLens' `attn_scale`; the
Framework paper omits it. So

    x_0 = W_E[tok] (+ W_pos[pos] for standard positions)
    head h of layer l:  A = softmax_causal((x Wq)(x Wk)^T / sqrt(d_head)),  write = A (x Wv) Wo
    x_mid = x + sum_h write_h,   x_next = x_mid + relu(x_mid W_in) W_out      (no MLP if attention-only)
    logits = x_L W_U

For shortformer positions (Press et al. 2021, https://arxiv.org/abs/2012.15832) the positions are added only to the
query and key inputs of every layer, never to the residual stream or the values; TransformerLens 3.9 does the same
(transformer_block.py adds `shortformer_pos_embed` to the q/k inputs). The equivalence with TransformerLens logits is
checked in tests/test_audit.py. Interventions are expressed directly on these equations (see `forward`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
from safetensors.numpy import load_file

from tfviz.paths import RUNS


@dataclass
class Net:
    """Weights (float64) and the few architecture facts the forward pass needs."""

    W: dict[str, np.ndarray]
    n_layers: int
    n_heads: int
    shortformer: bool  # positions only in q/k inputs
    has_mlp: bool  # False for attention-only models


def load_net(run_id: str) -> Net:
    """Read a run's final.safetensors and config.json into a Net (no torch involved)."""
    W = {k: v.astype(np.float64) for k, v in load_file(str(RUNS / run_id / "final.safetensors")).items()}
    cfg = json.loads((RUNS / run_id / "config.json").read_text(encoding="utf-8"))
    arch = cfg["spec"]["arch"] if "spec" in cfg else cfg["arch"]  # trained runs nest the arch under "spec"
    return Net(W, arch["n_layers"], arch["n_heads"], arch["positional_embedding_type"] == "shortformer", not arch["attn_only"])


def net_from_weights(W: dict[str, np.ndarray], arch) -> Net:
    """Net from an in-memory weight dict and a config.ArchCfg (used by the tests on random-init models)."""
    return Net({k: np.asarray(v, dtype=np.float64) for k, v in W.items()}, arch.n_layers, arch.n_heads,
               arch.positional_embedding_type == "shortformer", not arch.attn_only)


def _softmax_causal(scores: np.ndarray) -> np.ndarray:
    """Row-wise softmax over keys k <= q (scores [B, H, T, T]); future keys get probability 0."""
    T = scores.shape[-1]
    s = np.where(np.tril(np.ones((T, T), dtype=bool)), scores, -np.inf)  # mask future keys
    s = s - s.max(-1, keepdims=True)  # stabilise exp (the diagonal is always finite, so the max is finite)
    e = np.exp(s)
    return e / e.sum(-1, keepdims=True)


@dataclass
class Trace:
    """Everything a forward pass produced that the audit reads."""

    logits: np.ndarray  # [B, T, V]
    patterns: list[np.ndarray] = field(default_factory=list)  # per layer [B, H, T, T]
    z: list[np.ndarray] = field(default_factory=list)  # per layer [B, T, H, d_head] (A @ v, before W_O)
    head_out: list[np.ndarray] = field(default_factory=list)  # per layer [B, T, H, d_model] (z @ W_O per head)
    mlp_out: list[np.ndarray] = field(default_factory=list)  # per layer [B, T, d_model]
    resid_pre: list[np.ndarray] = field(default_factory=list)  # per layer [B, T, d_model]
    resid_mid: list[np.ndarray] = field(default_factory=list)  # per layer [B, T, d_model] (after attention)


def forward(net: Net, tokens: np.ndarray, z_replace: dict | None = None, qk_delta: dict | None = None,
            mlp_replace: dict | None = None) -> Trace:
    """Forward pass with optional interventions.

    z_replace:   {(layer, head): array broadcastable to [B, T, d_head]} replaces that head's z (mean/zero ablation).
    qk_delta:    {(layer, head, "q" or "k"): array [B, T, d_model]} is ADDED to that head's query or key input only
                 (input cuts: pass minus the removed writes); the residual stream, values and other heads are unchanged.
    mlp_replace: {layer: array broadcastable to [B, T, d_model]} replaces that MLP's output.
    """
    W, z_replace, qk_delta, mlp_replace = net.W, z_replace or {}, qk_delta or {}, mlp_replace or {}
    B, T = tokens.shape
    pos = W["pos_embed.W_pos"][:T]  # [T, d_model]
    x = W["embed.W_E"][tokens] + (0.0 if net.shortformer else pos[None])  # residual stream x_0
    tr = Trace(logits=None)
    for l in range(net.n_layers):
        tr.resid_pre.append(x)
        qk_in = x + (pos[None] if net.shortformer else 0.0)  # shortformer: positions enter only q and k inputs
        Wq, Wk, Wv, Wo = (W[f"blocks.{l}.attn.{n}"] for n in ("W_Q", "W_K", "W_V", "W_O"))  # [H, d, dh] / [H, dh, d]
        pats, zs, outs = [], [], []
        for h in range(net.n_heads):
            q_in = qk_in + qk_delta.get((l, h, "q"), 0.0)  # this head's query input (cut if requested)
            k_in = qk_in + qk_delta.get((l, h, "k"), 0.0)  # this head's key input (cut if requested)
            q, k, v = q_in @ Wq[h], k_in @ Wk[h], x @ Wv[h]  # [B, T, dh]; values read the plain residual
            A = _softmax_causal(q @ k.transpose(0, 2, 1) / np.sqrt(Wq.shape[2]))  # [B, T, T]
            z = A @ v  # [B, T, dh]
            if (l, h) in z_replace:
                z = np.broadcast_to(z_replace[(l, h)], z.shape)  # ablation: replace this head's z
            pats.append(A)
            zs.append(z)
            outs.append(z @ Wo[h])  # this head's write into the residual stream [B, T, d]
        tr.patterns.append(np.stack(pats, 1))
        tr.z.append(np.stack(zs, 2))
        tr.head_out.append(np.stack(outs, 2))
        x = x + sum(outs)  # attention writes are summed into the residual stream
        tr.resid_mid.append(x)
        if net.has_mlp:
            m = np.maximum(x @ W[f"blocks.{l}.mlp.W_in"], 0.0) @ W[f"blocks.{l}.mlp.W_out"]  # ReLU MLP, no biases
            if l in mlp_replace:
                m = np.broadcast_to(mlp_replace[l], m.shape)
            tr.mlp_out.append(m)
            x = x + m
    tr.logits = x @ W["unembed.W_U"]
    return tr


def mlp0(net: Net, x: np.ndarray) -> np.ndarray:
    """Layer-0 MLP applied to residual vectors x (any leading shape); zero for attention-only models."""
    if not net.has_mlp:
        return np.zeros_like(x)
    return np.maximum(x @ net.W["blocks.0.mlp.W_in"], 0.0) @ net.W["blocks.0.mlp.W_out"]


def nll(logits: np.ndarray, tokens: np.ndarray) -> np.ndarray:
    """Per-position negative log-likelihood of the next token, [B, T-1] (log-softmax in float64)."""
    lg = logits[:, :-1]  # predictions for positions 1..T-1
    m = lg.max(-1, keepdims=True)
    logZ = m[..., 0] + np.log(np.exp(lg - m).sum(-1))  # log-sum-exp
    picked = np.take_along_axis(lg, tokens[:, 1:, None], -1)[..., 0]
    return logZ - picked

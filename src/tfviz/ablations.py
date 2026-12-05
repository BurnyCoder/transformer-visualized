"""Causal interventions: zero/mean ablation of heads and MLPs, and cutting the K-composition wire.

Global context: weight-based scores (circuits.py) suggest mechanisms; ablations test them causally.
Hypothesis H3 (preregistration) mean-ablates the induction head and measures the lost in-context
gain; H4b cuts only the path from the layer-0 previous-token head into the layer-1 induction head's
*keys* and measures the drop in induction attention. Interventions use TransformerLens hooks
(https://transformerlensorg.github.io/TransformerLens/generated/demos/Main_Demo.html#Hooks:-Intervening-on-Activations).
Mean ablation follows Wang et al. 2022, "Interpretability in the Wild" (https://arxiv.org/abs/2211.00593), which
replaces an activation by its mean over a reference distribution.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import torch


@torch.no_grad()
def mean_activations(model, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-position mean of every head's z ([pos, head, d_head]) and every MLP output ([pos, d_model]).

    Means are taken over the given (validation) sequences; a mean-ablated component then outputs
    its average behaviour at that position instead of input-specific information.
    """
    names = [f"blocks.{l}.attn.hook_z" for l in range(model.cfg.n_layers)]
    if not model.cfg.attn_only:
        names += [f"blocks.{l}.hook_mlp_out" for l in range(model.cfg.n_layers)]
    _, cache = model.run_with_cache(tokens, names_filter=lambda n: n in names)
    return {n: cache[n].mean(0) for n in names}


def _ablate_head(z, hook, head: int, mode: str, means):
    """Hook on hook_z: replace head `head`'s z with zeros or its per-position mean (W_O is linear, no bias)."""
    z[:, :, head] = 0.0 if mode == "zero" else means[hook.name][: z.shape[1], head]
    return z


def _ablate_mlp(out, hook, mode: str, means):
    """Hook on hook_mlp_out: replace the MLP's output with zeros or its per-position mean."""
    out[:] = 0.0 if mode == "zero" else means[hook.name][: out.shape[1]]
    return out


@torch.no_grad()
def logprobs_with_interventions(model, tokens: torch.Tensor, ablate=(), mode: str = "zero", means=None) -> torch.Tensor:
    """Log-probabilities (B, T-1, V) with components ablated.

    ablate: iterable of ("head", layer, head) or ("mlp", layer); mode: "zero" or "mean".
    """
    hooks = []
    for item in ablate:
        if item[0] == "head":
            hooks.append((f"blocks.{item[1]}.attn.hook_z", partial(_ablate_head, head=item[2], mode=mode, means=means)))
        else:
            hooks.append((f"blocks.{item[1]}.hook_mlp_out", partial(_ablate_mlp, mode=mode, means=means)))
    logits = model.run_with_hooks(tokens, fwd_hooks=hooks)
    return torch.log_softmax(logits.double(), -1)[:, :-1].cpu()


@torch.no_grad()
def patterns_with_input_cut(model, tokens: torch.Tensor, l1_head: int, side: str, remove: tuple[str, ...]) -> np.ndarray:
    """Layer-1 patterns after removing layer-0 components' writes from one side ("q" or "k") of a layer-1 head.

    remove: names among "L0H0", "L0H1", ..., "MLP0". With side="k" and remove=all layer-0 writes, the head's keys
    see only the embeddings, so any induction attention must come from Q-composition (the query carrying where to
    look) or from position-only tricks; with side="q" the reverse. Exploratory test of how layer 1 composes with
    layer 0 when the single-head K-wire cut has no effect. Returns [batch, head, q, k].
    """
    store: dict[str, torch.Tensor] = {}

    def save_z(z, hook):
        for h in range(model.cfg.n_heads):
            store[f"L0H{h}"] = z[:, :, h] @ model.blocks[0].attn.W_O[h]
        return z

    def save_mlp(out, hook):
        store["MLP0"] = out.clone()
        return out

    def cut(x_in, hook):
        delta = sum(store[r] for r in remove)
        x_in[:, :, l1_head] = x_in[:, :, l1_head] - delta
        return x_in

    pats = {}

    def grab(p, hook):
        pats["p"] = p.detach().clone()
        return p

    hooks = [("blocks.0.attn.hook_z", save_z), (f"blocks.1.hook_{side}_input", cut), ("blocks.1.attn.hook_pattern", grab)]
    if not model.cfg.attn_only:
        hooks.insert(1, ("blocks.0.hook_mlp_out", save_mlp))
    model.set_use_split_qkv_input(True)
    try:
        model.run_with_hooks(tokens, fwd_hooks=hooks)
    finally:
        model.set_use_split_qkv_input(False)
    return pats["p"].cpu().double().numpy()


@torch.no_grad()
def patterns_with_kwire_cut(model, tokens: torch.Tensor, l0_head: int, l1_head: int) -> np.ndarray:
    """Layer-1 attention patterns after removing layer-0 head `l0_head`'s output from the KEY input of `l1_head`.

    Only the key side of the layer-1 head changes; its queries and values, and every other head, see
    the normal residual stream. This isolates K-composition (paper section "Three Kinds of Composition").
    Uses TL's split QKV inputs (`hook_k_input`, [batch, pos, head, d_model]). Returns [batch, head, q, k].
    """
    store = {}

    def save_z(z, hook):
        store["out"] = z[:, :, l0_head] @ model.blocks[0].attn.W_O[l0_head]  # this head's write, [b, pos, d_model]
        return z

    def cut_key(k_in, hook):
        k_in[:, :, l1_head] = k_in[:, :, l1_head] - store["out"]
        return k_in

    pats = {}

    def grab(p, hook):
        pats["p"] = p.detach().clone()  # layer-1 pattern computed from the cut keys
        return p

    model.set_use_split_qkv_input(True)  # exposes per-head Q/K/V inputs; restored in `finally`
    try:
        model.run_with_hooks(
            tokens,
            fwd_hooks=[("blocks.0.attn.hook_z", save_z), ("blocks.1.hook_k_input", cut_key),
                       ("blocks.1.attn.hook_pattern", grab)],
        )
    finally:
        model.set_use_split_qkv_input(False)
    return pats["p"].cpu().double().numpy()

"""Weight-based circuit analyses from "A Mathematical Framework for Transformer Circuits".

Global context
--------------
Elhage et al. 2021 (https://transformer-circuits.pub/2021/framework/index.html) split every head
into a QK circuit (where to attend) and an OV circuit (what to write), and expand the logits into
paths (direct path, single heads, virtual heads). This module computes those objects from the
weights of any of our models, for the Circuits tab of the web app and for the paper.

Convention: TransformerLens stores weights for row vectors (x @ W). The paper writes column vectors
(W x). So the paper's full QK circuit W_E^T W_Q^T W_K W_E ([query token, key token] after
transposing) is `W_E @ W_Q @ W_K.T @ W_E.T` here, and the full OV circuit W_U W_O W_V W_E becomes
`W_E @ W_V @ W_O @ W_U` with rows = attended (source) token and columns = output logit.
QK circuits are divided by sqrt(d_head) so entries are directly the pre-softmax scores TL computes.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import torch


def weights_np(model) -> dict[str, np.ndarray]:
    """All weights of a HookedTransformer as float64 numpy arrays keyed by TL parameter names."""
    return {n: p.detach().double().cpu().numpy() for n, p in model.named_parameters()}


def _qk(W, layer: int, head: int) -> np.ndarray:
    """Residual-space bilinear form of a head: score(x_q, x_k) = x_q @ QK @ x_k^T (incl. 1/sqrt(d_head))."""
    Wq, Wk = W[f"blocks.{layer}.attn.W_Q"][head], W[f"blocks.{layer}.attn.W_K"][head]
    return Wq @ Wk.T / math.sqrt(Wq.shape[1])


def _ov(W, layer: int, head: int) -> np.ndarray:
    """Residual-space map of a head's OV circuit: written vector = x_src @ OV (the paper's W_O W_V)."""
    return W[f"blocks.{layer}.attn.W_V"][head] @ W[f"blocks.{layer}.attn.W_O"][head]


def qk_full(W, layer: int, head: int) -> np.ndarray:
    """Full QK circuit through the token embedding: [query token, key token] pre-softmax scores."""
    WE = W["embed.W_E"]
    return WE @ _qk(W, layer, head) @ WE.T


def qk_layer0_parts(W, head: int) -> dict[str, np.ndarray]:
    """Exact 4-way split of layer-0 attention scores for standard positional embeddings.

    x = e_tok + p_pos, so x_q QK x_k^T = tok.tok + tok.pos + pos.tok + pos.pos. The pos.pos part
    reveals a previous-token head as a sub-diagonal stripe (ARENA ch. 1.2 uses the same plot,
    https://learn.arena.education/chapter1_transformer_interp/02_intro_mech_interp/4-reverse-engineering-induction-circuits/).
    """
    WE, WP = W["embed.W_E"], W["pos_embed.W_pos"]
    QK = _qk(W, 0, head)
    return {"tok_tok": WE @ QK @ WE.T, "tok_pos": WE @ QK @ WP.T, "pos_tok": WP @ QK @ WE.T, "pos_pos": WP @ QK @ WP.T}


def ov_full(W, layer: int, head: int) -> np.ndarray:
    """Full OV circuit: [attended token, output logit] direct effect on the logits (paper's W_U W_OV W_E, transposed)."""
    return W["embed.W_E"] @ _ov(W, layer, head) @ W["unembed.W_U"]


def ov_eigenvalues(W, layer: int, head: int, exclude_bos: bool = True) -> np.ndarray:
    """Non-zero eigenvalues of the full OV circuit, computed on a d_head x d_head matrix.

    eig(W_E' W_V W_O W_U') shares its non-zero eigenvalues with eig(W_O W_U' W_E' W_V) because
    eig(AB) = eig(BA) for non-zero eigenvalues (paper section "Working with Low-Rank Matrices").
    BOS is excluded by default: it is never a target and would add an artificial row.
    """
    WE, WU = W["embed.W_E"], W["unembed.W_U"]
    if exclude_bos:
        WE, WU = WE[1:], WU[:, 1:]
    Wv, Wo = W[f"blocks.{layer}.attn.W_V"][head], W[f"blocks.{layer}.attn.W_O"][head]
    small = Wo @ WU @ WE @ Wv
    ev = np.linalg.eigvals(small)
    scale = np.abs(ev).max() if ev.size else 0.0
    return ev[np.abs(ev) > 1e-9 * scale] if scale > 0 else ev[:0]


def copying_score(eigs: np.ndarray) -> float | None:
    """Sum(lambda) / Sum(|lambda|) in [-1, 1]: +1 means the head copies (raises the attended token's logit).

    Definition from the paper's "Detecting Copying Behavior" section; None when the circuit is zero
    (e.g. a resting head, or a head whose output the unembedding never reads).
    """
    eigs = np.asarray(eigs)
    denom = np.abs(eigs).sum() if eigs.size else 0.0
    if denom < 1e-12:
        return None
    return float(np.real(eigs.sum()) / denom)


def composition_scores(W, layer_a: int = 0, layer_b: int = 1) -> dict[str, np.ndarray]:
    """Q/K/V composition scores between heads of layer_a (writers) and layer_b (readers).

    score = ||A B||_F / (||A||_F ||B||_F) with A = OV of the earlier head and B = QK (Q-composition),
    QK^T (K-composition) or OV (V-composition) of the later head, matching the paper's definition and
    TransformerLens's `all_composition_scores` (left = OV, right = QK / QK.T / OV).
    Returns {mode: array[n_heads_a, n_heads_b]}; NaN where either circuit is identically zero.
    """
    n = W[f"blocks.{layer_a}.attn.W_Q"].shape[0]
    out = {m: np.zeros((n, n)) for m in "QKV"}
    for ha, hb in itertools.product(range(n), range(n)):
        A = _ov(W, layer_a, ha)
        right = {"Q": _qk(W, layer_b, hb), "K": _qk(W, layer_b, hb).T, "V": _ov(W, layer_b, hb)}
        for m, Bm in right.items():
            denom = np.linalg.norm(A) * np.linalg.norm(Bm)
            out[m][ha, hb] = np.linalg.norm(A @ Bm) / denom if denom > 1e-12 else np.nan  # undefined for a zero circuit
    return out


def composition_baseline(d_model: int, d_head: int, n: int = 2000, seed: int = 0) -> dict[str, dict[str, float]]:
    """Mean and sd of composition scores for random Gaussian weights of the same shapes.

    The score is scale-invariant, so iid Gaussian matrices give the same distribution as TL's
    initialisation. At small d_model the baseline is high (≈ 1/sqrt(d_model), the value ARENA 1.2's tests check), so
    scores are reported next to it. Elhage et al. 2021 "subtract off the empirical expected amount for random
    matrices of the same shapes" (https://transformer-circuits.pub/2021/framework/index.html#analyzing-a-two-layer-model);
    we report the mean and also the sd, so a score can be read as a z-score. TL's `all_composition_scores` subtracts
    no baseline.
    """
    rng = np.random.default_rng(seed)
    vals = {m: [] for m in "QKV"}
    for _ in range(n):
        Wv, Wq, Wk, Wv2 = (rng.standard_normal((d_model, d_head)) for _ in range(4))
        Wo, Wo2 = rng.standard_normal((d_head, d_model)), rng.standard_normal((d_head, d_model))
        A, QK, OV2 = Wv @ Wo, Wq @ Wk.T, Wv2 @ Wo2
        for m, Bm in {"Q": QK, "K": QK.T, "V": OV2}.items():
            vals[m].append(np.linalg.norm(A @ Bm) / (np.linalg.norm(A) * np.linalg.norm(Bm)))
    return {m: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "n": n} for m, v in vals.items()}


def kcomp_circuit(W, l0_head: int, l1_head: int) -> np.ndarray:
    """K-composition circuit [query token, token read by the layer-0 head at the key position].

    = W_E QK^{1,h1} (W_E OV^{0,h0})^T. For an induction head fed by a previous-token head, the key at
    position j carries the barcode of x_{j-1}, so this matrix is diagonal-dominant ("same-matching",
    paper section "How Induction Heads Work").
    """
    WE = W["embed.W_E"]
    return WE @ _qk(W, 1, l1_head) @ (WE @ _ov(W, 0, l0_head)).T


@torch.no_grad()
def path_expansion(model, cache) -> dict[str, torch.Tensor]:
    """Exact expansion of the logits into 36 paths, with attention patterns and ReLU gates frozen.

    The paper's path expansion (sections "Path Expansion of Logits", "Virtual Attention Heads") is for
    attention-only models. With patterns frozen, heads are linear; freezing each MLP's ReLU on/off gate
    (our extension, labelled as such in the UI and paper) makes MLPs linear too, so

        logits = W_U (1 + M1)(1 + A1)(1 + M0)(1 + A0) x0,   A_l = sum of heads of layer l,

    expands into 3 x 2 x 3 x 2 = 36 terms: the direct path, single components, virtual heads, etc.
    Returns {path name: logits contribution [batch, pos, vocab]}; the terms sum exactly to the logits.
    """
    cfg = model.cfg
    x0 = cache["hook_embed"] + (cache["hook_pos_embed"] if cfg.positional_embedding_type == "standard" else 0.0)

    def head_fn(layer, h):
        P = cache[f"blocks.{layer}.attn.hook_pattern"][:, h]  # [b, q, k], frozen
        Wv, Wo = model.blocks[layer].attn.W_V[h], model.blocks[layer].attn.W_O[h]
        return lambda x: P @ (x @ Wv) @ Wo

    def mlp_fn(layer):
        gate = (cache[f"blocks.{layer}.mlp.hook_pre"] > 0).to(x0.dtype)  # frozen ReLU gate
        Win, Wout = model.blocks[layer].mlp.W_in, model.blocks[layer].mlp.W_out
        return lambda x: ((x @ Win) * gate) @ Wout

    stages = []
    for layer in range(cfg.n_layers):
        stages.append([(f"L{layer}H{h}", head_fn(layer, h)) for h in range(cfg.n_heads)])
        if not cfg.attn_only:
            stages.append([(f"MLP{layer}", mlp_fn(layer))])
    terms = {}
    for choice in itertools.product(*[[None] + s for s in stages]):  # None = skip this stage
        x = x0
        names = []
        for c in choice:
            if c is not None:
                names.append(c[0])
                x = c[1](x)
        terms["->".join(names) or "direct"] = x @ model.W_U
    return terms


def path_order(name: str) -> int:
    """Number of components on a path (0 for the direct path)."""
    return 0 if name == "direct" else name.count("->") + 1

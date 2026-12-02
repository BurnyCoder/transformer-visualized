"""Hand-crafted transformer: same shapes as the trained model, every weight set by hand.

Global context
--------------
The UI lets the viewer switch between a *trained* model (whatever gradient descent found) and this
*designed* model, in which each residual-stream subspace and each component has one named job.
It is a worked example of the mechanisms described by Elhage et al. 2021
(https://transformer-circuits.pub/2021/framework/index.html):

* the residual stream as a communication channel with disjoint subspaces ("Subspaces and Residual
  Stream Bandwidth" section);
* a previous-token head in layer 0 and an induction head in layer 1 that reads its output through
  **K-composition** ("How Induction Heads Work" section);
* an MLP that acts as a lookup table (here: "which word classes may follow this word").

Residual layout (d_model = 32, all dimensions used; plan section 3):

    dims  0-5   word barcode: 6-bit +-1 even-parity code (BOS = 0)       written by W_E
    dims  6-9   position (cos, sin) at two frequencies                    written by W_pos
    dims 10-15  previous word's barcode                                   written by L0H0
    dims 16-21  copied word's barcode                                     written by L1H0
    dims 22-29  log P(next class | current word) for the 8 target classes written by MLP0
    dim  30     constant 1                                                written by W_E
    dim  31     is-BOS flag (= 5)                                         written by W_E

L0H1 and L1H1 are "resting" heads: they attend to BOS and write nothing (an attention sink), and
MLP1 is zero. A handful of scalar dials (`Knobs`) are tuned on validation data only (`tune_knobs`).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache

import numpy as np
import torch

from tfviz import grammar as g
from tfviz.config import ArchCfg
from tfviz.model import build_model, load_weights

# Residual subspaces (slices into d_model = 32).
BAR = slice(0, 6)
POS = slice(6, 10)
PREV = slice(10, 16)
COPY = slice(16, 22)
NEXT = slice(22, 30)
CONST = 30
ISBOS = 31
ISBOS_VALUE = 5.0  # larger flag value strengthens the BOS-sink terms without large weights

# Position frequencies (radians per position): a low frequency removes aliasing across 24 positions,
# a high one makes neighbours distinguishable (plan section 3; worst-case prev-attention ~0.975).
OMEGA = (math.pi / 12, 47 * math.pi / 60)

# Successor sets: the words that may follow each context. Barcode leakage only matters inside these.
_SUCCESSOR_CLASSES = [("DET_S",), ("ADJ", "ANIMAL"), ("ANIMAL",), ("VERB",), ("END", "PREP"), ("DET_O",), ("PLACE",)]


def _even_parity_codewords() -> np.ndarray:
    """All 32 vectors in {+1,-1}^6 with an even number of -1 entries."""
    words = [w for w in itertools.product([1.0, -1.0], repeat=6) if sum(x < 0 for x in w) % 2 == 0]
    return np.array(words)


@lru_cache(maxsize=1)
def barcodes() -> np.ndarray:
    """Assign a barcode to every token (BOS = 0) minimising leakage inside successor sets.

    Even-parity codes have pairwise dot products in {6, 2, -2, -6}, so copying word w raises the
    logit of a dot-2 neighbour by alpha/3. A seeded local search over assignments penalises dot-2
    pairs (cost 1), complements (-6, cost 0.5) and dot -2 pairs (cost 0.25) inside each successor set.
    Deterministic: same result on every call and machine.
    """
    cw = _even_parity_codewords()
    sets = [[t for c in cs for t in g.CLASS_TOKENS[g.CLASSES.index(c)]] for cs in _SUCCESSOR_CLASSES]
    words = list(range(1, len(g.VOCAB)))  # every token except BOS
    cost_of = {6.0: 1e9, 2.0: 1.0, -2.0: 0.25, -6.0: 0.5}

    def cost(assign: dict[int, int]) -> float:
        total = 0.0
        for s in sets:
            for a, b in itertools.combinations(s, 2):
                total += cost_of[float(cw[assign[a]] @ cw[assign[b]])]
        return total

    rng = np.random.default_rng(0)
    best, best_cost = None, np.inf
    for _ in range(20):  # random restarts
        perm = rng.permutation(len(cw))
        assign = {w: int(perm[i]) for i, w in enumerate(words)}
        c = cost(assign)
        improved = True
        while improved:  # first-improvement local search over swaps (including unused codewords)
            improved = False
            for w in words:
                used = set(assign.values())
                for alt in [int(x) for x in range(len(cw))]:
                    if alt == assign[w]:
                        continue
                    trial = dict(assign)
                    if alt in used:  # swap with the word that holds `alt`
                        other = next(k for k, v in assign.items() if v == alt)
                        trial[other] = assign[w]
                    trial[w] = alt
                    tc = cost(trial)
                    if tc < c - 1e-12:
                        assign, c, improved = trial, tc, True
                        break
        if c < best_cost:
            best, best_cost = assign, c
    B = np.zeros((len(g.VOCAB), 6))
    for w, i in best.items():
        B[w] = cw[i]
    B.setflags(write=False)
    return B


# Default copy strengths per *target* class (plan section 3: alpha_c = log(1 + pi/((1-pi) P_g(c))) at pi ~ 0.85).
_DEFAULT_ALPHA = {"END": 2.7, "DET_S": 1.1, "ADJ": 3.8, "ANIMAL": 3.6, "VERB": 3.2, "PREP": 3.4, "DET_O": 2.5, "PLACE": 3.4}


@dataclass(frozen=True)
class Knobs:
    """The scalar "dials" of the hand-crafted model (tuned on validation data by `tune_knobs`)."""

    prev_kappa: float = 6.0  # L0H0 score amplitude per frequency (score = kappa*(cos w1 d + cos w2 d))
    lam: float = 2.5  # L1H0 match strength: score = lam * (barcode . previous-barcode)
    sink: float = 9.7  # L1H0 score on the BOS key (wins when nothing matches)
    rest: float = 10.0  # resting heads' score on BOS
    floor: float = -10.0  # log-probability used for impossible next classes
    alpha: dict = field(default_factory=lambda: dict(_DEFAULT_ALPHA))  # copy boost per target class

    def to_dict(self) -> dict:
        return asdict(self)


def class_logprob_table(floor: float) -> np.ndarray:
    """L[c, k] = log P(next class = TARGET_CLASSES[k] | current class c), floored at `floor`."""
    T = g.class_transition_matrix()
    tgt = [g.CLASSES.index(c) for c in g.TARGET_CLASSES]
    with np.errstate(divide="ignore"):
        return np.maximum(np.log(T[:, tgt]), floor)


def _rot(theta: float) -> np.ndarray:
    """2x2 rotation matrix R(theta) = [[cos, -sin], [sin, cos]]."""
    return np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])


def build_state_dict(knobs: Knobs, arch: ArchCfg | None = None) -> dict[str, torch.Tensor]:
    """Construct every weight matrix of the hand-crafted model (TL names and shapes, float32)."""
    arch = arch or ArchCfg()
    assert (arch.d_model, arch.n_heads, arch.d_head, arch.n_layers) == (32, 2, 8, 2), "layout needs the main shape"
    V, D, H, Dh, M, N = arch.d_vocab, arch.d_model, arch.n_heads, arch.d_head, arch.d_mlp, arch.n_ctx
    sqrt_dh = math.sqrt(Dh)  # TL divides attention scores by sqrt(d_head)
    B = barcodes()

    # --- Embeddings: barcode + constant + is-BOS flag; positions on two circles. ---
    W_E = np.zeros((V, D))
    W_E[:, BAR] = B
    W_E[:, CONST] = 1.0
    W_E[g.BOS, ISBOS] = ISBOS_VALUE
    W_pos = np.zeros((N, D))
    i = np.arange(N)
    W_pos[:, POS] = np.stack([np.cos(OMEGA[0] * i), np.sin(OMEGA[0] * i), np.cos(OMEGA[1] * i), np.sin(OMEGA[1] * i)], 1)

    W_Q, W_K, W_V = np.zeros((2, H, D, Dh)), np.zeros((2, H, D, Dh)), np.zeros((2, H, D, Dh))
    W_O = np.zeros((2, H, Dh, D))

    # --- L0H0 previous-token head. q_i = s R(-w) p_i (row form: p @ s R(w)), k_j = s p_j, so the
    # score is s^2 (cos w1 (i-1-j) + cos w2 (i-1-j)) / sqrt(d_head): maximal at j = i - 1. ---
    s = math.sqrt(knobs.prev_kappa * sqrt_dh)
    for f, w in enumerate(OMEGA):
        rows = slice(POS.start + 2 * f, POS.start + 2 * f + 2)
        W_Q[0, 0, rows, 2 * f : 2 * f + 2] = s * _rot(w)
        W_K[0, 0, rows, 2 * f : 2 * f + 2] = s * np.eye(2)
    W_V[0, 0, BAR, 0:6] = np.eye(6)  # read the attended word's barcode ...
    W_O[0, 0, 0:6, PREV] = np.eye(6)  # ... and write it into the previous-word subspace

    # --- L1H0 induction head: query = current barcode, key = previous-word barcode (K-composition
    # with L0H0), plus a constant-query / is-BOS-key term that makes BOS a sink when nothing matches. ---
    c = math.sqrt(knobs.lam * sqrt_dh)
    W_Q[1, 0, BAR, 0:6] = c * np.eye(6)
    W_K[1, 0, PREV, 0:6] = c * np.eye(6)
    b = math.sqrt(knobs.sink * sqrt_dh / ISBOS_VALUE)
    W_Q[1, 0, CONST, 6] = b
    W_K[1, 0, ISBOS, 6] = b
    W_V[1, 0, BAR, 0:6] = np.eye(6)  # read the barcode of the token after the match ...
    W_O[1, 0, 0:6, COPY] = np.eye(6)  # ... and write it into the copied-word subspace

    # --- Resting heads L0H1, L1H1: attend to BOS, write nothing (zero OV). ---
    a = math.sqrt(knobs.rest * sqrt_dh / ISBOS_VALUE)
    for layer in (0, 1):
        W_Q[layer, 1, CONST, 7] = a
        W_K[layer, 1, ISBOS, 7] = a

    # --- MLP0 "grammar book": one detector neuron per token; neuron w fires (pre = 2) only for word w,
    # then writes log P(next class | class(w)) into the next-class subspace. ---
    W_in = np.zeros((2, D, M))
    W_out = np.zeros((2, M, D))
    L = class_logprob_table(knobs.floor)
    for w in range(V):
        if w == g.BOS:
            W_in[0, ISBOS, w] = 2.0 / ISBOS_VALUE  # BOS neuron reads the is-BOS flag
        else:
            W_in[0, BAR, w] = B[w]  # barcode . barcode = 6 for the word itself, <= 2 otherwise
            W_in[0, CONST, w] = -4.0  # threshold: 6 - 4 = 2 > 0, 2 - 4 < 0
        W_out[0, w, NEXT] = L[g.TOKEN_CLASS[w]] / 2.0  # post-activation is 2 -> writes L[class]
    # MLP1 stays zero.

    # --- Unembedding: logit(w) = log P(class(w) | x) - log |class(w)| + alpha_class(w) * copy match. ---
    W_U = np.zeros((D, V))
    for w in range(V):
        if w == g.BOS:
            W_U[CONST, w] = -30.0  # BOS is never a target
            continue
        cls = g.CLASSES[g.TOKEN_CLASS[w]]
        W_U[NEXT.start + g.TARGET_CLASSES.index(cls), w] = 1.0
        W_U[CONST, w] = -math.log(len(g.CLASS_TOKENS[g.TOKEN_CLASS[w]]))
        W_U[COPY, w] = knobs.alpha[cls] / 6.0 * B[w]

    sd = {"embed.W_E": W_E, "pos_embed.W_pos": W_pos, "unembed.W_U": W_U}
    for layer in range(2):
        sd[f"blocks.{layer}.attn.W_Q"] = W_Q[layer]
        sd[f"blocks.{layer}.attn.W_K"] = W_K[layer]
        sd[f"blocks.{layer}.attn.W_V"] = W_V[layer]
        sd[f"blocks.{layer}.attn.W_O"] = W_O[layer]
        sd[f"blocks.{layer}.mlp.W_in"] = W_in[layer]
        sd[f"blocks.{layer}.mlp.W_out"] = W_out[layer]
    return {k: torch.tensor(v, dtype=torch.float32) for k, v in sd.items()}


def build_handcrafted_model(knobs: Knobs | None = None, device: str | None = None):
    """A HookedTransformer with the hand-crafted weights loaded (biases stay frozen at zero)."""
    model = build_model(ArchCfg(), seed=0, device=device)
    return load_weights(model, build_state_dict(knobs or Knobs()))


# Metadata for the UI and paper: named subspaces, head roles, neuron labels.
SUBSPACES = [
    {"name": "word barcode", "dims": list(range(0, 6)), "written_by": "embed", "read_by": ["L0H0 V", "L1H0 Q", "L1H0 V", "MLP0"]},
    {"name": "position", "dims": list(range(6, 10)), "written_by": "pos_embed", "read_by": ["L0H0 Q", "L0H0 K"]},
    {"name": "previous word", "dims": list(range(10, 16)), "written_by": "L0H0", "read_by": ["L1H0 K"]},
    {"name": "copied word", "dims": list(range(16, 22)), "written_by": "L1H0", "read_by": ["unembed"]},
    {"name": "next-class scores", "dims": list(range(22, 30)), "written_by": "MLP0", "read_by": ["unembed"]},
    {"name": "constant 1", "dims": [30], "written_by": "embed", "read_by": ["MLP0", "L1H0 Q", "resting heads Q", "unembed"]},
    {"name": "is-BOS flag", "dims": [31], "written_by": "embed", "read_by": ["MLP0", "L1H0 K", "resting heads K"]},
]
HEAD_ROLES = {
    "L0H0": "previous-token head: copies the previous word's barcode",
    "L0H1": "resting head: attends to BOS, writes nothing",
    "L1H0": "induction head: finds an earlier copy of the current word, copies the word after it",
    "L1H1": "resting head: attends to BOS, writes nothing",
}


def neuron_labels() -> dict[str, str]:
    """MLP0 neuron w detects word w; all other neurons (and MLP1) are unused."""
    return {f"L0N{w}": f"detects '{g.VOCAB[w]}'" for w in range(len(g.VOCAB))}


def knobs_to_vector(k: Knobs) -> np.ndarray:
    """Pack the tuned dials (lam, sink, 8 alphas) into a vector for the optimiser."""
    return np.array([k.lam, k.sink] + [k.alpha[c] for c in g.TARGET_CLASSES])


def vector_to_knobs(v: np.ndarray, base: Knobs) -> Knobs:
    """Inverse of knobs_to_vector."""
    return replace(base, lam=float(v[0]), sink=float(v[1]), alpha={c: float(x) for c, x in zip(g.TARGET_CLASSES, v[2:])})


def tune_knobs(tokens: np.ndarray, base: Knobs | None = None, device: str | None = None, maxiter: int = 400) -> Knobs:
    """Tune (lam, sink, alphas) by Nelder-Mead on mean next-token loss over all positions of `tokens`.

    Uses validation data only (never test). Maximum likelihood on all positions is the objective
    a trained model also optimises, so the comparison trained vs hand-crafted is like for like.
    """
    from scipy.optimize import minimize

    base = base or Knobs()
    model = build_handcrafted_model(base, device=device)
    x = torch.as_tensor(tokens, device=next(model.parameters()).device)

    def objective(v: np.ndarray) -> float:
        load_weights(model, build_state_dict(vector_to_knobs(v, base)))
        with torch.no_grad():
            logits = model(x)[:, :-1].double()
            return float(torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1)))

    res = minimize(objective, knobs_to_vector(base), method="Nelder-Mead", options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 1e-6})
    return vector_to_knobs(res.x, base)

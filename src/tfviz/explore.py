"""Exploratory analyses (labelled as exploratory everywhere they are reported; preregistration section 6).

Global context
--------------
The confirmatory hypotheses test for the textbook circuit (previous-token head -> induction head). These
analyses describe what the models actually do, whatever the hypothesis outcomes:

1. **Attention by relative offset** (t - j = 0, 1, 2, ...) and by the attended token's word class, for every
   head: is a head "previous-token", "two back", "sentence start", ...?
2. **Prefix-match precision of layer-1 heads.** For positions where copying pays (mask E), the
   Bayes-optimal copy targets are the positions a_j + L of earlier sentences j whose first L tokens equal the
   current partial sentence (length L). These are a subset of the one-token induction targets
   {s+1 : x_s = x_t}. A one-token induction head spreads its mass over all one-token targets; a head that
   matches the whole prefix concentrates on the Bayes targets. We report the mass on Bayes targets, the mass
   on one-token targets, and the chance precision (|Bayes targets| / |one-token targets|).
3. **Learning order** (Musat et al. 2025, Bietti et al. 2023) from weight-only measures over checkpoints:
   copy trace tr(W_E OV W_U) of the induction head, match trace tr(K-composition circuit), positional
   previous-token alignment sum_i p_i QK p_{i-1}^T of the previous-token head; plus behavioural emergence steps
   from metrics.jsonl (S1 near the bigram oracle, G at half its final value, head scores crossing 0.4).
"""

from __future__ import annotations

import json
import logging

import numpy as np
import torch

from tfviz import circuits as ci
from tfviz import grammar as g
from tfviz import oracles
from tfviz.paths import RESULTS, RUNS

log = logging.getLogger("tfviz.explore")
MAX_OFFSET = 8


def offset_profile(pattern: np.ndarray) -> list[float]:
    """Mean attention from t to t - d for d = 0..MAX_OFFSET (over t >= d), plus the remainder at larger offsets."""
    B, T, _ = pattern.shape
    prof = []
    for d in range(MAX_OFFSET + 1):
        prof.append(float(np.diagonal(pattern, offset=-d, axis1=-2, axis2=-1)[:, :].mean()) if d < T else 0.0)
    return prof


def class_profile(pattern: np.ndarray, tokens: np.ndarray) -> dict[str, float]:
    """Average attention mass on keys of each word class (over all queries t >= 1)."""
    cls = np.asarray(g.TOKEN_CLASS)[tokens]  # [B, T] class of each key position
    out = {}
    for c, name in enumerate(g.CLASSES):
        m = (cls == c)[:, None, :]  # key positions of this class
        out[name] = float((pattern * m).sum(-1)[:, 1:].mean())
    return out


def bayes_targets(tokens: np.ndarray, mask_E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boolean [B, T, T] arrays: (Bayes copy targets, one-token induction targets) for queries t in E."""
    B, T = tokens.shape
    bayes = np.zeros((B, T, T), dtype=bool)
    one = np.zeros((B, T, T), dtype=bool)
    for b in range(B):
        seq = tokens[b]
        starts = [1] + [i + 1 for i in range(T) if seq[i] == g.END]  # sentence start positions (first is after BOS)
        for t in range(1, T - 1):
            if not mask_E[b, t]:
                continue
            for s in range(t):  # one-token targets s + 1 with x_s = x_t
                if seq[s] == seq[t]:
                    one[b, t, s + 1] = True
            cur = max(i for i in starts if i <= t)  # start of the current sentence
            u = list(seq[cur : t + 1])  # current partial sentence
            L = len(u)
            for a in starts:
                if 1 <= a < cur and a + L <= t and list(seq[a : a + L]) == u:
                    bayes[b, t, a + L] = True  # the token after the matching prefix of an earlier sentence
    return bayes, one


def prefix_match(pattern: np.ndarray, bayes: np.ndarray, one: np.ndarray, mask_E: np.ndarray) -> dict[str, float]:
    """Mass on Bayes targets vs one-token targets at E positions, and the chance precision."""
    sel = np.zeros(pattern.shape[:2], dtype=bool)
    sel[:, : mask_E.shape[1]] = mask_E
    mb = (pattern * bayes).sum(-1)[sel]
    mo = (pattern * one).sum(-1)[sel]
    chance = (bayes.sum(-1)[sel] / np.maximum(1, one.sum(-1)[sel]))
    return {"mass_bayes": float(mb.mean()), "mass_one_token": float(mo.mean()),
            "precision": float(mb.sum() / max(1e-12, mo.sum())), "chance_precision": float(chance.mean())}


def weight_measures(W: dict, prev: tuple[int, int], ind: tuple[int, int]) -> dict[str, float]:
    """Weight-only progress measures (Musat et al. 2025, adapted to TL row vectors)."""
    WE, WP, WU = W["embed.W_E"][1:], W["pos_embed.W_pos"], W["unembed.W_U"][:, 1:]
    QKp = ci._qk(W, 0, prev[1])
    alpha = float(np.sum([WP[i] @ QKp @ WP[i - 1] for i in range(1, WP.shape[0])]))
    beta = float(np.trace(ci.kcomp_circuit(W, prev[1], ind[1])[1:, 1:])) if ind[0] == 1 else float("nan")
    gamma = float(np.trace(WE @ ci._ov(W, ind[0], ind[1]) @ WU))
    return {"alpha_prev_alignment": alpha, "beta_match_trace": beta, "gamma_copy_trace": gamma}


def _first_step(steps, values, cond) -> int | None:
    for s, v in zip(steps, values):
        if v is not None and cond(v):
            return int(s)
    return None


def behavioural_order(run_id: str, bigram_S1: float) -> dict:
    recs = [json.loads(x) for x in (RUNS / run_id / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    st = [r["step"] for r in recs]
    gfin = recs[-1]["G"]
    return {
        "S1_within_0.05_of_bigram": _first_step(st, [r["loss_S1"] for r in recs], lambda v: v <= bigram_S1 + 0.05),
        "G_half_final": _first_step(st, [r["G"] for r in recs], lambda v: v >= 0.5 * gfin),
        "prev_L0_ge_0.4": _first_step(st, [max(r["prev_L0"]) for r in recs], lambda v: v >= 0.4),
        "isgram_L1_ge_0.4": _first_step(st, [max(r["isgram_L1"]) if "isgram_L1" in r else None for r in recs], lambda v: v >= 0.4),
        "G_final": gfin,
    }


def phase_explore(force: bool = False, runs: str | None = None, **_) -> dict:
    """Run the exploratory analyses on the main seeds and the hand-crafted model (val split only)."""
    from tfviz.export_web import _arch_of
    from tfviz.model import model_from_weights
    from tfviz.pipeline import _write_json, load_split

    val = load_split("val")
    n = 2000
    toks = val.tokens[:n]
    arr = np.load(RESULTS / "oracles" / "val_arrays.npz")
    mask_E = arr["mask_E"][:n]
    bayes, one = bayes_targets(toks, mask_E)
    bigram_S1 = float(np.mean(arr["nll_bigram"][:n][arr["mask_S1"][:n]]))
    ids = runs.split(",") if runs else sorted(p.parent.name for p in RUNS.glob("main_s*/final.safetensors")) + ["handcrafted"]
    out = {}
    for rid in ids:
        arch = _arch_of(rid)
        model = model_from_weights(arch, RUNS / rid / "final.safetensors", device="cpu")
        with torch.no_grad():
            _, cache = model.run_with_cache(torch.as_tensor(toks))
        heads = {}
        for l in range(arch.n_layers):
            for h in range(arch.n_heads):
                pat = cache[f"blocks.{l}.attn.hook_pattern"][:, h].double().numpy()
                heads[f"L{l}H{h}"] = {"offset": offset_profile(pat), "key_class": class_profile(pat, toks),
                                      "prefix_match": prefix_match(pat, bayes, one, mask_E)}
        res = {"heads": heads}
        # Extended wire cuts (exploratory): remove all layer-0 writes (and MLP0) from the Q or K side of each L1 head.
        from tfviz.ablations import patterns_with_input_cut
        from tfviz.metrics import induction_score_gram

        if arch.n_layers >= 2:
            x = torch.as_tensor(toks)
            all0 = tuple(f"L0H{h}" for h in range(arch.n_heads)) + (() if arch.attn_only else ("MLP0",))
            cuts = {}
            for h1 in range(arch.n_heads):
                base = float(induction_score_gram(cache["blocks.1.attn.hook_pattern"].double().numpy(), toks, mask_E)[h1])
                row = {"isgram_base": base}
                for side in ("q", "k"):
                    for name, rem in (("attn0", all0[: arch.n_heads]), ("attn0+mlp0", all0)):
                        pc = patterns_with_input_cut(model, x, h1, side, rem)
                        row[f"{side}_cut_{name}"] = float(induction_score_gram(pc, toks, mask_E)[h1])
                cuts[f"L1H{h1}"] = row
            res["input_cuts"] = cuts
        ev_p = RUNS / rid / "eval_val.json"
        if ev_p.exists() and rid.startswith("main"):
            hs = json.loads(ev_p.read_text(encoding="utf-8"))["heads_selected_on_val"]
            ck = sorted((RUNS / rid / "checkpoints").glob("step_*.safetensors"))
            traj = []
            for f in ck:
                W = ci.weights_np(model_from_weights(arch, f, device="cpu"))
                traj.append({"step": int(f.stem.split("_")[1]), **weight_measures(W, tuple(hs["prev"]), tuple(hs["induction"]))})
            res["weight_trajectory"] = traj
            res["behavioural_order"] = behavioural_order(rid, bigram_S1)
        out[rid] = res
        log.info("explored %s", rid)
    _write_json(RESULTS / "exploratory.json", out)
    _write_json(RESULTS / "exploratory_position_bigram.json", position_bigram_reference())
    return out


def position_bigram_reference(n_train: int = 500_000, seed_key: tuple[int, ...] = (6,)) -> dict:
    """Exploratory: the best predictor that uses only (current token, position), estimated by counting.

    A model that cannot move information between positions (the MLP-only baseline) can still use the position.
    Position correlates with the lengths of earlier sentences, which copies repeat, so P(next | token, position)
    can beat the position-blind bigram oracle slightly on copy positions. Counts come from fresh sequences drawn
    with a separate SeedSequence spawn key (never val/test), with add-0.5 smoothing; G is evaluated on val and on test
    (the MLP-only baseline it is compared with is reported on test; audit 4, Y8).
    """
    from tfviz import data
    from tfviz.pipeline import load_split

    rng = np.random.default_rng(np.random.SeedSequence(data.ROOT_ENTROPY, spawn_key=seed_key))
    V, T = len(g.VOCAB), data.N_CTX
    counts = np.full((T - 1, V, V), 0.5)
    for _ in range(n_train // 50_000):
        tok = data.sample_sequences(rng, 50_000, T, data.P_REP).tokens
        for t in range(T - 1):
            np.add.at(counts[t], (tok[:, t], tok[:, t + 1]), 1.0)
    counts[:, :, g.BOS] = 0.0  # BOS is never a target
    P = counts / counts.sum(-1, keepdims=True)
    out = {"n_train_sequences": n_train}
    for split in ("val", "test"):  # same counts, evaluated on both held-out splits
        b = load_split(split)
        arr = np.load(RESULTS / "oracles" / f"{split}_arrays.npz")
        x, y = b.tokens[:, :-1], b.tokens[:, 1:]
        nll = -np.log(P[np.arange(T - 1)[None, :], x, y])  # P(x_{t+1} | x_t, t) per prediction position
        E = arr["mask_E"]
        out[f"G_{split}"] = float(oracles.gain_fraction(arr["nll_bigram"][E].mean(), arr["nll_bayes"][E].mean(), nll[E].mean()))
        out[f"loss_E_{split}"] = float(nll[E].mean())
    return out

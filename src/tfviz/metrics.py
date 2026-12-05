"""Loss summaries with cluster-bootstrap confidence intervals, and the in-context gain fraction G.

Global context: positions inside one sequence are correlated (the same copied sentence drives
several E-positions), so confidence intervals resample whole sequences (cluster bootstrap;
Field & Welsh 2007, https://doi.org/10.1111/j.1467-9868.2007.00593.x). Every loss statistic is a
ratio estimator sum(nll * mask) / sum(mask) recomputed on each bootstrap resample. Seed-to-seed
variation is summarised separately with a t-interval across runs (analyze.py).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats

from tfviz.oracles import gain_fraction

BOOTSTRAP_B: int = 10_000  # number of bootstrap resamples (preregistered)


def per_sequence_sums(nll: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-sequence (sum of masked nll, count of masked positions); the sufficient statistics."""
    m = mask.astype(float)
    return np.where(mask, nll, 0.0).sum(1), m.sum(1)


def masked_mean(nll: np.ndarray, mask: np.ndarray) -> float:
    """Mean nll over masked positions (ratio estimator, positions pooled across sequences)."""
    s, c = per_sequence_sums(nll, mask)
    return float(s.sum() / c.sum())


def cluster_bootstrap(
    sums: dict[str, tuple[np.ndarray, np.ndarray]],
    statistic: Callable[[dict], float | np.ndarray],
    B: int = BOOTSTRAP_B,
    seed: int = 0,
    chunk: int = 250,
) -> tuple[float, float, float]:
    """Point estimate and 95% percentile CI of `statistic` under resampling of sequences.

    `statistic` is called once on the full-sample means (floats) and then on arrays of resampled means, so it must
    be elementwise arithmetic. `sums` maps a name to
    per-sequence (sum, count) arrays that share the same sequences, so joint
    statistics (e.g. G, which combines model, bigram and Bayes losses on identical sequences) keep
    their pairing. Resampling uses multinomial counts in chunks to bound memory.
    """
    names = list(sums)
    n = len(next(iter(sums.values()))[0])
    S = np.stack([sums[k][0] for k in names])  # (n_names, n)
    C = np.stack([sums[k][1] for k in names])
    point = statistic({k: float(S[i].sum() / C[i].sum()) for i, k in enumerate(names)})
    rng = np.random.default_rng(seed)
    vals = []
    for start in range(0, B, chunk):
        # Each resample draws n sequences with replacement; bincount turns the draws into per-sequence counts
        # (exactly the multinomial bootstrap weights), and one matrix product gives every resampled ratio.
        idx = rng.integers(0, n, size=(min(chunk, B - start), n))
        W = np.stack([np.bincount(r, minlength=n) for r in idx]).astype(np.float64)  # (chunk, n)
        means = ((W @ S.T) / (W @ C.T)).T  # (n_names, chunk) resampled ratio estimates
        # `statistic` is plain arithmetic on its inputs, so it is evaluated on whole arrays of resamples at once.
        vals.extend(np.asarray(statistic({k: means[i] for i, k in enumerate(names)}), dtype=float).ravel())
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def loss_stat(nll: np.ndarray, mask: np.ndarray, B: int = BOOTSTRAP_B, seed: int = 0) -> dict:
    """Masked mean loss with its cluster-bootstrap 95% CI, as a JSON-ready dict."""
    mean, lo, hi = cluster_bootstrap({"m": per_sequence_sums(nll, mask)}, lambda d: d["m"], B, seed)
    return {"mean": mean, "ci95": [lo, hi], "n_pos": int(mask.sum()), "n_seq": int(mask.shape[0])}


def gain_stat(
    nll_model: np.ndarray, nll_bigram: np.ndarray, nll_bayes: np.ndarray, mask: np.ndarray,
    B: int = BOOTSTRAP_B, seed: int = 0,
) -> dict:
    """G = (L_bigram - L_model) / (L_bigram - L_Bayes) on `mask`, with a paired cluster-bootstrap CI."""
    sums = {k: per_sequence_sums(v, mask) for k, v in
            {"model": nll_model, "bigram": nll_bigram, "bayes": nll_bayes}.items()}
    mean, lo, hi = cluster_bootstrap(sums, lambda d: gain_fraction(d["bigram"], d["bayes"], d["model"]), B, seed)
    return {"mean": mean, "ci95": [lo, hi], "n_pos": int(mask.sum()), "n_seq": int(mask.shape[0])}


def prev_token_score(patterns: np.ndarray) -> np.ndarray:
    """Mean attention from position t to t-1 (t >= 1), per head. patterns: [batch, head, q, k].

    Same definition as ARENA ch. 1.2's previous-token detector (`pattern.diagonal(-1).mean()`,
    https://learn.arena.education/chapter1_transformer_interp/02_intro_mech_interp/2-finding-induction-heads/).
    """
    return np.diagonal(patterns, offset=-1, axis1=-2, axis2=-1).mean(axis=(0, 2))


def induction_score_gram(patterns: np.ndarray, tokens: np.ndarray, mask_E: np.ndarray) -> np.ndarray:
    """In-distribution induction score per head: attention mass on {s+1 : x_s = x_t, s < t}, averaged over E.

    This is the induction pattern of TransformerLens's head detector (duplicate-token pattern shifted
    right by one) evaluated on grammar data at the positions where copying pays (mask E), so it measures
    induction behaviour on the training distribution rather than only on repeated random tokens.
    patterns: [batch, head, q, k]; tokens: [batch, T]; mask_E: [batch, T-1] (prediction positions).
    """
    B, H, T, _ = patterns.shape
    x = tokens
    dup = (x[:, :, None] == x[:, None, :]) & np.tril(np.ones((T, T), dtype=bool), k=-1)[None]  # x_s == x_t, s < t
    target = np.zeros_like(dup)
    target[:, :, 1:] = dup[:, :, :-1]  # shift right: attend to s + 1 (s + 1 <= t holds since s < t)
    mass = (patterns * target[:, None]).sum(-1)  # [batch, head, q]
    sel = np.zeros((B, T), dtype=bool)
    sel[:, : T - 1] = mask_E
    return np.array([mass[:, h][sel].mean() for h in range(H)])


def induction_score_rand(patterns: np.ndarray, span: int) -> np.ndarray:
    """Classic induction score on BOS + r + r (+ ...): attention from t to t - span + 1, for t > span.

    ARENA's `pattern.diagonal(offset=1 - seq_len)` with seq_len = span; out of distribution for our
    models (random words never repeat like this in training), so it is reported as secondary.
    """
    d = np.diagonal(patterns, offset=-(span - 1), axis1=-2, axis2=-1)  # entries (t, t - span + 1)
    return d[:, :, 1:].mean(axis=(0, 2))  # first entry is t = span-1 -> key 0 (BOS); skip it


def t_interval(values) -> dict:
    """Mean and 95% t-interval across runs (seeds); n=1 gives a degenerate interval."""
    v = np.asarray(values, dtype=float)
    m = float(v.mean())
    if v.size < 2:
        return {"mean": m, "ci95": [m, m], "n": int(v.size), "sd": 0.0}
    half = float(stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size))
    return {"mean": m, "ci95": [m - half, m + half], "n": int(v.size), "sd": float(v.std(ddof=1))}

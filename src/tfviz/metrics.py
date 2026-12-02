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
    statistic: Callable[[dict[str, float]], float],
    B: int = BOOTSTRAP_B,
    seed: int = 0,
    chunk: int = 250,
) -> tuple[float, float, float]:
    """Point estimate and 95% percentile CI of `statistic` under resampling of sequences.

    `sums` maps a name to per-sequence (sum, count) arrays that share the same sequences, so joint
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
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=min(chunk, B - start))  # (chunk, n) counts
        means = (w @ S.T) / (w @ C.T)  # (chunk, n_names) resampled ratio estimates
        vals.extend(statistic({k: m[i] for i, k in enumerate(names)}) for m in means)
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


def t_interval(values) -> dict:
    """Mean and 95% t-interval across runs (seeds); n=1 gives a degenerate interval."""
    v = np.asarray(values, dtype=float)
    m = float(v.mean())
    if v.size < 2:
        return {"mean": m, "ci95": [m, m], "n": int(v.size), "sd": 0.0}
    half = float(stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size))
    return {"mean": m, "ci95": [m - half, m + half], "n": int(v.size), "sd": float(v.std(ddof=1))}

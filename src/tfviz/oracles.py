"""Exact reference predictors (uniform, bigram, Bayes-optimal, 1-token induction) and evaluation masks.

Global context
--------------
The headline metric of the project is the *in-context gain fraction*

    G = (L_E[bigram] - L_E[model]) / (L_E[bigram] - L_E[Bayes]),

the share of the achievable loss reduction on mask E (positions where in-context copying pays)
that a model realises. It needs two exact references:

* the **bigram oracle** P(x_{t+1} | x_t) from the grammar, which is the best context-free predictor;
* the **Bayes-optimal predictor** for the generative process in data.py, which knows that each
  sentence after the first is, with probability rho, a copy of a uniformly chosen earlier sentence.

Bayes closed form (derived in docs/model-math.md, checked against brute force in tests):
let s_1..s_K be the completed sentences before position t, and u = (u_1..u_L) the current partial
sentence (L = 0 right after "." or BOS). Then, with prior P(fresh) = 1 - rho [K>=1], P(copy j) = rho/K,

    w_fresh  ∝ (1 - rho [K>=1]) * prod_m P_g(u_m | u_{m-1})     (u_0 = ".")
    w_j      ∝ (rho / K) * 1[s_j[:L] == u]
    p*(w)    =  w_fresh * P_g(w | x_t)  +  sum_j w_j * 1[s_j[L] == w]
    pi_t     =  1 - w_fresh            (posterior belief that the current sentence is a copy)

This is exact because the copy source is chosen among the *realised* earlier sentences, so the hidden
decisions of earlier sentences never need to be summed out; duplicates are handled because hypotheses
are indexed by position j, not by content; truncation only removes future tokens.

Masks are computed from the visible prefix only (pi_t, the bigram entropy H_t and the number of
completed sentences K_t), so by Gibbs' inequality no predictor can beat Bayes on them in expectation,
and over-copying is penalised on mask F.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from tfviz import grammar as g

# Mask thresholds (preregistered; see reports/preregistration.yaml).
PI_HIGH: float = 0.9  # E: posterior copy belief at least this high
PI_LOW: float = 0.1  # F: posterior copy belief at most this low


def uniform_nll() -> float:
    """Loss of the uniform predictor over the 25 possible targets (BOS is never a target): ln 25."""
    return float(np.log(len(g.VOCAB) - 1))


def bigram_probs(tokens: np.ndarray) -> np.ndarray:
    """Bigram oracle: probs[b, t] = P_g(. | tokens[b, t]) for t = 0..T-2, shape (B, T-1, V)."""
    return g.bigram_matrix()[tokens[:, :-1]]


def token_nll(probs: np.ndarray, tokens: np.ndarray) -> np.ndarray:
    """Per-position negative log-likelihood of the actual next tokens, shape (B, T-1).

    probs[b, t] is the predicted distribution for tokens[b, t+1].
    """
    B, Tm1, _ = probs.shape
    p = probs[np.arange(B)[:, None], np.arange(Tm1)[None, :], tokens[:, 1 : Tm1 + 1]]
    with np.errstate(divide="ignore"):  # log(0) = -inf is a real (infinitely bad) prediction
        return -np.log(p)


def _bayes_one(seq: np.ndarray, p_rep: float, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form Bayes predictor for a single sequence (see module docstring for the formula)."""
    T, V = len(seq), P.shape[0]
    probs = np.zeros((T - 1, V))
    pis = np.zeros(T - 1)
    sentences: list[list[int]] = []  # completed sentences s_1..s_K (each ends with ".")
    partial: list[int] = []  # current partial sentence u
    lik_fresh = 1.0  # prod of bigram transitions of u under the "fresh" hypothesis
    matching: list[int] = []  # indices j whose prefix s_j[:L] equals u
    for t in range(T - 1):
        x = int(seq[t])
        if x == g.BOS:  # sequence start behaves like a sentence boundary
            partial, lik_fresh, matching = [], 1.0, []
        elif x == g.END:  # sentence completed: store it, start a new partial sentence
            sentences.append(partial + [x])
            partial, lik_fresh = [], 1.0
            matching = list(range(len(sentences)))  # every earlier sentence matches the empty prefix
        else:  # extend the partial sentence and update both hypotheses' likelihoods
            prev = partial[-1] if partial else g.END
            lik_fresh *= P[prev, x]
            L = len(partial)
            matching = [j for j in matching if len(sentences[j]) > L and sentences[j][L] == x]
            partial.append(x)
        K = len(sentences)
        w_fresh = (1.0 - p_rep * (K >= 1)) * lik_fresh  # unnormalised fresh weight
        w_copy = (p_rep / K) if K else 0.0  # unnormalised weight of each matching copy hypothesis
        Z = w_fresh + w_copy * len(matching)
        p = np.zeros(V)
        if Z > 0:
            p += (w_fresh / Z) * P[x]  # fresh: continue with the grammar
            L = len(partial)
            for j in matching:  # copy j: the next token is s_j[L] with certainty
                p[sentences[j][L]] += w_copy / Z
            pis[t] = 1.0 - w_fresh / Z
        else:  # only reachable on ungrammatical OOD inputs: fall back to the bigram row
            p = P[x].copy()
        probs[t] = p
    return probs, pis


def bayes_probs(tokens: np.ndarray, p_rep: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Bayes-optimal next-token distributions and copy beliefs for a batch.

    Returns (probs (B, T-1, V), pi (B, T-1)). Cost is O(B * T * K) with K <= 6 sentences.
    """
    P = g.bigram_matrix()
    out = [_bayes_one(row, p_rep, P) for row in tokens]
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])


def bayes_bruteforce(seq: np.ndarray, p_rep: float = 0.5) -> np.ndarray:
    """Brute-force Bayes predictor by enumerating every hidden copy/fresh assignment (tests only).

    For each prefix x_{0..t} and candidate next token w, the joint probability of (x_{1..t}, w) is the
    sum over assignments z (z_k = fresh or copy of an earlier sentence k' < k) of the product of
    per-sentence priors and likelihoods. Normalising over w gives P(w | prefix). Exponential cost.
    """
    P = g.bigram_matrix()
    V = len(g.VOCAB)
    out = np.zeros((len(seq) - 1, V))
    for t in range(len(seq) - 1):
        for w in range(V):
            toks = [int(v) for v in seq[1 : t + 1]] + [w]  # x_1..x_t followed by candidate w
            if w == g.BOS:
                continue  # BOS never occurs after position 0
            # Split into sentences at "."; the last piece may be partial (no trailing ".").
            sents, cur = [], []
            for v in toks:
                cur.append(v)
                if v == g.END:
                    sents.append(cur)
                    cur = []
            if cur:
                sents.append(cur)
            total = 0.0
            for z in product(*[range(k + 1) for k in range(len(sents))]):  # z_k = 0 fresh, j+1 copy j
                prob = 1.0
                for k, (zk, s) in enumerate(zip(z, sents)):
                    if zk == 0:  # fresh: prior times grammar likelihood of the (possibly partial) sentence
                        prob *= 1.0 - p_rep * (k >= 1)
                        prev = g.END
                        for v in s:
                            prob *= P[prev, v]
                            prev = v
                    else:  # copy of sentence zk-1: prior rho/k times an exact-match indicator
                        src = sents[zk - 1]
                        prob *= (p_rep / k) * float(src[: len(s)] == s and len(src) >= len(s))
                    if prob == 0.0:
                        break
                total += prob
            out[t, w] = total
        out[t] /= out[t].sum()
    return out


def ih_copy_distribution(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Copy part of the 1-token induction oracle: Unif{x_{s+1} : x_s = x_t, s < t}.

    Returns (copy (B, T-1, V), has_match (B, T-1)). Vectorised: for every pair s < t with equal tokens,
    one count is added to copy[b, t, x_{s+1}]; rows are then normalised. (s + 1 <= t always holds.)
    """
    B, T = tokens.shape
    V = len(g.VOCAB)
    x = tokens[:, :-1]  # x_t for prediction positions t = 0..T-2
    t_idx, s_idx = np.tril_indices(T - 1, k=-1)  # rows are t, columns s < t (strictly lower triangle)
    same = x[:, s_idx] == x[:, t_idx]  # (B, n_pairs) earlier occurrence of the current token
    b, k = np.nonzero(same)
    copy = np.zeros((B, T - 1, V))
    np.add.at(copy, (b, t_idx[k], tokens[b, s_idx[k] + 1]), 1.0)  # count followers x_{s+1}
    n = copy.sum(-1, keepdims=True)
    has_match = n[..., 0] > 0
    copy = np.divide(copy, n, out=np.zeros_like(copy), where=n > 0)
    return copy, has_match


def ih_probs(tokens: np.ndarray, lam_by_class: np.ndarray) -> np.ndarray:
    """1-token induction oracle: mix the bigram row with copying "what followed earlier copies of x_t".

        p_t = lambda_c * Unif{x_{s+1} : x_s = x_t, s < t}  +  (1 - lambda_c) * P_g(. | x_t),  c = class(x_t)

    (bigram only if x_t never occurred before). It approximates what one induction head plus bigram
    statistics can achieve and gives the reference value G_IH used in hypothesis H2.
    """
    bigram = bigram_probs(tokens)
    copy, has_match = ih_copy_distribution(tokens)
    lam = np.asarray(lam_by_class)[np.asarray(g.TOKEN_CLASS)[tokens[:, :-1]]]  # lambda for class(x_t)
    lam = np.where(has_match, lam, 0.0)[..., None]  # no earlier occurrence -> pure bigram
    return lam * copy + (1 - lam) * bigram


def fit_ih_lambda(tokens: np.ndarray, grid: np.ndarray | None = None) -> np.ndarray:
    """Fit lambda per current-token class by grid search on the given (validation) tokens.

    Only the probability of the actual next token matters for the loss, so the search works on
    scalars: p(lambda) = lambda * copy_actual + (1 - lambda) * bigram_actual, vectorised over the grid.
    """
    grid = np.linspace(0.0, 0.99, 100) if grid is None else np.asarray(grid)
    bigram, (copy, has_match) = bigram_probs(tokens), ih_copy_distribution(tokens)
    B, Tm1, _ = bigram.shape
    bi, ti = np.arange(B)[:, None], np.arange(Tm1)[None, :]
    nxt = tokens[:, 1:]
    pb, pc = bigram[bi, ti, nxt], copy[bi, ti, nxt]  # probabilities of the actual next token
    cls = np.asarray(g.TOKEN_CLASS)[tokens[:, :-1]]
    lam = np.zeros(len(g.CLASSES))
    for c in range(len(g.CLASSES)):
        sel = (cls == c) & has_match  # lambda only matters where a match exists
        if not sel.any():
            continue
        p = grid[:, None] * pc[sel][None, :] + (1 - grid[:, None]) * pb[sel][None, :]
        with np.errstate(divide="ignore"):
            lam[c] = grid[np.argmin((-np.log(p)).mean(axis=1))]
    return lam


def masks(tokens: np.ndarray, pi: np.ndarray) -> dict[str, np.ndarray]:
    """Prefix-measurable evaluation masks over prediction positions t = 0..T-2, each (B, T-1) bool.

    E  (primary): pi_t >= 0.9 and H_t > 0       -> in-context copying should pay
    F           : K_t >= 1, pi_t <= 0.1, H_t > 0 -> copying would be a false positive
    S1          : K_t == 0 and H_t > 0          -> first sentence, grammar only
    A           : every position
    """
    x = tokens[:, :-1]
    H = g.bigram_entropy()[x]  # entropy of the grammar's next-token distribution at x_t
    K = np.cumsum(x == g.END, axis=1)  # number of completed sentences up to and including x_t
    nondet = H > 0
    return {
        "E": (pi >= PI_HIGH) & nondet,
        "F": (K >= 1) & (pi <= PI_LOW) & nondet,
        "S1": (K == 0) & nondet,
        "A": np.ones_like(nondet, dtype=bool),
    }


def gain_fraction(l_bigram: float, l_bayes: float, l_model: float) -> float:
    """G = (L_bigram - L_model) / (L_bigram - L_Bayes): share of the achievable in-context gain realised."""
    return (l_bigram - l_model) / (l_bigram - l_bayes)

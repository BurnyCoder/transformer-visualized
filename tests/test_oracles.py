"""Tests for the reference predictors and evaluation masks (src/tfviz/oracles.py).

Global context: the primary metric G compares a model's loss on mask E against two exact
references, the bigram oracle and the Bayes-optimal predictor for the generative process. If the
closed-form Bayes predictor were wrong, every headline number would be wrong, so it is checked
three ways: against brute-force enumeration of hidden copy decisions, against Monte Carlo
frequencies of the actual sampler, and against Gibbs' inequality (it must have the lowest loss).
"""

import numpy as np
import pytest

from tfviz import data as d
from tfviz import grammar as g
from tfviz import oracles as o


@pytest.fixture(scope="module")
def sample():
    return d.sample_sequences(np.random.default_rng(10), n=3000, n_ctx=24, p_rep=0.5)


def test_bigram_probs_shape_and_rows(sample):
    p = o.bigram_probs(sample.tokens)
    assert p.shape == (3000, 23, 26)
    np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-12)


def test_bayes_rows_are_distributions_and_cover_data(sample):
    p, pi = o.bayes_probs(sample.tokens, p_rep=0.5)
    np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-12)
    assert pi.shape == (3000, 23) and (pi >= 0).all() and (pi <= 1).all()
    # The oracle must give positive probability to every token the process actually produced.
    nll = o.token_nll(p, sample.tokens)
    assert np.isfinite(nll).all()


@pytest.mark.parametrize("seed", range(25))
def test_bayes_closed_form_matches_bruteforce(seed):
    # Short contexts keep the enumeration small (<= 4 sentences -> <= 24 assignments).
    b = d.sample_sequences(np.random.default_rng(100 + seed), n=1, n_ctx=16, p_rep=0.5)
    closed, _ = o.bayes_probs(b.tokens, p_rep=0.5)
    brute = o.bayes_bruteforce(b.tokens[0], p_rep=0.5)
    np.testing.assert_allclose(closed[0], brute, atol=1e-10)


def test_bayes_handles_duplicate_earlier_sentences():
    # Two identical earlier sentences: copy hypotheses are indexed by position, so they add up.
    s = "the cat sat ."
    toks = np.array([[g.BOS] + g.encode(f"{s} {s} the cat sat")])
    closed, pi = o.bayes_probs(toks, p_rep=0.5)
    brute = o.bayes_bruteforce(toks[0], p_rep=0.5)
    np.testing.assert_allclose(closed[0], brute, atol=1e-12)
    # The last prediction is made at "cat" (sentence 3 reads "the cat"): with two matching earlier
    # copies (prior 0.25 each) vs fresh (0.5 * P(the|.) * P(cat|the) = 0.03), pi = 0.5/0.53 and
    # P(sat) = pi + (1 - pi)/4 ~= 0.957.
    assert pi[0, -1] == pytest.approx(0.5 / 0.53)
    assert closed[0, -1, g.VOCAB.index("sat")] == pytest.approx(0.5 / 0.53 + (0.03 / 0.53) / 4)


def test_bayes_monte_carlo_agrees_with_sampler():
    # Event: sentence 1 starts with the same word as sentence 0; predict whether its second word
    # repeats sentence 0's second word. Oracle average probability must match the empirical rate.
    b = d.sample_sequences(np.random.default_rng(11), n=60_000, n_ctx=24, p_rep=0.5)
    p, _ = o.bayes_probs(b.tokens, p_rep=0.5)
    first_len = (b.sent_idx == 0).sum(1)
    t = first_len + 1  # index of sentence 1's first token
    rows = np.arange(len(b))
    same_start = b.tokens[rows, t] == b.tokens[:, 1]
    target = b.tokens[:, 2]  # sentence 0's second word
    pred = p[rows, t, target][same_start]
    emp = (b.tokens[rows, t + 1] == target)[same_start]
    se = np.sqrt(emp.mean() * (1 - emp.mean()) / emp.size)
    assert abs(pred.mean() - emp.mean()) < 4 * se


def test_gibbs_ordering(sample):
    # In expectation no predictor beats Bayes; bigram ignores context and should be worse.
    pb, pi = o.bayes_probs(sample.tokens, p_rep=0.5)
    lb = o.token_nll(pb, sample.tokens).mean()
    lg = o.token_nll(o.bigram_probs(sample.tokens), sample.tokens).mean()
    lam = o.fit_ih_lambda(sample.tokens)
    li = o.token_nll(o.ih_probs(sample.tokens, lam), sample.tokens).mean()
    assert lb < li < lg


def _ih_reference(seq, lam_by_class):
    """Straightforward loop implementation of the IH oracle (only looks at s < t)."""
    P = g.bigram_matrix()
    out = P[seq[:-1]].copy()
    for t in range(1, len(seq) - 1):
        followers = [seq[s + 1] for s in range(t) if seq[s] == seq[t]]
        if followers:
            copy = np.bincount(followers, minlength=len(g.VOCAB)) / len(followers)
            lam = lam_by_class[g.TOKEN_CLASS[seq[t]]]
            out[t] = lam * copy + (1 - lam) * P[seq[t]]
    return out


def test_ih_oracle_matches_loop_reference(sample):
    lam = np.linspace(0.1, 0.9, len(g.CLASSES))
    fast = o.ih_probs(sample.tokens[:200], lam)
    for b in range(200):
        np.testing.assert_allclose(fast[b], _ih_reference(sample.tokens[b], lam), atol=1e-12)


def test_ih_oracle_cannot_beat_bayes_on_first_sentence(sample):
    # On S1 (no completed sentence yet) no word can repeat, so IH must equal bigram exactly.
    pb, pi = o.bayes_probs(sample.tokens, p_rep=0.5)
    m = o.masks(sample.tokens, pi)
    lam = o.fit_ih_lambda(sample.tokens)
    li = o.token_nll(o.ih_probs(sample.tokens, lam), sample.tokens)
    lg = o.token_nll(o.bigram_probs(sample.tokens), sample.tokens)
    np.testing.assert_allclose(li[m["S1"]], lg[m["S1"]])


def test_ih_oracle_without_matches_is_bigram():
    toks = np.array([[g.BOS] + g.encode("the cat sat on my rug . a big dog ran under your box .")[:23]])
    lam = np.full(len(g.CLASSES), 0.8)
    pi = o.ih_probs(toks, lam)
    pb = o.bigram_probs(toks)
    # Position 1 ("the" -> next): no earlier "the", so IH == bigram.
    np.testing.assert_allclose(pi[0, 1], pb[0, 1])


def test_masks_are_prefix_measurable_and_disjoint(sample):
    _, pi = o.bayes_probs(sample.tokens, p_rep=0.5)
    m = o.masks(sample.tokens, pi)
    assert set(m) == {"E", "F", "S1", "A"}
    assert not (m["E"] & m["F"]).any()
    assert not (m["E"] & m["S1"]).any()
    assert m["A"].all()
    # Masks must be identical when the future (tokens after t) is altered.
    altered = sample.tokens.copy()
    altered[:, 20:] = g.END
    _, pi2 = o.bayes_probs(altered, p_rep=0.5)
    m2 = o.masks(altered, pi2)
    for k in ("E", "F", "S1"):
        np.testing.assert_array_equal(m[k][:, :19], m2[k][:, :19])


def test_mask_E_selects_copy_positions(sample):
    _, pi = o.bayes_probs(sample.tokens, p_rep=0.5)
    m = o.masks(sample.tokens, pi)
    # E positions predict the next token inside a copied sentence almost always (latent check).
    nxt_copy = sample.is_copy[:, 1:]
    assert nxt_copy[m["E"]].mean() > 0.95
    # About 4 E-positions per sequence (plan's Monte Carlo estimate ~4.2).
    assert 3.0 < m["E"].sum(1).mean() < 5.5


def test_gain_fraction():
    assert o.gain_fraction(1.3, 0.1, 0.7) == pytest.approx(0.5)

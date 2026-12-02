"""Tests for circuit analyses, head scores and ablations (circuits.py, metrics.py, ablations.py).

Global context: the Circuits tab and the paper report QK/OV circuits, copying scores, composition
scores and path-expansion terms. These identities must hold exactly for a bias-free, LayerNorm-free
model (Elhage et al. 2021), so they are tested on a random float64 model and on the hand-crafted one.
"""

import numpy as np
import pytest
import torch

from tfviz import ablations as ab
from tfviz import circuits as ci
from tfviz import data as d
from tfviz import grammar as g
from tfviz import handcrafted as hc
from tfviz import metrics as mt
from tfviz import oracles as o
from tfviz.config import ArchCfg
from tfviz.model import build_model


@pytest.fixture(scope="module")
def rand_model():
    m = build_model(ArchCfg(), seed=3, device="cpu")
    return m.to(torch.float64)


@pytest.fixture(scope="module")
def hand_model():
    return hc.build_handcrafted_model(hc.Knobs(), device="cpu").to(torch.float64)


@pytest.fixture(scope="module")
def toks():
    return d.sample_sequences(np.random.default_rng(5), n=300, n_ctx=24, p_rep=0.5).tokens


def test_path_expansion_sums_to_logits(rand_model, toks):
    x = torch.as_tensor(toks[:20])
    logits, cache = rand_model.run_with_cache(x)
    terms = ci.path_expansion(rand_model, cache)
    assert len(terms) == 36  # (1 + 2 heads) x (1 + MLP) x (1 + 2 heads) x (1 + MLP)
    total = sum(terms.values())
    torch.testing.assert_close(total, logits, atol=1e-9, rtol=1e-9)


def test_layer0_qk_four_way_decomposition(rand_model, toks):
    x = torch.as_tensor(toks[:5])
    _, cache = rand_model.run_with_cache(x)
    W = ci.weights_np(rand_model)
    parts = ci.qk_layer0_parts(W, head=1)
    T = x.shape[1]
    pos = np.arange(T)
    for b in range(5):
        tk = toks[b]
        rec = (parts["tok_tok"][np.ix_(tk, tk)] + parts["tok_pos"][tk][:, pos] + parts["pos_tok"][pos][:, tk]
               + parts["pos_pos"][np.ix_(pos, pos)])
        scores = cache["blocks.0.attn.hook_attn_scores"][b, 1].numpy()
        causal = np.tril(np.ones((T, T), dtype=bool))
        np.testing.assert_allclose(rec[causal], scores[causal], atol=1e-9)


def test_composition_scores_match_transformer_lens(rand_model):
    W = ci.weights_np(rand_model)
    ours = ci.composition_scores(W)
    for mode in "QKV":
        tl = rand_model.all_composition_scores(mode)[0, :, 1, :].detach().numpy()  # layer 0 -> layer 1
        np.testing.assert_allclose(ours[mode], tl, atol=1e-9)  # random heads: never zero


def test_ov_eigenvalue_identity(rand_model):
    W = ci.weights_np(rand_model)
    full = ci.ov_full(W, 1, 0)[1:, 1:]  # exclude BOS rows/cols
    big = np.linalg.eigvals(full)
    small = ci.ov_eigenvalues(W, 1, 0)
    big = big[np.abs(big) > 1e-9 * np.abs(big).max()]
    np.testing.assert_allclose(np.sort_complex(big), np.sort_complex(small), atol=1e-8)


def test_copying_score_bounds_and_identity():
    assert ci.copying_score(np.array([1.0, 2.0, 3.0])) == pytest.approx(1.0)
    assert ci.copying_score(np.array([-1.0, -2.0])) == pytest.approx(-1.0)
    assert ci.copying_score(np.zeros(3)) is None


def test_handcrafted_scores(hand_model, toks):
    _, cache = hand_model.run_with_cache(torch.as_tensor(toks))
    pats = [cache[f"blocks.{l}.attn.hook_pattern"].numpy() for l in range(2)]
    prev = mt.prev_token_score(pats[0])
    assert prev[0] > 0.95 and prev[1] < 0.1
    _, pi = o.bayes_probs(toks, 0.5)
    E = o.masks(toks, pi)["E"]
    is_gram = mt.induction_score_gram(pats[1], toks, E)
    assert is_gram[0] > 0.8 and is_gram[1] < 0.05
    W = ci.weights_np(hand_model)
    comp = ci.composition_scores(W)
    assert np.nanargmax(comp["K"]) == 0  # L0H0 -> L1H0 is the strongest K-composition pair (zero heads are NaN)
    assert ci.copying_score(ci.ov_eigenvalues(W, 1, 0)) > 0.9  # the induction head copies
    assert ci.copying_score(ci.ov_eigenvalues(W, 0, 0)) is None  # prev-token head is not read by W_U


def test_handcrafted_induction_score_on_random_repeats(hand_model):
    b = d.make_repeated_random(np.random.default_rng(1), n=100, n_ctx=24, span=11)
    _, cache = hand_model.run_with_cache(torch.as_tensor(b.tokens))
    s = mt.induction_score_rand(cache["blocks.1.attn.hook_pattern"].numpy(), span=11)
    assert s[0] > 0.8


def test_ablations_and_kwire_cut(hand_model, toks):
    x = torch.as_tensor(toks)
    _, pi = o.bayes_probs(toks, 0.5)
    E = o.masks(toks, pi)["E"]
    base = ab.logprobs_with_interventions(hand_model, x)
    zero_ind = ab.logprobs_with_interventions(hand_model, x, ablate=[("head", 1, 0)], mode="zero")
    nll = lambda lp: o.token_nll(np.exp(lp.numpy()), toks)[E].mean()
    assert nll(zero_ind) > nll(base) + 0.8  # removing the induction head destroys in-context gain
    means = ab.mean_activations(hand_model, x)
    mean_ind = ab.logprobs_with_interventions(hand_model, x, ablate=[("head", 1, 0)], mode="mean", means=means)
    assert nll(mean_ind) > nll(base) + 0.5
    # Cutting the K-composition wire removes L1H0's induction attention.
    pat_cut = ab.patterns_with_kwire_cut(hand_model, x, l0_head=0, l1_head=0)
    is_cut = mt.induction_score_gram(pat_cut, toks, E)[0]
    _, cache = hand_model.run_with_cache(x)
    is_base = mt.induction_score_gram(cache["blocks.1.attn.hook_pattern"].numpy(), toks, E)[0]
    assert is_cut < 0.2 * is_base


def test_input_cuts_distinguish_k_from_q_composition(hand_model, toks):
    # The hand-crafted induction head composes through its KEYS only: cutting all layer-0 writes from its key input
    # removes induction attention, cutting them from its query input changes nothing.
    x = torch.as_tensor(toks)
    _, pi = o.bayes_probs(toks, 0.5)
    E = o.masks(toks, pi)["E"]
    _, cache = hand_model.run_with_cache(x)
    base = mt.induction_score_gram(cache["blocks.1.attn.hook_pattern"].numpy(), toks, E)[0]
    k_cut = mt.induction_score_gram(ab.patterns_with_input_cut(hand_model, x, 0, "k", ("L0H0", "L0H1", "MLP0")), toks, E)[0]
    q_cut = mt.induction_score_gram(ab.patterns_with_input_cut(hand_model, x, 0, "q", ("L0H0", "L0H1", "MLP0")), toks, E)[0]
    assert k_cut < 0.2 * base
    assert abs(q_cut - base) < 0.05 * base

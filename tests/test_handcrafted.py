"""Tests for the hand-crafted transformer (src/tfviz/handcrafted.py).

Global context: the hand-crafted model is the "designed" counterpart of the trained model, with the
same shapes but every weight set by hand so each residual subspace and head has one named job
(plan section 3). These tests check that the construction really implements its intended circuit:
a previous-token head, an induction head with a BOS attention sink, and a grammar-lookup MLP.
"""

import numpy as np
import pytest
import torch

from tfviz import data as d
from tfviz import grammar as g
from tfviz import handcrafted as hc
from tfviz import oracles as o
from tfviz.model import logprobs


@pytest.fixture(scope="module")
def model():
    return hc.build_handcrafted_model(hc.Knobs(), device="cpu")


@pytest.fixture(scope="module")
def batch():
    return d.sample_sequences(np.random.default_rng(7), n=2000, n_ctx=24, p_rep=0.5)


def test_barcodes_are_even_parity_and_unique():
    B = hc.barcodes()
    assert B.shape == (26, 6)
    assert np.all(B[g.BOS] == 0)  # BOS has the zero code, so copying it writes nothing
    words = B[1:]
    assert set(np.unique(words).tolist()) == {-1.0, 1.0}
    assert np.all((words < 0).sum(1) % 2 == 0)  # even number of -1s
    assert len({tuple(r) for r in words}) == 25
    # Dot products between distinct words are only +-2 or -6 (never 6).
    dots = words @ words.T
    off = dots[~np.eye(25, dtype=bool)]
    assert set(np.unique(off).tolist()) <= {-6.0, -2.0, 2.0}


def test_previous_token_head_attention(model, batch):
    _, cache = model.run_with_cache(torch.as_tensor(batch.tokens[:64]))
    pat = cache["blocks.0.attn.hook_pattern"][:, 0]  # L0H0 [batch, q, k]
    prev = torch.diagonal(pat, offset=-1, dim1=-2, dim2=-1)  # attention from t to t-1
    assert prev.min().item() >= 0.95


def test_resting_heads_attend_to_bos(model, batch):
    _, cache = model.run_with_cache(torch.as_tensor(batch.tokens[:64]))
    for layer in (0, 1):
        pat = cache[f"blocks.{layer}.attn.hook_pattern"][:, 1]  # H1 of each layer
        assert pat[:, :, 0].min().item() >= 0.99


def test_induction_head_unique_match_and_sink(model):
    toks = torch.as_tensor([[g.BOS] + g.encode("the cat sat on my rug . a big dog ran . the cat sat")])
    _, cache = model.run_with_cache(toks)
    pat = cache["blocks.1.attn.hook_pattern"][0, 0]  # L1H0 [q, k]
    seq = toks[0].tolist()
    # Second "the" (position 13) should attend to the token after the first "the" ("cat", position 2).
    q = 13
    assert seq[q] == g.VOCAB.index("the") and seq[2] == g.VOCAB.index("cat")
    assert pat[q, 2].item() >= 0.9
    # The first "a" (position 8) has no earlier match: most attention goes to the BOS sink.
    assert pat[8, 0].item() >= 0.8


def test_first_sentence_matches_bigram(model, batch):
    lp = logprobs(model, batch.tokens).numpy()
    p_bayes, pi = o.bayes_probs(batch.tokens, 0.5)
    m = o.masks(batch.tokens, pi)
    nll_model = o.token_nll(np.exp(lp), batch.tokens)
    nll_bigram = o.token_nll(o.bigram_probs(batch.tokens), batch.tokens)
    assert abs(nll_model[m["S1"]].mean() - nll_bigram[m["S1"]].mean()) < 0.05


def test_in_context_gain_is_substantial(model, batch):
    lp = logprobs(model, batch.tokens).numpy()
    p_bayes, pi = o.bayes_probs(batch.tokens, 0.5)
    m = o.masks(batch.tokens, pi)["E"]
    nll = o.token_nll(np.exp(lp), batch.tokens)
    G = o.gain_fraction(o.token_nll(o.bigram_probs(batch.tokens), batch.tokens)[m].mean(),
                        o.token_nll(p_bayes, batch.tokens)[m].mean(), nll[m].mean())
    # With default (untuned) dials the copy circuit should already recover most of the gain.
    assert G > 0.6


def test_biases_are_zero(model):
    for n, p in model.named_parameters():
        if n.split(".")[-1].startswith("b_"):
            assert float(p.abs().max()) == 0.0

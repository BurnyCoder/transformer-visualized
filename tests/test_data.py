"""Tests for the sequence generator (src/tfviz/data.py).

Global context: training, validation and test sequences all come from `sample_sequences`.
These tests check the generative process the Bayes oracle assumes (fresh sentences from the
grammar, exact copies of earlier sentences with probability p_rep, truncation at n_ctx), the
latent labels used by analyses and the UI, determinism of seeded splits, and the OOD sets.
"""

import numpy as np
import pytest

from tfviz import data as d
from tfviz import grammar as g


@pytest.fixture(scope="module")
def batch():
    # A large batch so frequency checks are tight; seeded so the test is deterministic.
    return d.sample_sequences(np.random.default_rng(0), n=20_000, n_ctx=24, p_rep=0.5)


def test_shapes_and_bos(batch):
    assert batch.tokens.shape == (20_000, 24)
    assert np.all(batch.tokens[:, 0] == g.BOS)
    # No padding (-1) survives and every id is a real token.
    assert batch.tokens.min() >= 0 and batch.tokens.max() < len(g.VOCAB)
    # BOS appears only at position 0.
    assert not np.any(batch.tokens[:, 1:] == g.BOS)


def test_every_transition_is_grammatical(batch):
    # Fresh and copied sentences are both grammatical, and "." -> DET_S is always allowed,
    # so every adjacent pair must have positive bigram probability.
    P = g.bigram_matrix()
    probs = P[batch.tokens[:, :-1], batch.tokens[:, 1:]]
    assert np.all(probs > 0)


def test_copies_match_their_source(batch):
    # Each token flagged as a copy equals the token at the same in-sentence position of its source.
    b, t = np.nonzero(batch.is_copy)
    for bi, ti in zip(b[:5000], t[:5000]):  # subset keeps the Python loop fast
        src = batch.copy_src[bi, ti]
        j = batch.pos_in_sent[bi, ti]
        src_positions = np.flatnonzero(batch.sent_idx[bi] == src)
        assert batch.tokens[bi, src_positions[j]] == batch.tokens[bi, ti]
        assert src < batch.sent_idx[bi, ti]  # sources are always earlier sentences


def test_copy_rate_matches_p_rep(batch):
    # Among sentences after the first (counted at their first token), the copy fraction is ~p_rep.
    starts = (batch.pos_in_sent == 0) & (batch.sent_idx >= 1)
    rate = batch.is_copy[starts].mean()
    assert rate == pytest.approx(0.5, abs=0.01)


def test_first_sentence_lengths_follow_grammar(batch):
    # The first sentence is always fresh; its length distribution must match the grammar:
    # 4 (0.24), 5 (0.16), 7 (0.36), 8 (0.24).
    first_len = (batch.sent_idx == 0).sum(axis=1)
    for L, p in [(4, 0.24), (5, 0.16), (7, 0.36), (8, 0.24)]:
        assert (first_len == L).mean() == pytest.approx(p, abs=0.012)


def test_p_rep_zero_has_no_copies():
    b = d.sample_sequences(np.random.default_rng(1), n=2000, n_ctx=24, p_rep=0.0)
    assert not b.is_copy.any()


def test_seeded_splits_are_deterministic_and_distinct():
    a = d.make_split("val", n=500)
    a2 = d.make_split("val", n=500)
    t = d.make_split("test", n=500)
    assert d.tokens_hash(a.tokens) == d.tokens_hash(a2.tokens)
    assert d.tokens_hash(a.tokens) != d.tokens_hash(t.tokens)


def test_train_streams_differ_by_seed():
    s0 = d.train_rng(0)
    s1 = d.train_rng(1)
    x0 = d.sample_sequences(s0, n=8, n_ctx=24, p_rep=0.5).tokens
    x1 = d.sample_sequences(s1, n=8, n_ctx=24, p_rep=0.5).tokens
    assert not np.array_equal(x0, x1)


def test_repeated_random_ood():
    b = d.make_repeated_random(np.random.default_rng(2), n=100, n_ctx=24, span=11)
    assert np.all(b.tokens[:, 0] == g.BOS)
    # Second copy equals the first; no "." or BOS inside the random span.
    np.testing.assert_array_equal(b.tokens[:, 1:12], b.tokens[:, 12:23])
    assert not np.isin(b.tokens[:, 1:], [g.BOS, g.END]).any()
    # Words inside a span are distinct, so each second-copy token has exactly one induction target.
    assert all(len(set(row[1:12].tolist())) == 11 for row in b.tokens)
    assert b.is_copy[:, 12:].all() and not b.is_copy[:, :12].any()


def test_shuffled_copies_ood():
    b = d.sample_sequences(np.random.default_rng(3), n=3000, n_ctx=24, p_rep=0.5, shuffle_words=True)
    # Copies still equal their (shuffled) sources.
    bi, ti = np.nonzero(b.is_copy)
    for x, y in zip(bi[:2000], ti[:2000]):
        src_positions = np.flatnonzero(b.sent_idx[x] == b.copy_src[x, y])
        assert b.tokens[x, src_positions[b.pos_in_sent[x, y]]] == b.tokens[x, y]
    # Shuffling makes many transitions ungrammatical (that is the point of this OOD set).
    P = g.bigram_matrix()
    assert (P[b.tokens[:, :-1], b.tokens[:, 1:]] == 0).mean() > 0.2


def test_random_spans_control_data():
    b = d.sample_random_spans(np.random.default_rng(4), n=500, n_ctx=24, p_rep=0.5)
    assert b.tokens.shape == (500, 24) and np.all(b.tokens[:, 0] == g.BOS)
    assert not np.isin(b.tokens[:, 1:], [g.BOS, g.END]).any()  # no grammar markers at all
    bi, ti = np.nonzero(b.is_copy)
    for x, y in zip(bi[:2000], ti[:2000]):  # copies reproduce their source span
        src = np.flatnonzero(b.sent_idx[x] == b.copy_src[x, y])
        assert b.tokens[x, src[b.pos_in_sent[x, y]]] == b.tokens[x, y]
    starts = (b.pos_in_sent == 0) & (b.sent_idx >= 1)
    assert abs(b.is_copy[starts].mean() - 0.5) < 0.05

"""Tests for the toy word grammar (src/tfviz/grammar.py).

Global context: every downstream number (oracle losses, model metrics) assumes the grammar is an
exact first-order Markov chain over words with one grammatical role per class. These tests pin the
vocabulary, the transition structure and the sentence table that the data generator samples from.
"""

import numpy as np
import pytest

from tfviz import grammar as g


def test_vocab_layout():
    # BOS must be id 0 and "." id 1: the data generator, model export and web app rely on it.
    assert g.VOCAB[0] == "<bos>"
    assert g.VOCAB[1] == "."
    # 24 words + "." + BOS = 26 tokens (plan section 2).
    assert len(g.VOCAB) == 26
    # Token strings are unique so the web app can map words to ids unambiguously.
    assert len(set(g.VOCAB)) == len(g.VOCAB)


def test_each_word_has_exactly_one_class():
    # One grammatical role per class is what makes the word-level bigram oracle exact.
    for tok in range(len(g.VOCAB)):
        assert 0 <= g.TOKEN_CLASS[tok] < len(g.CLASSES)
    # The class -> words table is the inverse of TOKEN_CLASS.
    for c, words in enumerate(g.CLASS_TOKENS):
        for w in words:
            assert g.TOKEN_CLASS[w] == c


def test_bigram_rows_are_distributions():
    P = g.bigram_matrix()
    assert P.shape == (26, 26)
    # Each row of P(next | current) sums to one.
    np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-12)
    # BOS is never a target (it only starts sequences).
    assert np.all(P[:, g.BOS] == 0)
    # After BOS or "." the next word is a sentence-initial determiner, uniformly.
    for start in (g.BOS, g.END):
        support = np.flatnonzero(P[start])
        assert set(g.VOCAB[i] for i in support) == {"the", "a"}
        np.testing.assert_allclose(P[start, support], 0.5)


def test_branch_probabilities_match_plan():
    P = g.bigram_matrix()
    the = g.VOCAB.index("the")
    # DET_S -> ADJ 0.4 (3 words) / ANIMAL 0.6 (5 words).
    assert P[the, g.VOCAB.index("big")] == pytest.approx(0.4 / 3)
    assert P[the, g.VOCAB.index("cat")] == pytest.approx(0.6 / 5)
    sat = g.VOCAB.index("sat")
    # VERB -> "." 0.4 / PREP 0.6 (3 words).
    assert P[sat, g.END] == pytest.approx(0.4)
    assert P[sat, g.VOCAB.index("on")] == pytest.approx(0.6 / 3)


def test_sentence_table_is_complete_and_normalised():
    table = g.sentence_table()
    # 40 subject noun phrases x 4 verbs x 31 endings = 4960 distinct sentences.
    assert len(table.lengths) == 4960
    np.testing.assert_allclose(table.probs.sum(), 1.0, atol=1e-12)
    # Sentence lengths (including ".") are 4, 5, 7 or 8 tokens.
    assert set(np.unique(table.lengths).tolist()) == {4, 5, 7, 8}
    # Mean length matches the analytic value from the plan (6.2 tokens).
    assert float((table.lengths * table.probs).sum()) == pytest.approx(6.2)
    # Every sentence ends with "." and contains no other "." or BOS.
    for row, n in zip(table.tokens, table.lengths):
        assert row[n - 1] == g.END
        assert g.END not in row[: n - 1].tolist()
        assert g.BOS not in row[:n].tolist()


def test_sentence_probability_equals_chain_product():
    # A sentence's table probability must equal the product of bigram transitions starting from ".".
    P = g.bigram_matrix()
    table = g.sentence_table()
    for i in [0, 17, 1234, 4959]:
        toks = table.tokens[i, : table.lengths[i]]
        prev, prob = g.END, 1.0
        for t in toks:
            prob *= P[prev, t]
            prev = t
        assert table.probs[i] == pytest.approx(prob)


def test_entropy_helper():
    H = g.bigram_entropy()
    # Deterministic transitions (e.g. ADJ -> ANIMAL is a class transition, but the word is uniform)
    # still have entropy; only PLACE -> "." is fully deterministic.
    assert H[g.VOCAB.index("mat")] == pytest.approx(0.0)
    assert H[g.VOCAB.index("big")] == pytest.approx(np.log(5))

"""Tests of the independent recomputation (src/tfviz/audit_indep.py, audit 4) against independent references.

References: grammar.bigram_matrix (the pipeline's grammar), oracles.bayes_bruteforce (exhaustive enumeration of every
hidden copy/fresh assignment), oracles.masks, and TransformerLens 3.9.0 logits/patterns in float64. Weight-based tests
skip when a run's weights are not present locally (they are published on Hugging Face, not in git).
"""

import numpy as np
import pytest
import torch

from tfviz import audit_indep as ai
from tfviz import data, oracles
from tfviz import grammar as g
from tfviz.paths import RUNS

# One run per architecture variant: standard 2-layer, 1-layer, MLP-only, attention-only, attention-only + shortformer,
# shortformer, wide (d_model 64, d_head 32), d_model 16 and 64, hand-crafted, untrained.
VARIANTS = ["main_s0", "base_1layer_s0", "base_mlponly_s0", "abl_attnonly_s0", "gram_attnonly_sf_s0", "sens_shortformer_s0",
            "gram_wide_s0", "sens_d16_s0", "sens_d64_s0", "handcrafted", "random_s0", "ind_spans_attnonly_sf_s0"]


def test_transcribed_grammar_equals_pipeline_grammar():
    """The table typed from preregistration section 2 gives exactly the pipeline's bigram matrix."""
    np.testing.assert_array_equal(ai.transcribed_bigram(), g.bigram_matrix())


def test_bayes_matches_bruteforce_enumeration():
    """Closed-form posterior predictive equals exhaustive enumeration on short sequences (<= 4 sentences)."""
    rng = np.random.default_rng(0)
    b = data.sample_sequences(rng, 25, n_ctx=16, p_rep=0.5)
    for seq in b.tokens:
        probs, _, zero = ai.bayes_sequence(seq)
        assert not zero.any()
        np.testing.assert_allclose(probs, oracles.bayes_bruteforce(seq), atol=1e-12)


def test_bayes_and_masks_match_pipeline_closed_form():
    """Same predictive, copy belief and masks as the pipeline's oracles on full-length sequences."""
    b = data.sample_sequences(np.random.default_rng(1), 300)
    probs, pi, zero = ai.bayes_batch(b.tokens)
    ref_probs, ref_pi = oracles.bayes_probs(b.tokens)
    assert not zero.any()
    np.testing.assert_allclose(probs, ref_probs, atol=1e-12)
    np.testing.assert_allclose(pi, ref_pi, atol=1e-12)
    mine, ref = ai.masks_from_prefix(b.tokens, pi), oracles.masks(b.tokens, ref_pi)
    for k in ref:
        np.testing.assert_array_equal(mine[k], ref[k])


def test_bayes_without_repeats_is_the_grammar():
    """With rho = 0 there are no copies, so the predictive is the bigram row and pi is 0."""
    b = data.sample_sequences(np.random.default_rng(2), 20, p_rep=0.0)
    probs, pi, _ = ai.bayes_batch(b.tokens, rho=0.0)
    np.testing.assert_allclose(probs, ai.P_GRAM[b.tokens[:, :-1]], atol=1e-15)
    assert (pi == 0).all()


def test_zero_probability_prefix_is_flagged():
    """A prefix that the generative process cannot produce (a shuffled first sentence) is flagged."""
    seq = np.array([g.BOS] + [g.VOCAB.index(w) for w in ["cat", "the", "sat", ".", "the", "cat"]])
    _, _, zero = ai.bayes_sequence(seq)
    assert zero[1:].all()


@pytest.mark.parametrize("rid", VARIANTS)
def test_forward_matches_transformerlens(rid):
    """Logits and attention patterns of the hand-written float64 forward equal TransformerLens' to 1e-8."""
    if not (RUNS / rid / "final.safetensors").exists():
        pytest.skip(f"weights of {rid} not present locally")
    from tfviz.config import ArchCfg
    from tfviz.model import model_from_weights

    W, arch = ai.load_run(rid)
    model = model_from_weights(ArchCfg(**arch), RUNS / rid / "final.safetensors", device="cpu").double()
    tok = data.sample_sequences(np.random.default_rng(3), 64).tokens
    mine = ai.forward(W, arch, tok)
    with torch.no_grad():
        logits, cache = model.run_with_cache(torch.as_tensor(tok))
    assert float((mine["logits"] - logits).abs().max()) <= 1e-8
    for l in range(arch["n_layers"]):
        assert float((mine["patterns"][l] - cache[f"blocks.{l}.attn.hook_pattern"]).abs().max()) <= 1e-8


def test_kcut_of_a_silent_head_changes_nothing():
    """Cutting a layer-0 head whose output is zero (MLP-only model, W_O = 0) leaves every pattern unchanged."""
    rid = "base_mlponly_s0"
    if not (RUNS / rid / "final.safetensors").exists():
        pytest.skip("weights not present locally")
    W, arch = ai.load_run(rid)
    tok = data.sample_sequences(np.random.default_rng(4), 32).tokens
    base, cut = ai.forward(W, arch, tok), ai.forward(W, arch, tok, kcut=(0, 1))
    assert float((base["patterns"][1] - cut["patterns"][1]).abs().max()) <= 1e-13  # same up to matmul rounding


def test_copying_score_of_an_identity_circuit_is_one():
    """A head whose full OV circuit is the identity on non-BOS tokens copies perfectly (score 1)."""
    V, D = len(g.VOCAB), len(g.VOCAB)
    eye = torch.eye(D, dtype=torch.float64)
    W = {"embed.W_E": eye, "unembed.W_U": eye, "blocks.0.attn.W_V": eye[None], "blocks.0.attn.W_O": eye[None]}
    assert abs(ai.copying_score(W, 0, 0) - 1.0) < 1e-12
    W["blocks.0.attn.W_O"] = -eye[None]
    assert abs(ai.copying_score(W, 0, 0) + 1.0) < 1e-12
    assert V == D


def test_fisher_exact_on_the_published_counts():
    """4/5 vs 0/5 gives the two-sided Fisher p-value 0.0476 (= 2 * 5 / 210, hypergeometric tail)."""
    from tfviz.audit4_checks import fisher

    assert abs(fisher(4, 5, 0, 5)["p"] - 10 / 210) < 1e-12
    assert fisher(2, 21, 0, 5)["p"] == 1.0


def test_ambiguous_mask_needs_two_seen_successors():
    """E_amb keeps an E-position only if >= 2 distinct grammatical successors of x_t already occurred."""
    from tfviz.audit4_checks import ambiguous_mask

    w = [g.BOS] + [g.VOCAB.index(x) for x in ["the", "cat", "sat", ".", "the", "dog", "ran", ".", "the", "fox"]]
    tok = np.array([w])
    E = np.ones((1, len(w) - 1), dtype=bool)
    amb = ambiguous_mask(tok, E)
    # after the last "the" (t = 9) both "cat" and "dog" are seen successors -> ambiguous; after the first "the"
    # (t = 1) no animal has been seen yet -> not ambiguous
    assert amb[0, 9] and not amb[0, 1]


def test_run_configs_conform_to_the_plan():
    """Y0: every trained run's config matches its planned family (skips without local results)."""
    from tfviz.audit4_checks import check_y0

    if not (RUNS / "main_s0" / "config.json").exists():
        pytest.skip("no local results")
    res = check_y0()
    assert res["pass"], res["problems"][:5] + res["missing"][:5]

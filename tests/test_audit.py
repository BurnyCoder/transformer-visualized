"""The audit's manual numpy forward pass must reproduce TransformerLens exactly, for every architecture variant.

Global context: audit.py recomputes the decision-relevant numbers through audit_forward.forward instead of TL; this
test is what licenses that substitution. Random-init models are used so the test needs no result files (CI-safe).
"""

import numpy as np
import pytest
import torch

from tfviz import config as c
from tfviz import data
from tfviz.audit_forward import forward, net_from_weights, nll
from tfviz.model import build_model, weight_tensors

VARIANTS = {
    "standard": c.ArchCfg(),
    "shortformer": c.ArchCfg(positional_embedding_type="shortformer"),
    "attn_only": c.ArchCfg(attn_only=True),
    "attn_only_shortformer": c.ArchCfg(attn_only=True, positional_embedding_type="shortformer"),
    "one_layer": c.ArchCfg(n_layers=1),
    "mlp_only": c.ArchCfg(mlp_only=True),
    "wide": c.ArchCfg(d_model=64, d_head=32, d_mlp=128),
}


def _tokens(n: int = 64) -> np.ndarray:
    return data.sample_sequences(np.random.default_rng(0), n).tokens


@pytest.mark.parametrize("name", list(VARIANTS))
def test_manual_forward_matches_transformerlens(name):
    arch = VARIANTS[name]
    model = build_model(arch, seed=3, device="cpu").double()  # float64 TL reference
    with torch.no_grad():  # random init has tiny weights; scale them up so attention is far from uniform
        for p in model.parameters():
            if p.requires_grad and p.ndim > 1:
                p.mul_(4.0)
    tok = _tokens()
    with torch.no_grad():
        ref_logits, cache = model.run_with_cache(torch.as_tensor(tok))
    net = net_from_weights({k: v.double().numpy() for k, v in weight_tensors(model.double()).items()}, arch)
    tr = forward(net, tok)
    np.testing.assert_allclose(tr.logits, ref_logits.double().numpy(), atol=1e-6, rtol=0)
    for l in range(arch.n_layers):
        np.testing.assert_allclose(tr.patterns[l], cache[f"blocks.{l}.attn.hook_pattern"].double().numpy(), atol=1e-9)


def test_kcut_matches_ablations_module():
    """The audit's key-input cut equals ablations.patterns_with_kwire_cut (TL split-QKV hooks)."""
    from tfviz.ablations import patterns_with_kwire_cut

    arch = c.ArchCfg()
    model = build_model(arch, seed=5, device="cpu").double()
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad and p.ndim > 1:
                p.mul_(4.0)
    tok = _tokens(32)
    net = net_from_weights({k: v.double().numpy() for k, v in weight_tensors(model.double()).items()}, arch)
    base = forward(net, tok)
    cut = forward(net, tok, qk_delta={(1, 0, "k"): -base.head_out[0][:, :, 1]})
    ref = patterns_with_kwire_cut(model, torch.as_tensor(tok), l0_head=1, l1_head=0)
    np.testing.assert_allclose(cut.patterns[1][:, 0], ref[:, 0], atol=1e-9)


def test_nll_is_log_softmax():
    logits = np.random.default_rng(1).normal(size=(3, 5, 7))
    tok = np.random.default_rng(2).integers(0, 7, size=(3, 5))
    ref = -torch.log_softmax(torch.as_tensor(logits), -1)[:, :-1].gather(-1, torch.as_tensor(tok[:, 1:, None]))[..., 0]
    np.testing.assert_allclose(nll(logits, tok), ref.numpy(), atol=1e-12)

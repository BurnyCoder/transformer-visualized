"""Build the tiny transformers with TransformerLens and handle weights I/O.

Global context
--------------
All models (trained, hand-crafted, random control, baselines) are TransformerLens
`HookedTransformer`s (pinned 3.9.0, the last release that has this class;
https://github.com/TransformerLensOrg/TransformerLens/blob/v3.9.0/transformer_lens/HookedTransformer.py).
Using TL gives standard hook names (`blocks.{l}.attn.hook_pattern`, ...) that the analyses, the
TypeScript re-implementation in web/ and the explanations share.

Analytical simplifications of Elhage et al. 2021 (https://transformer-circuits.pub/2021/framework/index.html#model-simplifications;
their own trained models used LayerNorm), built into the model here:
* `normalization_type=None`: no LayerNorm anywhere;
* all biases (b_Q, b_K, b_V, b_O, b_in, b_out, b_U) are zero-initialised by TL and frozen here,
  so the model is exactly the bias-free architecture of the paper.

TL uses the row-vector convention: q = x @ W_Q[h] with W_Q of shape [n_heads, d_model, d_head],
so the paper's W_QK = W_Q^T W_K corresponds to TL's `W_Q[h] @ W_K[h].T` (see circuits.py).
"""

from __future__ import annotations

import os

import torch
from safetensors.torch import load_file, save_file
from transformer_lens import HookedTransformer, HookedTransformerConfig

from tfviz.config import ArchCfg


def get_device() -> str:
    """Torch device from TFVIZ_DEVICE ("cuda", "cpu" or "auto" = cuda if available)."""
    want = os.environ.get("TFVIZ_DEVICE", "auto")
    if want == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return want


def make_cfg(arch: ArchCfg, seed: int, device: str | None = None) -> HookedTransformerConfig:
    """Translate our ArchCfg into a HookedTransformerConfig (fields documented in TL 3.9.0's config)."""
    return HookedTransformerConfig(
        n_layers=arch.n_layers,
        d_model=arch.d_model,
        n_ctx=arch.n_ctx,
        d_head=arch.d_head,
        n_heads=arch.n_heads,
        d_mlp=None if arch.attn_only else arch.d_mlp,  # TL asserts d_mlp is set unless attn_only
        d_vocab=arch.d_vocab,
        act_fn="relu" if arch.attn_only else arch.act_fn,
        attn_only=arch.attn_only,
        normalization_type=None,  # no LayerNorm (paper simplification)
        positional_embedding_type=arch.positional_embedding_type,
        default_prepend_bos=False,  # our token tensors already start with BOS (id 0)
        seed=seed,  # TL seeds torch/numpy/random for reproducible initialisation
        init_weights=True,
        device=device or get_device(),
    )


def freeze_biases(model: HookedTransformer) -> None:
    """Zero every bias and stop its gradient (paper simplification: no biases)."""
    for name, p in model.named_parameters():
        if name.split(".")[-1].startswith("b_"):
            with torch.no_grad():
                p.zero_()
            p.requires_grad_(False)


def freeze_attention_outputs(model: HookedTransformer) -> None:
    """MLP-only baseline: set every W_O to zero and freeze it, so attention writes nothing.

    With W_O = 0 the gradients of W_Q, W_K, W_V are also zero, so the model can only use the current
    token and position: it is a position-wise network and cannot copy from context (expected G ~ 0).
    """
    for name, p in model.named_parameters():
        if name.endswith("attn.W_O"):
            with torch.no_grad():
                p.zero_()
            p.requires_grad_(False)


def build_model(arch: ArchCfg, seed: int, device: str | None = None) -> HookedTransformer:
    """Create a randomly initialised model with frozen zero biases (and frozen W_O for mlp_only)."""
    model = HookedTransformer(make_cfg(arch, seed, device))
    freeze_biases(model)
    if arch.mlp_only:
        freeze_attention_outputs(model)
    return model


def weight_tensors(model: HookedTransformer) -> dict[str, torch.Tensor]:
    """All weight matrices (no biases, no buffers like attn.IGNORE = -inf), detached on CPU, float32."""
    return {n: p.detach().float().cpu().contiguous() for n, p in model.named_parameters() if not n.split(".")[-1].startswith("b_")}


def save_weights(model: HookedTransformer, path) -> None:
    """Save weights to .safetensors (biases are omitted: they are identically zero)."""
    assert all(float(p.abs().max()) == 0.0 for n, p in model.named_parameters() if n.split(".")[-1].startswith("b_")), \
        "non-zero bias found; the bias-free assumption is broken"
    save_file(weight_tensors(model), str(path))


def load_weights(model: HookedTransformer, path_or_dict) -> HookedTransformer:
    """Load weights from a .safetensors path or a {name: tensor} dict into an existing model."""
    sd = load_file(str(path_or_dict)) if not isinstance(path_or_dict, dict) else path_or_dict
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, t in sd.items():
            params[name].copy_(t.to(params[name].device, params[name].dtype))
    return model


def model_from_weights(arch: ArchCfg, weights, device: str | None = None) -> HookedTransformer:
    """Build a model of shape `arch` and load the given weights (seed only affects ignored init)."""
    return load_weights(build_model(arch, seed=0, device=device), weights)


@torch.no_grad()
def logprobs(model: HookedTransformer, tokens, batch_size: int = 2048) -> torch.Tensor:
    """Log-probabilities for every prediction position, shape (B, T-1, V), float64 on CPU."""
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(tokens), batch_size):
        x = torch.as_tensor(tokens[i : i + batch_size], device=device)
        out.append(torch.log_softmax(model(x).double(), dim=-1)[:, :-1].cpu())
    return torch.cat(out)

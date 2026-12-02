"""Full evaluation of one model on a held-out split: losses, G, head scores, circuits, ablations, paths.

Global context
--------------
`evaluate_model` produces the per-run `eval.json` from which every table, figure and hypothesis
status is computed (analyze.py, figures.py, numbers.py). Choices that could be tuned to the test set
are made on validation data only: the "induction head" and "previous-token head" analysed by
H3/H4 are selected on the val split (`select_heads`) and then reused unchanged on test.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

from tfviz import ablations as ab
from tfviz import circuits as ci
from tfviz import metrics as mt
from tfviz import oracles

log = logging.getLogger("tfviz.evaluate")


def _nll_from_logprobs(lp: torch.Tensor, tokens: np.ndarray) -> np.ndarray:
    """Per-position nll (B, T-1) from log-probabilities (B, T-1, V)."""
    idx = torch.as_tensor(tokens[:, 1:]).unsqueeze(-1)
    return -lp.gather(-1, idx).squeeze(-1).numpy()


@torch.no_grad()
def _run(model, tokens: np.ndarray):
    """Forward pass with a full activation cache (on the model's device), plus nll."""
    device = next(model.parameters()).device
    x = torch.as_tensor(tokens, device=device)
    logits, cache = model.run_with_cache(x)
    lp = torch.log_softmax(logits.double(), -1)[:, :-1].cpu()
    return x, cache, lp, _nll_from_logprobs(lp, tokens)


def _patterns(cache, n_layers: int) -> list[np.ndarray]:
    return [cache[f"blocks.{l}.attn.hook_pattern"].double().cpu().numpy() for l in range(n_layers)]


def select_heads(model, val_tokens: np.ndarray, val_E: np.ndarray) -> dict:
    """Pick the previous-token head (max prev score in layer 0) and the induction head (max IS_gram in the
    last layer) on validation data. Returned as {"prev": [layer, head], "induction": [layer, head]}."""
    _, cache, _, _ = _run(model, val_tokens)
    pats = _patterns(cache, model.cfg.n_layers)
    prev = mt.prev_token_score(pats[0])
    last = model.cfg.n_layers - 1
    isg = mt.induction_score_gram(pats[last], val_tokens, val_E)
    return {"prev": [0, int(np.argmax(prev))], "induction": [last, int(np.argmax(isg))]}


def _ood_accuracy(model, batch, positions: np.ndarray) -> float:
    """Top-1 accuracy of the model at the given prediction positions (bool mask, (B, T-1))."""
    _, _, lp, _ = _run(model, batch.tokens)
    pred = lp.argmax(-1).numpy()
    return float((pred == batch.tokens[:, 1:])[positions].mean())


def evaluate_model(model, split_tokens: np.ndarray, oracle_arr: dict, heads: dict, ood: dict,
                   B: int = mt.BOOTSTRAP_B, means_tokens: np.ndarray | None = None) -> dict:
    """Evaluate `model` on one split.

    oracle_arr: per-position oracle nll and masks for the same split (pipeline.oracle_arrays)
    heads:      val-selected heads from `select_heads`
    ood:        {"rand": Batch, "shuffled": Batch} out-of-distribution probes
    means_tokens: sequences used to compute mean activations for mean-ablation (val, never test)
    """
    cfg = model.cfg
    masks = {k: oracle_arr[f"mask_{k}"] for k in ("E", "F", "S1", "A")}
    E = masks["E"]
    nb, nbay = oracle_arr["nll_bigram"], oracle_arr["nll_bayes"]
    x, cache, lp, nll = _run(model, split_tokens)
    out: dict = {"heads_selected_on_val": heads}

    # 1) Losses per mask and the gain fraction G (cluster-bootstrap CIs over sequences).
    out["losses"] = {k: mt.loss_stat(nll, m, B) for k, m in masks.items()}
    out["G"] = mt.gain_stat(nll, nb, nbay, E, B)

    # 2) Head scores on the split and on the OOD probes.
    pats = _patterns(cache, cfg.n_layers)
    out["scores"] = {
        "prev_token": [mt.prev_token_score(p).tolist() for p in pats],
        "induction_gram": [mt.induction_score_gram(p, split_tokens, E).tolist() for p in pats],
    }
    _, rcache, _, _ = _run(model, ood["rand"].tokens)
    out["scores"]["induction_rand"] = [mt.induction_score_rand(p, 11).tolist() for p in _patterns(rcache, cfg.n_layers)]
    rb = ood["rand"]
    rand_pos = np.zeros(rb.tokens[:, 1:].shape, dtype=bool)
    rand_pos[:, 12:] = True  # predictions inside the second copy (exactly one valid induction target)
    sb = ood["shuffled"]
    shuf_pos = sb.is_copy[:, 1:] & (sb.pos_in_sent[:, 1:] >= 1)  # next token inside a copy, after its first word
    out["ood"] = {"rand_second_copy_top1": _ood_accuracy(model, rb, rand_pos),
                  "shuffled_copy_top1": _ood_accuracy(model, sb, shuf_pos)}

    # 3) Weight-based circuit summaries (Elhage et al. 2021).
    W = ci.weights_np(model)
    out["circuits"] = {
        "copying_score": [[ci.copying_score(ci.ov_eigenvalues(W, l, h)) for h in range(cfg.n_heads)]
                          for l in range(cfg.n_layers)],
    }
    if cfg.n_layers >= 2:
        comp = ci.composition_scores(W)
        base = ci.composition_baseline(cfg.d_model, cfg.d_head, n=2000)
        out["circuits"]["composition"] = {m: comp[m].tolist() for m in "QKV"}
        out["circuits"]["composition_baseline"] = base
        out["circuits"]["composition_z"] = {m: ((comp[m] - base[m]["mean"]) / base[m]["sd"]).tolist() for m in "QKV"}
        kc = ci.kcomp_circuit(W, heads["prev"][1], heads["induction"][1])[1:, 1:]  # exclude BOS
        out["circuits"]["kcomp_diag_top1"] = float((kc.argmax(1) == np.arange(kc.shape[0])).mean())

    # 4) Ablations: every head and MLP, zero and mean (means from validation sequences).
    means = ab.mean_activations(model, torch.as_tensor(means_tokens if means_tokens is not None else split_tokens,
                                                        device=x.device))
    comps = [("head", l, h) for l in range(cfg.n_layers) for h in range(cfg.n_heads)]
    if not cfg.attn_only:
        comps += [("mlp", l) for l in range(cfg.n_layers)]
    out["ablations"] = {}
    for comp_ in comps:
        name = f"L{comp_[1]}H{comp_[2]}" if comp_[0] == "head" else f"MLP{comp_[1]}"
        for mode in ("zero", "mean"):
            nll_a = _nll_from_logprobs(ab.logprobs_with_interventions(model, x, [comp_], mode, means), split_tokens)
            out["ablations"][f"{name}:{mode}"] = {
                k: float(nll_a[m].mean()) for k, m in masks.items()
            } | {"G": oracles.gain_fraction(nb[E].mean(), nbay[E].mean(), nll_a[E].mean())}

    # H3: share of the model's E-gain removed by mean-ablating the val-selected induction head, with CI.
    li, hi_ = heads["induction"]
    nll_ind = _nll_from_logprobs(ab.logprobs_with_interventions(model, x, [("head", li, hi_)], "mean", means), split_tokens)
    sums = {k: mt.per_sequence_sums(v, E) for k, v in {"abl": nll_ind, "model": nll, "bigram": nb}.items()}
    pt, lo, hi = mt.cluster_bootstrap(sums, lambda d: (d["abl"] - d["model"]) / (d["bigram"] - d["model"]), B)
    out["H3_gain_removed_by_mean_ablating_induction_head"] = {"mean": pt, "ci95": [lo, hi]}

    # 5) K-composition wire cuts: drop in the layer-1 head's IS_gram when one layer-0 head is removed from its keys.
    if cfg.n_layers >= 2:
        out["kwire_cut"] = {}
        for h0 in range(cfg.n_heads):
            for h1 in range(cfg.n_heads):
                pc = ab.patterns_with_kwire_cut(model, x, h0, h1)
                cut = mt.induction_score_gram(pc, split_tokens, E)[h1]
                base_ = out["scores"]["induction_gram"][1][h1]
                out["kwire_cut"][f"L0H{h0}->L1H{h1}"] = {"isgram_base": base_, "isgram_cut": float(cut),
                                                        "relative_drop": float(1 - cut / base_) if base_ > 0 else None}

    # 6) Path expansion with frozen patterns and ReLU gates: term-importance by path order.
    sub = slice(0, 2000)  # 2,000 sequences keep the 36 x [B, T, V] terms small
    _, cache_s = model.run_with_cache(x[sub])
    terms = ci.path_expansion(model, cache_s)
    tok_s = split_tokens[sub]
    max_order = max(ci.path_order(k) for k in terms)
    ti = {}
    for k_ord in range(max_order + 1):
        logits_k = sum(v for k, v in terms.items() if ci.path_order(k) <= k_ord)
        lp_k = torch.log_softmax(logits_k.double(), -1)[:, :-1].cpu()
        nll_k = _nll_from_logprobs(lp_k, tok_s)
        ti[str(k_ord)] = {m: float(nll_k[masks[m][sub]].mean()) for m in ("E", "A", "S1")}
    out["term_importance"] = ti
    full = sum(terms.values())
    out["path_drop"] = {}
    for k, v in terms.items():  # loss increase on A when a single path is removed
        lp_k = torch.log_softmax((full - v).double(), -1)[:, :-1].cpu()
        out["path_drop"][k] = float(_nll_from_logprobs(lp_k, tok_s)[masks["A"][sub]].mean() - nll[sub][masks["A"][sub]].mean())
    return out

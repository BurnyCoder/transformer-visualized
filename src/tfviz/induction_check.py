"""Control experiment (preregistration addendum 1): measure the textbook induction circuit on random-span data.

Global context
--------------
Our main models solve the grammar task without a clean previous-token head. To tell "our data invites another
solution" apart from "our metrics or pipeline cannot detect the circuit", the same architecture is trained on
repeated spans of random words (data.sample_random_spans), a training task built from the standard evaluation probe
for induction heads (Olsson et al. 2022; ARENA ch. 1.2).
This module measures the circuit on a held-out set of such sequences, using only the visible tokens and the latent
copy labels:

* previous-token score of every layer-0 head (mean attention t -> t-1);
* induction attention of every layer-1 head at copy positions (attention mass on {s+1 : x_s = x_t, s < t});
* K-wire cuts: each layer-0 head's write removed from each layer-1 head's key input; plus all of layer 0
  (+ MLP0) removed from the keys or from the queries;
* OV copying scores, K-composition scores;
* top-1 accuracy on copy positions.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import torch

from tfviz import ablations as ab
from tfviz import circuits as ci
from tfviz import data
from tfviz.paths import RUNS

log = logging.getLogger("tfviz.induction_check")
SPLIT_KEY = (7,)  # held-out random-span split (spawn key registered in preregistration addendum 1)


def heldout_spans(n: int = 2000) -> data.Batch:
    """Seeded held-out random-span sequences (never used for training: training streams use keys (0, seed))."""
    rng = np.random.default_rng(np.random.SeedSequence(data.ROOT_ENTROPY, spawn_key=SPLIT_KEY))
    return data.sample_random_spans(rng, n, data.N_CTX, data.P_REP)


def copy_mask(b: data.Batch) -> np.ndarray:
    """Prediction positions t (0..T-2) where the next token is inside a copied span and is not the span's first token,
    so the current token is the preceding token of the same copied span: an induction head can predict it."""
    nxt_copy = b.is_copy[:, 1:] & (b.pos_in_sent[:, 1:] >= 1)
    return nxt_copy


def induction_mass(pattern: np.ndarray, tokens: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per head: mean attention mass on {s+1 : x_s = x_t, s < t} over masked query positions."""
    from tfviz.metrics import induction_score_gram

    return induction_score_gram(pattern, tokens, mask)


@torch.no_grad()
def check_model(model, b: data.Batch) -> dict:
    """All circuit measurements for one model on one batch of random-span sequences."""
    x = torch.as_tensor(b.tokens, device=next(model.parameters()).device)
    logits, cache = model.run_with_cache(x)
    mask = copy_mask(b)
    cfg = model.cfg
    pats = [cache[f"blocks.{l}.attn.hook_pattern"].double().cpu().numpy() for l in range(cfg.n_layers)]
    from tfviz.metrics import prev_token_score

    # Duplicate-token score: attention from t to earlier copies of x_t (the first step of the "pointer arithmetic"
    # route, Olsson et al. 2022: a layer-0 head finds the earlier copy and copies its position; the induction head
    # then adds 1 via Q-composition, which needs positions in the residual stream).
    T = b.tokens.shape[1]
    dup = (b.tokens[:, :, None] == b.tokens[:, None, :]) & np.tril(np.ones((T, T), dtype=bool), k=-1)[None]
    dup_score = [float((pats[0][:, h] * dup).sum(-1)[:, 1:].mean()) for h in range(cfg.n_heads)]
    out = {
        "prev_token_L0": prev_token_score(pats[0]).tolist(),
        "prev_token_L0_sum": float(prev_token_score(pats[0]).sum()),  # previous-token information can be split
        "duplicate_token_L0": dup_score,
        "induction_last_layer": induction_mass(pats[-1], b.tokens, mask).tolist(),
        "copy_top1": float((logits[:, :-1].argmax(-1).cpu().numpy() == b.tokens[:, 1:])[mask].mean()),
    }
    W = ci.weights_np(model)
    out["copying_score"] = [[ci.copying_score(ci.ov_eigenvalues(W, l, h)) for h in range(cfg.n_heads)] for l in range(cfg.n_layers)]
    if cfg.n_layers >= 2:
        comp = ci.composition_scores(W)
        out["composition_K"] = np.where(np.isnan(comp["K"]), None, comp["K"]).tolist()
        cuts = {}
        all0 = tuple(f"L0H{h}" for h in range(cfg.n_heads))
        for h1 in range(cfg.n_heads):
            base = out["induction_last_layer"][h1]
            row = {"base": base}
            for h0 in range(cfg.n_heads):
                pc = ab.patterns_with_kwire_cut(model, x, h0, h1)
                row[f"k_cut_L0H{h0}"] = float(induction_mass(pc, b.tokens, mask)[h1])
            for side in ("q", "k"):
                rem = all0 + (() if cfg.attn_only else ("MLP0",))
                pc = ab.patterns_with_input_cut(model, x, h1, side, rem)
                row[f"{side}_cut_all_layer0"] = float(induction_mass(pc, b.tokens, mask)[h1])
            cuts[f"L1H{h1}"] = row
        out["cuts"] = cuts
        # Textbook-circuit verdict for this model (addendum 1 criteria).
        h1 = int(np.argmax(out["induction_last_layer"]))
        h0 = int(np.argmax(out["prev_token_L0"]))
        base = cuts[f"L1H{h1}"]["base"]
        drop = 1 - cuts[f"L1H{h1}"][f"k_cut_L0H{h0}"] / base if base > 0 else None
        attn_only_drop = 1 - cuts[f"L1H{h1}"]["k_cut_all_layer0"] / base if base > 0 else None
        out["verdict"] = {"prev_head": h0, "induction_head": h1, "prev_score": out["prev_token_L0"][h0],
                          "induction": base, "single_head_k_cut_drop": drop,
                          # preregistered (addendum 1) criterion: one clean previous-token head read directly by the keys
                          "textbook_circuit": bool(out["prev_token_L0"][h0] >= 0.4 and base >= 0.4 and drop is not None and drop >= 0.5),
                          # exploratory: previous-token information split across layer-0 heads / routed through MLP0
                          "prev_score_sum": out["prev_token_L0_sum"], "all_layer0_k_cut_drop": attn_only_drop,
                          "distributed_circuit": bool(out["prev_token_L0_sum"] >= 0.4 and base >= 0.4 and attn_only_drop is not None and attn_only_drop >= 0.5)}
    return out


def phase_induction_check(force: bool = False, runs: str | None = None, **_) -> dict:
    """Run check_model on the given runs (default: addendum runs, main seeds and the hand-crafted model)."""
    from tfviz.export_web import _arch_of
    from tfviz.model import model_from_weights
    from tfviz.pipeline import _write_json

    b = heldout_spans()
    ids = runs.split(",") if runs else sorted(
        p.parent.name for p in RUNS.glob("*/final.safetensors")
        if p.parent.name.startswith(("ind_spans", "gram_", "main_s", "handcrafted", "abl_attnonly")))
    from tfviz.paths import RESULTS

    split = {"spawn_key": list(SPLIT_KEY), "n": len(b), "sha256": data.tokens_hash(b.tokens)}
    res = {"split": split}
    agg = RESULTS / "induction_check.json"
    if runs and agg.exists():  # a subset rerun updates the aggregate instead of replacing it
        old = json.loads(agg.read_text(encoding="utf-8"))
        if old.get("split") == split:  # keep earlier verdicts only if they were measured on the same held-out split
            res = old
    for rid in ids:
        model = model_from_weights(_arch_of(rid), RUNS / rid / "final.safetensors")
        r = check_model(model, b)
        _write_json(RUNS / rid / "eval_induction.json", r)
        res[rid] = r.get("verdict", {})
        log.info("%s: %s", rid, json.dumps(res[rid]))
    _write_json(agg, res)
    return res

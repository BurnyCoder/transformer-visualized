"""Export the JSON bundle consumed by the web app, and float64 fixtures for its equivalence tests.

Global context
--------------
The Svelte app (web/) re-implements the forward pass in TypeScript so it can recompute everything
live when the viewer edits the sentence, ablates a head or generates tokens. It needs:
* the weights of each model (float32, base64, TransformerLens parameter names and shapes);
* the vocabulary, grammar and examples;
* weight-derived precomputations that need eigenvalue solvers (OV eigenvalues, copying scores);
* evaluation numbers for the Evidence tab (read from results/, never typed by hand).
`export_fixtures` dumps `run_with_cache` activations in float64 so vitest can check that the TS forward
pass matches TransformerLens to ~1e-9 on the same tokens.
"""

from __future__ import annotations

import base64
import json
import logging
import subprocess
from datetime import datetime, timezone

import numpy as np
import torch

from tfviz import circuits as ci
from tfviz import config as c
from tfviz import data, oracles
from tfviz import grammar as g
from tfviz import handcrafted as hc
from tfviz.model import model_from_weights, weight_tensors
from tfviz.paths import RESULTS, RUNS, WEB_DATA, WEB_FIXTURES

log = logging.getLogger("tfviz.export")

# Models shown in the UI toggle, in order. main_s0 was fixed in the preregistration (no cherry-picking).
UI_MODELS = [
    ("handcrafted", "Hand-crafted", "Every weight set by hand: each subspace and head has one named job."),
    ("main_s0", "Trained (seed 0)", "Learned by gradient descent on the toy grammar with repeated sentences."),
    ("random_s0", "Untrained", "Random initial weights: a control that shows what training changed."),
]
N_UI_CHECKPOINTS = 16  # subset of the ~40 saved checkpoints, to keep the single-file page small

# Curated example sentences for the UI presets (plus samples from the seeded `examples` split).
PRESETS = [
    ("repeat", "Repeated sentence (induction)", "the big cat sat on my rug . a dog ran . the big cat sat on my rug ."),
    ("fresh", "Fresh sentences (grammar only)", "a small fox hid under your box . the hen slept . a pig ran near my log ."),
    ("false-start", "Same start, new ending (false positive)", "the cat sat on my mat . a fox hid . the cat ran under your bed ."),
    ("random", "Random words repeated (out of distribution)", "fox my under happy log sat . fox my under happy log sat"),
]


def tensor_b64(t) -> dict:
    """{shape, dtype, b64}: little-endian float32 bytes in C order (bit-exact round trip in JS)."""
    a = np.ascontiguousarray(np.asarray(t, dtype="<f4"))
    return {"shape": list(a.shape), "dtype": "f32", "b64": base64.b64encode(a.tobytes()).decode("ascii")}


def weights_b64(model) -> dict:
    return {k: tensor_b64(v.numpy()) for k, v in weight_tensors(model).items()}


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # pragma: no cover
        return "unknown"


def _arch_of(model_id: str) -> c.ArchCfg:
    cfg = json.loads((RUNS / model_id / "config.json").read_text(encoding="utf-8"))
    return c.ArchCfg(**(cfg["spec"]["arch"] if "spec" in cfg else cfg["arch"]))


def _precompute(model) -> dict:
    """Weight-only quantities that need eigen-solvers (computed here, not in the browser)."""
    W = ci.weights_np(model)
    L, H = model.cfg.n_layers, model.cfg.n_heads
    eigs = {f"L{l}H{h}": [[float(z.real), float(z.imag)] for z in ci.ov_eigenvalues(W, l, h)] for l in range(L) for h in range(H)}
    copy = {f"L{l}H{h}": ci.copying_score(ci.ov_eigenvalues(W, l, h)) for l in range(L) for h in range(H)}
    out = {"ov_eigs": eigs, "copying_score": copy}
    if L >= 2:
        comp = ci.composition_scores(W)
        out["composition"] = {m: np.where(np.isnan(v), None, v).tolist() for m, v in comp.items()}
        out["composition_baseline"] = ci.composition_baseline(model.cfg.d_model, model.cfg.d_head, n=2000)
    return out


@torch.no_grad()
def _mean_acts(model, tokens: np.ndarray) -> dict:
    """Per-position means of head z and MLP outputs on validation sequences (for mean-ablation toggles)."""
    from tfviz.ablations import mean_activations

    means = mean_activations(model, torch.as_tensor(tokens, device=next(model.parameters()).device))
    return {k: tensor_b64(v.double().cpu().numpy()) for k, v in means.items()}


def _checkpoints(model_id: str, arch: c.ArchCfg) -> list[dict]:
    """A log-spaced subset of saved checkpoints with the validation metrics logged at the same steps."""
    ck_dir = RUNS / model_id / "checkpoints"
    files = sorted(ck_dir.glob("step_*.safetensors"))
    if not files:
        return []
    idx = np.unique(np.round(np.linspace(0, len(files) - 1, N_UI_CHECKPOINTS)).astype(int))
    metrics = {}
    mpath = RUNS / model_id / "metrics.jsonl"
    if mpath.exists():
        for line in mpath.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            metrics[r["step"]] = r
    out = []
    for i in idx:
        step = int(files[i].stem.split("_")[1])
        m = model_from_weights(arch, files[i], device="cpu")
        rec = metrics.get(step, {})
        out.append({"step": step, "tokens_seen": rec.get("tokens_seen"), "weights": weights_b64(m),
                    "val": {k: rec.get(k) for k in ("loss_A", "loss_E", "G", "prev_L0", "isgram_L1")}})
    return out


def _train_curve(model_id: str) -> list[dict]:
    """Validation metrics logged during training (every eval_every steps) for the Evidence tab's curves."""
    mpath = RUNS / model_id / "metrics.jsonl"
    if not mpath.exists():
        return []
    keep = ("step", "loss_A", "loss_E", "loss_F", "loss_S1", "G", "prev_L0", "isgram_L1")
    return [{k: r.get(k) for k in keep} for r in map(json.loads, mpath.read_text(encoding="utf-8").splitlines())]


def _eval_summary(model_id: str) -> dict | None:
    """Key test-split numbers for the model card in the UI (None until the model has been evaluated)."""
    p = RUNS / model_id / "eval_test.json"
    if not p.exists():
        return None
    e = json.loads(p.read_text(encoding="utf-8"))
    return {"G": e["G"], "losses": e["losses"], "scores": e["scores"], "heads_selected_on_val": e["heads_selected_on_val"],
            "ablations": e["ablations"], "kwire_cut": e.get("kwire_cut"), "term_importance": e.get("term_importance"),
            "ood": e.get("ood")}


def export_bundle(out_path=None) -> dict:
    """Write web/src/data/bundle.json with everything the UI needs (only models whose weights exist)."""
    from tfviz.pipeline import load_split

    from tfviz.handcrafted_meta import phase_export_meta

    phase_export_meta()
    val_tokens = load_split("val").tokens[:2000]
    examples_split = load_split("examples")
    models = []
    for mid, label, desc in UI_MODELS:
        if not (RUNS / mid / "final.safetensors").exists():
            log.warning("skipping %s: no weights yet", mid)
            continue
        arch = _arch_of(mid)
        model = model_from_weights(arch, RUNS / mid / "final.safetensors", device="cpu")
        entry = {"id": mid, "label": label, "description": desc, "arch": c.asdict(arch), "weights": weights_b64(model),
                 "mean_acts": _mean_acts(model, val_tokens), "precomputed": _precompute(model),
                 "eval_test": _eval_summary(mid), "checkpoints": _checkpoints(mid, arch) if mid.startswith("main") else [],
                 "train_curve": _train_curve(mid)}
        if mid == "handcrafted":
            cfg = json.loads((RUNS / mid / "config.json").read_text(encoding="utf-8"))
            entry |= {"subspaces": hc.SUBSPACES, "head_roles": hc.HEAD_ROLES, "neuron_labels": hc.neuron_labels(),
                      "knobs": cfg.get("knobs")}
        models.append(entry)
    P = g.bigram_matrix()
    bundle = {
        "schema": "tfviz-bundle/1",
        "provenance": {"git_sha": _git_sha(), "created_utc": datetime.now(timezone.utc).isoformat()},
        "vocab": {"tokens": g.VOCAB, "token_class": g.TOKEN_CLASS,
                  "classes": [{"id": k, "label": g.CLASS_LABELS[k]} for k in g.CLASSES]},
        "grammar": {"bigram": P.tolist(), "class_transitions": g.CLASS_TRANSITIONS, "p_rep": data.P_REP,
                    "n_sentences": int(len(g.sentence_table().lengths))},
        "models": models,
        "presets": [{"id": i, "title": t, "tokens": [g.BOS] + g.encode(s)} for i, t, s in PRESETS],
        "examples": [{"tokens": r.tolist()} for r in examples_split.tokens[:16]],
        "oracle_val": json.loads((RESULTS / "oracles" / "val.json").read_text(encoding="utf-8")),
    }
    summary = RESULTS / "summary" / "evidence.json"
    bundle["evidence"] = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else None
    out_path = out_path or (WEB_DATA / "bundle.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    from tfviz.pipeline import clean_json

    out_path.write_text(json.dumps(clean_json(bundle), separators=(",", ":")), encoding="utf-8", newline="\n")
    log.info("wrote %s (%.0f KB, models: %s)", out_path, out_path.stat().st_size / 1024, [m["id"] for m in models])
    return bundle


@torch.no_grad()
def export_fixtures() -> None:
    """Float64 TransformerLens caches on a few sequences per model, for the TS equivalence tests."""
    WEB_FIXTURES.mkdir(parents=True, exist_ok=True)
    raw = [[g.BOS] + g.encode(PRESETS[0][2]), [g.BOS] + g.encode(PRESETS[2][2])]
    L = min(min(len(r) for r in raw), 24)
    seqs = np.array([r[:L] for r in raw])  # equal lengths so they batch
    for mid, _, _ in UI_MODELS:
        if not (RUNS / mid / "final.safetensors").exists():
            continue
        model = model_from_weights(_arch_of(mid), RUNS / mid / "final.safetensors", device="cpu").to(torch.float64)
        logits, cache = model.run_with_cache(torch.as_tensor(seqs))
        acts = {}
        for k, v in cache.items():
            a = v.numpy()
            acts[k] = np.where(np.isfinite(a), a, np.nan).tolist()  # masked scores (-inf) -> null in JSON
        fx = {"model_id": mid, "tokens": seqs.tolist(), "logits": logits.numpy().tolist(), "cache": acts}
        p_bayes, pi = oracles.bayes_probs(seqs, data.P_REP)
        fx["bayes"] = {"probs": p_bayes.tolist(), "pi": pi.tolist()}
        from tfviz.pipeline import clean_json

        (WEB_FIXTURES / f"{mid}.json").write_text(json.dumps(clean_json(fx)), encoding="utf-8", newline="\n")
        log.info("wrote fixture for %s", mid)

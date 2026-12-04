"""Model phases: hand-crafted model, pilot, confirmatory training, evaluation.

Global context: these phases come after `data` and `oracles` (pipeline.py) in `uv run tfviz all`.
Every model, trained or not, ends up as results/runs/<model_id>/final.safetensors plus a
config.json describing its architecture, and is evaluated into eval_val.json and eval_test.json.
"""

from __future__ import annotations

import json
import logging
import time

import numpy as np

from tfviz import config as c
from tfviz import data, oracles
from tfviz import evaluate as ev
from tfviz import handcrafted as hc
from tfviz import runner
from tfviz.analyze import trained_on_grammar
from tfviz.model import build_model, logprobs, model_from_weights, save_weights
from tfviz.paths import ORACLES, RUNS
from tfviz.pipeline import _write_json, load_split, oracle_arrays, summarize_oracles

log = logging.getLogger("tfviz.phases")

HANDCRAFTED_ID = "handcrafted"
RANDOM_IDS = [f"random_s{s}" for s in c.MAIN_SEEDS]  # untrained controls (one per main seed)


def _val_oracles() -> dict[str, np.ndarray]:
    return dict(np.load(ORACLES / "val_arrays.npz"))


def phase_handcraft(force: bool = False, **_) -> dict:
    """Tune the hand-crafted model's dials on validation data and save its weights."""
    d = RUNS / HANDCRAFTED_ID
    if (d / "final.safetensors").exists() and not force:
        log.info("hand-crafted model exists: %s", d)
        return json.loads((d / "config.json").read_text(encoding="utf-8"))
    val = load_split("val")
    knobs = hc.tune_knobs(val.tokens[:2000])  # validation only; never test
    model = hc.build_handcrafted_model(knobs)
    d.mkdir(parents=True, exist_ok=True)
    save_weights(model, d / "final.safetensors")
    cfg = {"model_id": HANDCRAFTED_ID, "group": "handcrafted", "arch": c.asdict(c.ArchCfg()), "knobs": knobs.to_dict(),
           "default_knobs": hc.Knobs().to_dict(), "tuned_on": "val[:2000]"}
    _write_json(d / "config.json", cfg)
    log.info("hand-crafted dials tuned: lam=%.3f sink=%.3f", knobs.lam, knobs.sink)
    return cfg


def _save_random_controls(arch: c.ArchCfg) -> None:
    """Untrained (random-init) controls with the main architecture, one per main seed."""
    for s, mid in zip(c.MAIN_SEEDS, RANDOM_IDS):
        d = RUNS / mid
        if (d / "final.safetensors").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        save_weights(build_model(arch, seed=s), d / "final.safetensors")
        _write_json(d / "config.json", {"model_id": mid, "group": "control_untrained", "arch": c.asdict(arch), "seed": s})


def full_val_G(run_id: str, arch: c.ArchCfg) -> float:
    """Gain fraction G of a run's final weights on the full validation split (no bootstrap)."""
    arr = _val_oracles()
    tokens = load_split("val").tokens
    model = model_from_weights(arch, RUNS / run_id / "final.safetensors")
    nll = oracles.token_nll(np.exp(logprobs(model, tokens).numpy()), tokens)
    E = arr["mask_E"]
    return float(oracles.gain_fraction(arr["nll_bigram"][E].mean(), arr["nll_bayes"][E].mean(), nll[E].mean()))


def phase_pilot(force: bool = False, workers: int = 4, **_) -> dict:
    """Preregistered pilot: lr in {3e-4, 1e-3, 3e-3} x seeds 100-102, standard positions first, shortformer only if needed."""
    if runner.PILOT_JSON.exists() and not force:
        return json.loads(runner.PILOT_JSON.read_text(encoding="utf-8"))
    G_ih = json.loads((ORACLES / "val.json").read_text(encoding="utf-8"))["G_ih"]["mean"]
    val_G: dict[str, dict[float, list[float]]] = {}
    for pos in ("standard", "shortformer"):
        specs = c.pilot_specs(pos)
        runner.train_many(list(specs.values()), workers=workers)
        val_G[pos] = {}
        for s in specs.values():
            val_G[pos].setdefault(s.train.lr, []).append(full_val_G(s.run_id, s.arch))
        log.info("pilot %s: %s", pos, {lr: np.round(v, 3).tolist() for lr, v in val_G[pos].items()})
        choice = runner.choose_from_pilot(val_G, G_ih)
        if not choice["weak_induction"] and choice["positional_embedding_type"] == pos:
            break
    out = {"val_G": {p: {str(k): v for k, v in d.items()} for p, d in val_G.items()}, "G_ih_val": G_ih, "choice": choice}
    _write_json(runner.PILOT_JSON, out)
    log.info("pilot choice: %s", choice)
    return out


def model_registry() -> dict[str, c.ArchCfg]:
    """Every model that has weights on disk: hand-crafted, untrained controls, trained runs (incl. pilots)."""
    reg = {}
    for d in sorted(RUNS.glob("*/config.json")):
        cfg = json.loads(d.read_text(encoding="utf-8"))
        arch = cfg["spec"]["arch"] if "spec" in cfg else cfg["arch"]
        if (d.parent / "final.safetensors").exists():
            reg[d.parent.name] = c.ArchCfg(**arch)
    return reg


def _test_oracles() -> dict[str, np.ndarray]:
    """Oracle arrays on the test split (IH lambda fitted on val), cached on first use."""
    path = ORACLES / "test_arrays.npz"
    if path.exists():
        return dict(np.load(path))
    lam = _val_oracles()["lam_ih"]
    arr = oracle_arrays("test", lam_ih=lam)
    np.savez_compressed(path, **arr)
    _write_json(ORACLES / "test.json", summarize_oracles(arr))
    return arr


def phase_evaluate(force: bool = False, runs: str | None = None, group: str | None = None, **_) -> None:
    """Evaluate every registered model on val and test (heads for H3/H4 selected on val)."""
    try:
        arch_main = c.ArchCfg(positional_embedding_type=runner.load_pilot_choice()["positional_embedding_type"])
    except FileNotFoundError:
        arch_main = c.ArchCfg()
    _save_random_controls(arch_main)
    val, test = load_split("val"), load_split("test")
    ood = {"rand": load_split("ood_rand"), "shuffled": load_split("ood_shuffled")}
    oa = {"val": _val_oracles(), "test": _test_oracles()}
    for mid, arch in model_registry().items():
        if runs is not None and mid not in runs.split(","):
            continue
        if group is not None and not mid.startswith(group):
            continue
        if not trained_on_grammar(mid):  # random-span runs (addendum 1) are measured by induction_check.py instead
            continue
        d = RUNS / mid
        if (d / "eval_test.json").exists() and not force:
            continue
        model = model_from_weights(arch, d / "final.safetensors")
        heads = ev.select_heads(model, val.tokens[:2000], oa["val"]["mask_E"][:2000])
        for split, b in (("val", val), ("test", test)):
            res = ev.evaluate_model(model, b.tokens, oa[split], heads, ood, means_tokens=val.tokens[:2000])
            _write_json(d / f"eval_{split}.json", res)
        # Sidecar recording where the evaluation ran (CPU and GPU evals agree to ~1e-7: results/audit/cpu_drift.json).
        _write_json(d / "eval_meta.json", {"device": str(next(model.parameters()).device),
                                           "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        log.info("evaluated %s: test G=%.3f", mid, res["G"]["mean"])


def phase_export_web(force: bool = False, **_) -> None:
    """Write the web app's JSON bundle and the float64 TransformerLens fixtures for its tests."""
    from tfviz import export_web

    try:  # random controls use the pilot-selected architecture (standard positions before the pilot)
        arch_main = c.ArchCfg(positional_embedding_type=runner.load_pilot_choice()["positional_embedding_type"])
    except FileNotFoundError:
        arch_main = c.ArchCfg()
    _save_random_controls(arch_main)
    export_web.export_bundle()
    export_web.export_fixtures()

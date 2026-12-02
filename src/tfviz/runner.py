"""Run orchestration: parallel training on one GPU, the preregistered pilot rule, and the model registry.

Global context
--------------
A 15k-parameter model leaves the GPU mostly idle (kernel-launch bound: ~9 ms/step), so several
training processes share it (`train_many`). Each run writes to results/runs/<run_id>/ and is skipped
if its outputs exist for the same spec hash, which makes the pipeline resumable after interruption.
The pilot rule (`choose_from_pilot`) is preregistered in reports/preregistration.yaml: it picks the
learning rate and positional-embedding type from pilot seeds on validation data only.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from tfviz import config as c
from tfviz.paths import RESULTS, RUNS

log = logging.getLogger("tfviz.runner")
PILOT_JSON = RESULTS / "pilot.json"


def run_dir(run_id: str) -> Path:
    return RUNS / run_id


def is_done(spec: c.RunSpec) -> bool:
    """A run is done if final weights exist and its config.json has the same spec hash (no stale reuse)."""
    d = run_dir(spec.run_id)
    if not (d / "final.safetensors").exists() or not (d / "config.json").exists():
        return False
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    return cfg.get("spec_hash") == c.spec_hash(spec) and cfg.get("steps_override") is None


def _train_worker(spec_dict: dict) -> tuple[str, dict]:
    """Process entry point: rebuild the RunSpec, set up logging, train. Top-level so it can be pickled."""
    from tfviz.logging_setup import _DATEFMT, _FMT, setup_logging
    from tfviz.train import train_run

    setup_logging("train_worker")  # process-level log (a worker process trains several runs in turn)
    spec = spec_from_dict(spec_dict)
    run_dir(spec.run_id).mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(run_dir(spec.run_id) / "train.log", mode="w", encoding="utf-8")  # one log per run
    fh.setFormatter(logging.Formatter(_FMT, _DATEFMT))
    logging.getLogger().addHandler(fh)
    try:
        return spec.run_id, train_run(spec, run_dir(spec.run_id))
    finally:
        logging.getLogger().removeHandler(fh)
        fh.close()


def spec_from_dict(d: dict) -> c.RunSpec:
    """Inverse of RunSpec.to_dict (nested dataclasses; tuples restored)."""
    t = dict(d["train"])
    t["betas"] = tuple(t["betas"])
    return c.RunSpec(d["run_id"], d["group"], d["seed"], c.ArchCfg(**d["arch"]), c.DataCfg(**d["data"]), c.TrainCfg(**t))


def train_many(specs: list[c.RunSpec], workers: int = 4, force: bool = False) -> dict[str, dict]:
    """Train the given runs with `workers` parallel processes; already-finished runs are skipped."""
    todo = [s for s in specs if force or not is_done(s)]
    log.info("training %d runs (%d already done), %d workers", len(todo), len(specs) - len(todo), workers)
    results: dict[str, dict] = {}
    if not todo:
        return results
    failed = _run_pool(todo, workers, results)
    if failed:  # one sequential retry, e.g. after a transient out-of-memory error on Windows
        log.warning("retrying %d failed runs sequentially: %s", len(failed), [s.run_id for s in failed])
        failed = _run_pool(failed, 1, results)
    if failed:
        raise RuntimeError(f"runs failed twice: {[s.run_id for s in failed]}")
    return results


def _run_pool(specs: list[c.RunSpec], workers: int, results: dict) -> list[c.RunSpec]:
    """Run specs in a process pool; a failing run is logged and returned instead of killing the others."""
    failed = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_train_worker, s.to_dict()): s for s in specs}
        for i, f in enumerate(as_completed(futs), 1):
            spec = futs[f]
            try:
                rid, last = f.result()
            except Exception as err:  # noqa: BLE001 - keep the other runs alive, report and retry later
                log.error("[%d/%d] %s failed: %r", i, len(specs), spec.run_id, err)
                failed.append(spec)
                continue
            results[rid] = last
            log.info("[%d/%d] finished %s: val G=%.3f loss_A=%.4f", i, len(specs), rid, last["G"], last["loss_A"])
    return failed


def choose_from_pilot(val_G: dict[str, dict[float, list[float]]], G_ih: float) -> dict:
    """Preregistered pilot rule.

    val_G[pos][lr] = list of full-validation G values over pilot seeds.
    1. For each positional type, take lr* = argmax mean G (ties -> smaller lr).
    2. If standard reaches mean G >= 0.5 * G_IH, choose (standard, lr*).
    3. Otherwise, if shortformer was run and reaches 0.5 * G_IH, choose (shortformer, lr*).
    4. Otherwise choose whichever (pos, lr*) has the higher mean G, and flag weak induction.
    """
    best = {}
    for pos, by_lr in val_G.items():
        lrs = sorted(by_lr)
        means = [float(np.mean(by_lr[lr])) for lr in lrs]
        i = int(np.argmax(means))  # argmax returns the first maximum, i.e. the smaller lr on ties
        best[pos] = (lrs[i], means[i])
    for pos in ("standard", "shortformer"):
        if pos in best and best[pos][1] >= 0.5 * G_ih:
            return {"positional_embedding_type": pos, "lr": best[pos][0], "mean_val_G": best[pos][1],
                    "weak_induction": False, "best_by_pos": best}
    pos = max(best, key=lambda p: best[p][1])
    return {"positional_embedding_type": pos, "lr": best[pos][0], "mean_val_G": best[pos][1],
            "weak_induction": True, "best_by_pos": best}


def load_pilot_choice() -> dict:
    """The pilot decision written by `tfviz pilot` (required before confirmatory training)."""
    if not PILOT_JSON.exists():
        raise FileNotFoundError("results/pilot.json missing: run `uv run tfviz pilot` first")
    return json.loads(PILOT_JSON.read_text(encoding="utf-8"))["choice"]


def run_matrix() -> dict[str, c.RunSpec]:
    """The confirmatory run matrix, instantiated with the pilot-selected lr and positional type."""
    ch = load_pilot_choice()
    lr, pos = ch["lr"], ch["positional_embedding_type"]
    return c.build_run_matrix(lr=lr, pos=pos) | c.addendum1_specs(lr=lr, pos=pos)


def phase_train(force: bool = False, workers: int = 2, group: str | None = None, runs: str | None = None, **_) -> None:
    """Train the confirmatory run matrix (optionally one group or a comma list of run ids).

    Lives here (not in phases_models) so the parent process never imports torch: on Windows every CUDA
    process commits ~3.6 GB of virtual memory, and only the worker processes need it.
    """
    matrix = run_matrix()
    specs = [s for s in matrix.values() if (group is None or s.group == group) and (runs is None or s.run_id in runs.split(","))]
    train_many(specs, workers=workers, force=force)

"""Command-line entry point: `uv run tfviz <phase> [--force]` or `uv run tfviz all`.

Global context: this is the one wrapper that runs the project's clearly named phases in order.
Each phase is a function in pipeline.py (or a module it imports) that reads/writes results/.
`all` runs every phase in ORDER (data to paper); `pilot`, `publish-hf` and `audit4` run only when named.
"""

from __future__ import annotations

import argparse
import logging
import time

from tfviz.logging_setup import setup_logging

# Ordered phases of `tfviz all`. `pilot` must have run once before `train` (it fixes lr and positions).
# `audit` (independent recomputation and post-hoc checks, CPU) needs analyze's hypotheses.json; `paper` needs typst-py.
ORDER: list[str] = ["env", "data", "oracles", "handcraft", "train", "evaluate", "induction-check", "analyze", "audit",
                    "explore", "figures", "numbers", "export-meta", "export-web", "paper"]
EXPLICIT_ONLY: list[str] = ["pilot", "publish-hf", "audit4"]  # audit4: independent audit 4 (CPU; prespec-2)


# Phase -> module holding `phase_<name>`. Only that module is imported, so torch-free phases (analyze,
# numbers, publish-hf) do not load torch/CUDA (each CUDA process commits ~3.6 GB on Windows).
PHASE_MODULE: dict[str, str] = {
    "env": "pipeline", "data": "pipeline", "oracles": "pipeline", "handcraft": "phases_models", "pilot": "phases_models",
    "train": "runner", "evaluate": "phases_models", "export-web": "phases_models", "analyze": "analyze",
    "figures": "figures", "numbers": "numbers", "publish-hf": "hf", "paper": "paper", "explore": "explore", "export-meta": "handcrafted_meta", "induction-check": "induction_check",
    "audit": "audit", "audit4": "audit4_checks",
}


def _resolve(name: str):
    """Map a phase name to its function, importing only the module that defines it."""
    import importlib

    mod = importlib.import_module(f"tfviz.{PHASE_MODULE[name]}")
    return getattr(mod, "phase_" + name.replace("-", "_"))


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the requested phase(s), logging wall-clock time per phase."""
    parser = argparse.ArgumentParser(prog="tfviz", description=__doc__)
    parser.add_argument("phase", choices=["all", *ORDER, *EXPLICIT_ONLY], help="phase to run")
    parser.add_argument("--force", action="store_true", help="recompute even if outputs exist")
    parser.add_argument("--workers", type=int, default=2, help="parallel training processes sharing the GPU")
    parser.add_argument("--group", default=None, help="only runs of this group (train) / id prefix (evaluate)")
    parser.add_argument("--runs", default=None, help="comma-separated run ids to restrict train/evaluate")
    args = parser.parse_args(argv)
    log = setup_logging(args.phase)
    phases = ORDER if args.phase == "all" else [args.phase]
    for name in phases:
        t0 = time.perf_counter()
        log.info("=== phase %s: start ===", name)
        _resolve(name)(force=args.force, workers=args.workers, group=args.group, runs=args.runs)
        log.info("=== phase %s: done in %.1fs ===", name, time.perf_counter() - t0)
    logging.shutdown()


if __name__ == "__main__":  # allows `python -m tfviz.cli`
    main()

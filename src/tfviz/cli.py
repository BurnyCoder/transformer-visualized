"""Command-line entry point: `uv run tfviz <phase> [--force]` or `uv run tfviz all`.

Global context: this is the one wrapper that runs the project's clearly named phases in order.
Each phase is a function in pipeline.py (or a module it imports) that reads/writes results/.
`all` runs the confirmatory pipeline end to end; `pilot` and `publish-hf` run only when named.
"""

from __future__ import annotations

import argparse
import logging
import time

from tfviz.logging_setup import setup_logging

# Ordered phases of `tfviz all`. `pilot` must have run once before `train` (it fixes lr and positions).
ORDER: list[str] = ["env", "data", "oracles", "handcraft", "train", "evaluate", "analyze", "figures", "numbers", "export-web"]
EXPLICIT_ONLY: list[str] = ["pilot"]


def _resolve(name: str):
    """Map a phase name to its function (modules imported lazily so `tfviz --help` stays fast)."""
    from tfviz import analyze, figures, numbers, phases_models, pipeline

    fn = "phase_" + name.replace("-", "_")
    for mod in (pipeline, phases_models, analyze, figures, numbers):
        if hasattr(mod, fn):
            return getattr(mod, fn)
    raise KeyError(name)


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the requested phase(s), logging wall-clock time per phase."""
    parser = argparse.ArgumentParser(prog="tfviz", description=__doc__)
    parser.add_argument("phase", choices=["all", *ORDER, *EXPLICIT_ONLY], help="phase to run")
    parser.add_argument("--force", action="store_true", help="recompute even if outputs exist")
    parser.add_argument("--workers", type=int, default=4, help="parallel training processes sharing the GPU")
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

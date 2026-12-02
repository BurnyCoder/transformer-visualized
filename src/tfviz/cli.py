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

# Ordered phases of `tfviz all`. Later phases are registered as they are implemented.
ORDER: list[str] = ["env", "data", "oracles"]
EXPLICIT_ONLY: list[str] = []


def _resolve(name: str):
    """Map a phase name to its function (imported lazily so `tfviz --help` stays fast)."""
    from tfviz import pipeline

    return getattr(pipeline, "phase_" + name.replace("-", "_"))


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the requested phase(s), logging wall-clock time per phase."""
    parser = argparse.ArgumentParser(prog="tfviz", description=__doc__)
    parser.add_argument("phase", choices=["all", *ORDER, *EXPLICIT_ONLY], help="phase to run")
    parser.add_argument("--force", action="store_true", help="recompute even if outputs exist")
    args = parser.parse_args(argv)
    log = setup_logging(args.phase)
    phases = ORDER if args.phase == "all" else [args.phase]
    for name in phases:
        t0 = time.perf_counter()
        log.info("=== phase %s: start ===", name)
        _resolve(name)(force=args.force)
        log.info("=== phase %s: done in %.1fs ===", name, time.perf_counter() - t0)
    logging.shutdown()


if __name__ == "__main__":  # allows `python -m tfviz.cli`
    main()

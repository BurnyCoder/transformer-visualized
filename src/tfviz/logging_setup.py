"""Timestamped logging to both the terminal and a per-invocation file in logs/.

Global context: every pipeline phase logs through the standard `logging` module
(https://docs.python.org/3/library/logging.html). One file per CLI invocation
(logs/tfviz_<UTC timestamp>_<phase>.log) keeps runs auditable; messages are never truncated.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone

from tfviz.paths import LOGS

_FMT = "%(asctime)s.%(msecs)03d | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(tag: str = "run", level: int = logging.INFO) -> logging.Logger:
    """Configure the root logger once: stdout handler + file handler in logs/. Returns the tfviz logger."""
    LOGS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = LOGS / f"tfviz_{stamp}_{tag}.log"
    root = logging.getLogger()
    if not any(getattr(h, "_tfviz", False) for h in root.handlers):  # idempotent across calls
        fmt = logging.Formatter(_FMT, _DATEFMT)
        for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, encoding="utf-8")):
            h.setFormatter(fmt)
            h._tfviz = True  # marker so repeated setup calls do not duplicate handlers
            root.addHandler(h)
        root.setLevel(level)
    log = logging.getLogger("tfviz")
    log.info("logging to %s", path)
    return log

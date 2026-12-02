"""Build reports/paper.pdf from reports/paper/main.typ with the Typst compiler (typst-py).

Global context: the paper reads every number from results/numbers.json and every figure from
reports/paper/figures/, so `uv run tfviz numbers && uv run tfviz figures && uv run tfviz paper` rebuilds it
from the results files alone (https://pypi.org/project/typst/, https://typst.app/docs/).
"""

from __future__ import annotations

import logging

from tfviz.paths import REPORTS, ROOT

log = logging.getLogger("tfviz.paper")


def phase_paper(force: bool = False, **_) -> None:
    """Compile the Typst source (project root as Typst root, so ../../results/numbers.json resolves)."""
    import typst

    src = REPORTS / "paper" / "main.typ"
    out = REPORTS / "paper.pdf"
    typst.compile(str(src), output=str(out), root=str(ROOT))
    log.info("wrote %s (%.0f KB)", out, out.stat().st_size / 1024)

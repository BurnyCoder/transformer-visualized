"""Independent audit: file manifests, CPU drift check, from-scratch recomputation, validity checks.

Global context
--------------
`uv run tfviz audit` (CPU only, TFVIZ_DEVICE=cpu) re-derives the numbers that decide the preregistered
hypotheses without going through metrics.py / circuits.py / ablations.py, using a manual numpy forward
pass from the saved safetensors (audit_forward.py), and runs the post-hoc validity checks X1-X6
that reports/audit/prespec.md pre-specifies. Everything is written to results/audit/ and read back by
numbers.py, so no number in the paper or README is typed by hand.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from tfviz.paths import RESULTS

log = logging.getLogger("tfviz.audit")

AUDIT = RESULTS / "audit"  # every audit output lives here


def _sha256(path: Path) -> str:
    """SHA-256 hex digest of one file, read in 1 MiB chunks so large files do not fill memory."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):  # iter() with a sentinel stops at EOF (b"")
            h.update(chunk)
    return h.hexdigest()


def write_manifest(name: str) -> dict[str, str]:
    """Hash every file under results/ (except checkpoints and audit outputs) into results/audit/<name>.json.

    Taken before and after the audit, the two manifests show which stored results the audit changed;
    final.safetensors hashes tie the git results to the weights uploaded to Hugging Face.
    """
    skip = ("checkpoints", ".phases", "audit")  # intermediate checkpoints, phase stamps, our own outputs
    files = sorted(p for p in RESULTS.rglob("*") if p.is_file() and not any(s in p.relative_to(RESULTS).parts for s in skip))
    out = {p.relative_to(RESULTS).as_posix(): _sha256(p) for p in files}  # posix paths: same keys on every OS
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / f"{name}.json").write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
    log.info("manifest %s: %d files", name, len(out))
    return out

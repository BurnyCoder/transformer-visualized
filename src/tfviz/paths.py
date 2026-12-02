"""Canonical filesystem locations, so every phase reads and writes the same places.

Global context: results/ holds raw, regenerable outputs (data splits, oracle numbers, run metrics),
reports/ holds human-written reports and the paper, web/ the Svelte app, logs/ timestamped logs.
Paths are resolved relative to the repository root (the folder containing pyproject.toml).
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # src/tfviz/paths.py -> repository root
RESULTS = ROOT / "results"
DATA = RESULTS / "data"  # seeded held-out splits (.npz) + manifest.json with SHA-256 hashes
ORACLES = RESULTS / "oracles"  # oracle losses, fitted IH lambdas
RUNS = RESULTS / "runs"  # one folder per training/eval run: config.json, metrics.jsonl, eval.json
SUMMARY = RESULTS / "summary"  # aggregated tables across runs
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"
LOGS = ROOT / "logs"
WEB = ROOT / "web"
WEB_DATA = WEB / "src" / "data"  # generated JSON bundle consumed by the web app
WEB_FIXTURES = WEB / "tests" / "fixtures"  # float64 PyTorch caches for vitest equivalence tests
PREREG_YAML = REPORTS / "preregistration.yaml"

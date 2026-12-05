"""Tests of the preregistered decision rules in src/tfviz/analyze.py.

Global context: preregistration section 5 (reports/preregistration.yaml, `failed_runs`) says that a run with non-finite
loss counts as not passing and that no replacement seeds are drawn. These tests check that analyze.decide applies it.
"""

import json

import pytest
import yaml

from tfviz import analyze
from tfviz.paths import PREREG_YAML, RUNS


def test_loss_finite_reads_every_logged_step(tmp_path, monkeypatch):
    """A NaN at any logged step marks the run as non-finite; a run without a training log counts as finite."""
    monkeypatch.setattr(analyze, "RUNS", tmp_path)
    (tmp_path / "ok").mkdir()
    (tmp_path / "ok" / "metrics.jsonl").write_text("\n".join(json.dumps({"step": s, "loss": 1.0}) for s in (1, 2)))
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "metrics.jsonl").write_text('{"step": 1, "loss": NaN}\n{"step": 2, "loss": 1.0}\n')
    assert analyze.loss_finite("ok") and not analyze.loss_finite("bad") and analyze.loss_finite("no_log")


def test_nonfinite_run_counts_as_not_passing(monkeypatch):
    """main_s1 passes H1 (both parts); marking its loss non-finite turns its H1 seed result into a fail."""
    evals = analyze.load_evals("test")
    if "main_s1" not in evals or not (RUNS / "main_s1" / "metrics.jsonl").exists():
        pytest.skip("no local results")
    prereg = yaml.safe_load(PREREG_YAML.read_text(encoding="utf-8"))
    h1 = lambda hyps: next(h for h in hyps if h["id"] == "H1")["per_seed"]  # noqa: E731
    assert h1(analyze.decide(evals, prereg))["main_s1"]
    monkeypatch.setattr(analyze, "loss_finite", lambda rid: rid != "main_s1")
    assert not h1(analyze.decide(evals, prereg))["main_s1"]

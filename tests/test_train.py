"""Smoke tests for the training loop (src/tfviz/train.py).

Global context: full training runs are only launched after the preregistration is pushed; these tests
check the mechanics (schedule, checkpoint spacing, files written, finite losses) on a few CPU steps.
"""

import json
import math

import numpy as np

from tfviz import config as c
from tfviz import train as tr


def test_lr_schedule_warmup_and_cosine():
    t = c.TrainCfg(steps=1000, warmup=100, lr=1e-3, min_lr_frac=0.1)
    assert tr.lr_at(0, t) == 1e-3 / 100
    assert math.isclose(tr.lr_at(99, t), 1e-3)
    assert math.isclose(tr.lr_at(100, t), 1e-3)
    assert math.isclose(tr.lr_at(1000, t), 1e-4, rel_tol=1e-6)
    lrs = [tr.lr_at(s, t) for s in range(100, 1001)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))  # monotone decay after warmup


def test_checkpoint_steps_log_spaced():
    s = tr.checkpoint_steps(20_000, 40)
    assert s[0] == 0 and s[-1] == 20_000
    assert 30 <= len(s) <= 41
    gaps = np.diff(s)
    assert gaps[-1] > gaps[1]  # denser early, sparser late


def test_short_training_run_writes_outputs(tmp_path):
    spec = c.RunSpec("smoke", "test", 0, c.ArchCfg(), c.DataCfg(), c.TrainCfg(eval_every=10, n_checkpoints=5, warmup=5))
    last = tr.train_run(spec, tmp_path, device="cpu", steps=20)
    assert (tmp_path / "final.safetensors").exists()
    assert (tmp_path / "config.json").exists()
    recs = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert recs[0]["step"] == 0 and recs[-1]["step"] == 20
    assert all(np.isfinite(r["loss_A"]) for r in recs)
    assert len(list((tmp_path / "checkpoints").glob("*.safetensors"))) >= 3
    assert "prev_L0" in last and len(last["isgram_L1"]) == 2

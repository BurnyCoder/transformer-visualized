"""Tests for the preregistered pilot rule and run-spec round trips (src/tfviz/runner.py, config.py)."""

from tfviz import config as c
from tfviz import runner as r


def test_pilot_rule_prefers_standard_when_good_enough():
    val_G = {"standard": {3e-4: [0.5, 0.5, 0.5], 1e-3: [0.7, 0.7, 0.7], 3e-3: [0.7, 0.7, 0.7]}}
    ch = r.choose_from_pilot(val_G, G_ih=0.87)
    assert ch["positional_embedding_type"] == "standard" and ch["lr"] == 1e-3  # tie -> smaller lr
    assert not ch["weak_induction"]


def test_pilot_rule_falls_back_to_shortformer_then_best():
    weak = {"standard": {3e-4: [0.1] * 3, 1e-3: [0.2] * 3, 3e-3: [0.3] * 3}}
    assert r.choose_from_pilot(weak, 0.87)["weak_induction"]  # standard alone is not good enough
    both = {**weak, "shortformer": {3e-4: [0.6] * 3, 1e-3: [0.5] * 3, 3e-3: [0.4] * 3}}
    ch = r.choose_from_pilot(both, 0.87)
    assert ch["positional_embedding_type"] == "shortformer" and ch["lr"] == 3e-4
    worse = {**weak, "shortformer": {3e-4: [0.25] * 3, 1e-3: [0.2] * 3, 3e-3: [0.1] * 3}}
    ch = r.choose_from_pilot(worse, 0.87)
    assert ch["weak_induction"] and ch["positional_embedding_type"] == "standard" and ch["lr"] == 3e-3


def test_run_matrix_size_and_spec_roundtrip():
    m = c.build_run_matrix(1e-3, "standard")
    assert len(m) == 46
    groups = {g: sum(s.group == g for s in m.values()) for g in {s.group for s in m.values()}}
    assert groups == {"main": 5, "baseline": 10, "ablation": 5, "control": 5, "sensitivity": 21}
    s = m["sens_d16_s1"]
    assert r.spec_from_dict(s.to_dict()) == s
    assert c.spec_hash(s) == c.spec_hash(r.spec_from_dict(s.to_dict()))

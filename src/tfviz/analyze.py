"""Aggregate all evaluations and decide the preregistered hypotheses mechanically.

Global context
--------------
Reads every results/runs/<id>/eval_test.json plus reports/preregistration.yaml, and writes
results/summary/evidence.json (used by the web app's Evidence tab, the README and the paper) and
results/hypotheses.json. Hypothesis decisions apply exactly the thresholds and seed-count rule that were
frozen at tag prereg-v1 (supported if >= 4/5 seeds pass, falsified if <= 2/5, inconclusive at 3/5;
aggregate rules for H2 and H6). Nothing here is tuned after seeing results.
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict

import numpy as np
import yaml

from tfviz import metrics
from tfviz.paths import ORACLES, PREREG_YAML, RESULTS, RUNS, SUMMARY

log = logging.getLogger("tfviz.analyze")


def trained_on_grammar(run_id: str) -> bool:
    """False for runs trained on another task (random spans, addendum 1): their grammar evals must not be pooled."""
    p = RUNS / run_id / "config.json"
    if not p.exists():
        return True
    cfg = json.loads(p.read_text(encoding="utf-8"))
    return cfg.get("spec", cfg).get("data", {}).get("kind", "grammar") == "grammar"  # "kind" is omitted for grammar


def load_evals(split: str = "test") -> dict[str, dict]:
    """{run_id: eval dict} for every grammar-trained run with an evaluation on `split`."""
    out = {}
    for p in sorted(RUNS.glob(f"*/eval_{split}.json")):
        if trained_on_grammar(p.parent.name):  # guard: random-span runs are evaluated by induction_check.py only
            out[p.parent.name] = json.loads(p.read_text(encoding="utf-8"))
    return out


def group_of(run_id: str) -> str:
    """Run family without the seed suffix: main_s3 -> main, base_1layer_s0 -> base_1layer."""
    return re.sub(r"_s\d+$", "", run_id)


def _max_last_isgram(e: dict) -> float:
    return float(max(e["scores"]["induction_gram"][-1]))


def _max_prev(e: dict) -> float:
    return float(max(e["scores"]["prev_token"][0]))


def group_table(evals: dict[str, dict]) -> list[dict]:
    """Mean and 95% t-interval across seeds for the headline metrics of every run family."""
    groups = defaultdict(list)
    for rid, e in evals.items():
        if rid.startswith("pilot_"):
            continue
        groups[group_of(rid)].append(e)
    rows = []
    for name, es in sorted(groups.items()):
        rows.append({
            "name": name, "n": len(es),
            "G": metrics.t_interval([e["G"]["mean"] for e in es]),
            "loss_E": metrics.t_interval([e["losses"]["E"]["mean"] for e in es]),
            "loss_A": metrics.t_interval([e["losses"]["A"]["mean"] for e in es]),
            "loss_F": metrics.t_interval([e["losses"]["F"]["mean"] for e in es]),
            "loss_S1": metrics.t_interval([e["losses"]["S1"]["mean"] for e in es]),
            "isgram": metrics.t_interval([_max_last_isgram(e) for e in es]),
            "prev": metrics.t_interval([_max_prev(e) for e in es]),
            "isrand": metrics.t_interval([max(e["scores"]["induction_rand"][-1]) for e in es]),
            "ood_rand_top1": metrics.t_interval([e["ood"]["rand_second_copy_top1"] for e in es]),
            "ood_shuffled_top1": metrics.t_interval([e["ood"]["shuffled_copy_top1"] for e in es]),
        })
    return rows


def _seed_rule(passes: list[bool], n_planned: int = 5) -> str:
    """Preregistered decision rule over seeds."""
    if len(passes) < n_planned:
        return f"pending ({len(passes)}/{n_planned} seeds)"
    k = sum(passes)
    return "supported" if k >= 4 else "falsified" if k <= 2 else "inconclusive"


def loss_finite(rid: str) -> bool:
    """False if any logged training loss of the run is NaN or infinite (runs without a training log: True)."""
    p = RUNS / rid / "metrics.jsonl"
    if not p.exists():
        return True
    rows = (json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
    return all(np.isfinite(v) for r in rows for k, v in r.items() if "loss" in k and isinstance(v, (int, float)))


def decide(evals: dict[str, dict], prereg: dict) -> list[dict]:
    """Evaluate H1-H7 on the test-split evaluations.

    Per-seed rules follow preregistration section 5: "a run with non-finite loss counts as not passing; no replacement
    seeds" (reports/preregistration.yaml, failed_runs). All 71 trained runs are finite (audit 4, Y0), so this guard
    changes no current decision.
    """
    G_ih = prereg["frozen_reference_values_val"]["G_ih"]
    fam = lambda g: {rid: e for rid, e in evals.items() if group_of(rid) == g}  # noqa: E731
    fin = {rid: loss_finite(rid) for rid in evals}
    main = fam("main")
    out = []

    # H1 emergence
    p1 = {rid: fin[rid] and _max_prev(e) >= 0.4 and _max_last_isgram(e) >= 0.4 for rid, e in main.items()}
    out.append({"id": "H1", "name": "a previous-token head and an induction head emerge", "status": _seed_rule(list(p1.values())),
                "per_seed": p1, "summary": f"{sum(p1.values())}/{len(p1)} seeds: max L0 prev-token score >= 0.4 and max L1 IS_gram >= 0.4"})

    # H2 in-context gain
    gs = [e["G"]["mean"] for e in main.values()]
    if len(gs) < 5:
        st2 = f"pending ({len(gs)}/5 seeds)"
    else:
        mean_g = float(np.mean(gs))
        all_pos = all(e["G"]["ci95"][0] > 0 for e in main.values())
        st2 = "supported" if (mean_g >= 0.7 * G_ih and all_pos) else "falsified" if mean_g < 0.3 * G_ih else "inconclusive"
    out.append({"id": "H2", "name": "in-context gain G >= 0.7 x G_IH", "status": st2,
                "per_seed": {rid: e["G"]["mean"] for rid, e in main.items()},
                "summary": f"mean G = {np.mean(gs):.3f} over {len(gs)} seeds (threshold 0.7 x {G_ih:.3f} = {0.7 * G_ih:.3f})" if gs else "no runs"})

    # H3 causal necessity
    v3 = {rid: e["H3_gain_removed_by_mean_ablating_induction_head"]["mean"] for rid, e in main.items()}
    out.append({"id": "H3", "name": "mean-ablating the induction head removes >= 50% of the in-context gain",
                "status": _seed_rule([fin[r] and v >= 0.5 for r, v in v3.items()]), "per_seed": v3,
                "summary": f"gain removed per seed: {', '.join(f'{v:.2f}' for v in v3.values())}"})

    # H4 K-composition (a) largest K-comp pair is (prev head -> induction head) and (b) wire cut drop >= 50%
    p4, det4 = {}, {}
    for rid, e in main.items():
        hs = e["heads_selected_on_val"]
        K = np.array(e["circuits"]["composition"]["K"], dtype=float)
        a_ok = bool(np.nanargmax(K) == hs["prev"][1] * K.shape[1] + hs["induction"][1])
        drop = e["kwire_cut"][f"L0H{hs['prev'][1]}->L1H{hs['induction'][1]}"]["relative_drop"]
        b_ok = drop is not None and drop >= 0.5
        p4[rid] = fin[rid] and a_ok and b_ok
        det4[rid] = {"largest_K_pair_is_prev_to_induction": a_ok, "wire_cut_relative_drop": drop}
    out.append({"id": "H4", "name": "the induction head reads the previous-token head through its keys (K-composition)",
                "status": _seed_rule(list(p4.values())), "per_seed": p4, "details": det4,
                "summary": f"{sum(p4.values())}/{len(p4)} seeds pass both (a) and (b)"})

    # H5 copying OV circuit
    v5 = {}
    for rid, e in main.items():
        li, hi = e["heads_selected_on_val"]["induction"]
        v5[rid] = e["circuits"]["copying_score"][li][hi]
    out.append({"id": "H5", "name": "the induction head's OV circuit copies (copying score >= 0.7)",
                "status": _seed_rule([fin[r] and v is not None and v >= 0.7 for r, v in v5.items()]), "per_seed": v5,
                "summary": f"copying scores: {', '.join('—' if v is None else f'{v:.2f}' for v in v5.values())}"})

    # H6a two layers needed; H6b attention needed
    g1 = [e["G"]["mean"] for e in fam("base_1layer").values()]
    if len(g1) < 5 or len(gs) < 5:
        st6a = f"pending ({len(g1)}/5 one-layer, {len(gs)}/5 main seeds)"
    else:
        t1, t2 = metrics.t_interval(g1), metrics.t_interval(gs)
        sep = t1["ci95"][1] < t2["ci95"][0]
        st6a = "supported" if (t1["mean"] <= 0.5 * t2["mean"] and sep) else "falsified" if t1["mean"] > 0.8 * t2["mean"] else "inconclusive"
    out.append({"id": "H6a", "name": "two layers are needed (1-layer G <= 0.5 x 2-layer G)", "status": st6a,
                "summary": f"mean G 1-layer = {np.mean(g1):.3f} vs 2-layer {np.mean(gs):.3f}" if g1 and gs else "pending"})
    gm = [e["G"]["mean"] for e in fam("base_mlponly").values()]
    st6b = (f"pending ({len(gm)}/5 seeds)" if len(gm) < 5 else
            "supported" if abs(np.mean(gm)) <= 0.05 else "falsified" if abs(np.mean(gm)) > 0.15 else "inconclusive")
    out.append({"id": "H6b", "name": "attention is needed (|G| of the MLP-only model <= 0.05)", "status": st6b,
                "summary": f"mean G MLP-only = {np.mean(gm):.3f}" if gm else "pending"})

    # H7 data control
    p7 = {rid: fin[rid] and _max_last_isgram(e) <= 0.2 and e["G"]["mean"] <= 0.1 for rid, e in fam("ctrl_norep").items()}
    out.append({"id": "H7", "name": "no induction without repeated sentences in training", "status": _seed_rule(list(p7.values())),
                "per_seed": p7, "summary": f"{sum(p7.values())}/{len(p7)} seeds: max L1 IS_gram <= 0.2 and G <= 0.1"})
    return out


FAMILY_LABEL = {
    "ind_spans": ("random spans", "main (attention + MLP, positions in the stream)"),
    "ind_spans_attnonly_sf": ("random spans", "attention-only + shortformer (like Olsson et al. / ARENA)"),
    "gram_attnonly_sf": ("grammar", "attention-only + shortformer"),
    "gram_wide": ("grammar", "main, wider (d_model 64, d_head 32, d_mlp 128)"),
    "main": ("grammar", "main (attention + MLP, positions in the stream)"),
    "abl_attnonly": ("grammar", "attention-only, positions in the stream"),
    "handcrafted": ("hand-set", "hand-crafted"),
}


def induction_control_summary() -> list[dict] | None:
    """Per-family verdicts of the control experiment (preregistration addendum 1) from results/induction_check.json.

    A1/A2 decisions use the main study's seed rule (>= 4/5 supported, <= 2/5 falsified)."""
    p = RESULTS / "induction_check.json"
    if not p.exists():
        return None
    ic = json.loads(p.read_text(encoding="utf-8"))
    fams: dict[str, list[dict]] = defaultdict(list)
    for rid, v in ic.items():
        if rid != "split" and v:
            fams[group_of(rid)].append(v)
    rows = []
    for fam, vs in fams.items():
        data_, arch = FAMILY_LABEL.get(fam, ("?", fam))
        k = sum(v["textbook_circuit"] for v in vs)
        row = {"family": fam, "data": data_, "arch": arch, "n": len(vs), "textbook": k,
               "distributed": sum(v.get("distributed_circuit", False) for v in vs),
               "prev": float(np.mean([v["prev_score"] for v in vs])), "induction": float(np.mean([v["induction"] for v in vs])),
               "single_cut_drop": float(np.mean([v["single_head_k_cut_drop"] for v in vs if v["single_head_k_cut_drop"] is not None] or [np.nan]))}
        if fam in ("ind_spans", "ind_spans_attnonly_sf"):
            row["hypothesis"] = "A1" if fam == "ind_spans" else "A2"
            row["status"] = _seed_rule([v["textbook_circuit"] for v in vs])
        rows.append(row)
    order = list(FAMILY_LABEL)
    return sorted(rows, key=lambda r: order.index(r["family"]) if r["family"] in order else 99)


def phase_analyze(force: bool = False, **_) -> dict:
    """Write results/summary/evidence.json and results/hypotheses.json from all test evaluations."""
    from tfviz.pipeline import _write_json

    prereg = yaml.safe_load(PREREG_YAML.read_text(encoding="utf-8"))
    evals = load_evals("test")
    hyps = decide(evals, prereg)
    evidence = {
        "hypotheses": hyps,
        "groups": group_table(evals),
        "single_models": {rid: {"G": e["G"], "losses": e["losses"]} for rid, e in evals.items()
                          if rid in ("handcrafted",) or rid.startswith("random_")},
        "oracle_test": json.loads((ORACLES / "test.json").read_text(encoding="utf-8")) if (ORACLES / "test.json").exists() else None,
        "pilot": json.loads((RESULTS / "pilot.json").read_text(encoding="utf-8")) if (RESULTS / "pilot.json").exists() else None,
        "n_runs_evaluated": len(evals),
        "induction_control": induction_control_summary(),
    }
    _write_json(SUMMARY / "evidence.json", evidence)
    _write_json(RESULTS / "hypotheses.json", hyps)
    for h in hyps:
        log.info("%-4s %-14s %s", h["id"], h["status"], h["summary"])
    return evidence

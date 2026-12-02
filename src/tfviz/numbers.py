"""Single source of truth for every number quoted in the README and the paper.

Global context: `tfviz numbers` reads results/ (oracles, evaluations, evidence, pilot) and writes
results/numbers.json, a flat {key: formatted string} map. The paper (reports/paper/main.typ, via Typst's
json()) and the README (rendered from docs/README.template.md by replacing {{key}} placeholders) only
ever reference these keys, so no result is typed by hand and one command regenerates them all.
"""

from __future__ import annotations

import json
import logging
import re

from tfviz.paths import DOCS, ORACLES, RESULTS, ROOT, SUMMARY

log = logging.getLogger("tfviz.numbers")


def _f(x, nd=3) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def _ci(s: dict, nd=3) -> str:
    return f"{_f(s['mean'], nd)} [{_f(s['ci95'][0], nd)}, {_f(s['ci95'][1], nd)}]"


def collect() -> dict[str, str]:
    """Build the flat numbers map from the results files that exist."""
    n: dict[str, str] = {}
    ov = json.loads((ORACLES / "val.json").read_text(encoding="utf-8"))
    n["G_ih_val"] = _f(ov["G_ih"]["mean"])
    n["uniform_nll"] = _f(ov["uniform_nll"])
    for o in ("bigram", "bayes", "ih"):
        for m in ("E", "F", "S1", "A"):
            n[f"val_{o}_{m}"] = _f(ov["losses"][o][m]["mean"])
    n["E_per_seq"] = _f(ov["mask_positions_per_seq"]["E"], 2)
    p = RESULTS / "pilot.json"
    if p.exists():
        pilot = json.loads(p.read_text(encoding="utf-8"))
        n["pilot_lr"] = f"{pilot['choice']['lr']:g}"
        n["pilot_pos"] = pilot["choice"]["positional_embedding_type"]
        n["pilot_meanG"] = _f(pilot["choice"]["mean_val_G"])
        for pos, by_lr in pilot["val_G"].items():
            for lr, vals in by_lr.items():
                n[f"pilot_{pos}_{float(lr):g}"] = " / ".join(_f(x) for x in vals)
    hc_cfg = ROOT / "results" / "runs" / "handcrafted" / "config.json"
    if hc_cfg.exists():
        kn = json.loads(hc_cfg.read_text(encoding="utf-8"))["knobs"]
        n["hc_lam"], n["hc_sink"] = _f(kn["lam"], 2), _f(kn["sink"], 2)
        n["hc_alpha"] = ", ".join(f"{k} {_f(a, 2)}" for k, a in kn["alpha"].items())
    ic_p = RESULTS / "induction_check.json"
    if ic_p.exists():  # control experiment (preregistration addendum 1): per-family circuit verdicts
        import re as _re

        ic = json.loads(ic_p.read_text(encoding="utf-8"))
        fams: dict[str, list[dict]] = {}
        for rid, v in ic.items():
            if rid == "split" or not v:
                continue
            fams.setdefault(_re.sub(r"_s\d+$", "", rid), []).append(v)
        for fam, vs in fams.items():
            n[f"ic_{fam}_n"] = str(len(vs))
            n[f"ic_{fam}_textbook"] = str(sum(v["textbook_circuit"] for v in vs))
            n[f"ic_{fam}_distributed"] = str(sum(v.get("distributed_circuit", False) for v in vs))
            for k in ("prev_score", "prev_score_sum", "induction", "single_head_k_cut_drop", "all_layer0_k_cut_drop"):
                vals = [v[k] for v in vs if v.get(k) is not None]
                n[f"ic_{fam}_{k}"] = _f(sum(vals) / len(vals), 2) if vals else "—"
    pb = RESULTS / "exploratory_position_bigram.json"
    if pb.exists():
        n["posbigram_G"] = _f(json.loads(pb.read_text(encoding="utf-8"))["G_val"])
    ex_p = RESULTS / "exploratory.json"
    if ex_p.exists():
        ex = json.loads(ex_p.read_text(encoding="utf-8"))
        for rid, r in ex.items():
            for h, d in r["heads"].items():
                n[f"ex_{rid}_{h}_off0"] = _f(d["offset"][0], 2)
                n[f"ex_{rid}_{h}_off1"] = _f(d["offset"][1], 2)
                n[f"ex_{rid}_{h}_detS"] = _f(d["key_class"].get("DET_S", 0.0), 2)
            for h, row in r.get("input_cuts", {}).items():
                for k, val in row.items():
                    n[f"ex_{rid}_{h}_{k}"] = _f(val, 2)
            bo = r.get("behavioural_order")
            if bo:
                for k, val in bo.items():
                    n[f"ex_{rid}_order_{k}"] = "never" if val is None else (str(val) if isinstance(val, int) else _f(val))
    ev_p = SUMMARY / "evidence.json"
    if ev_p.exists():
        ev = json.loads(ev_p.read_text(encoding="utf-8"))
        for h in ev["hypotheses"]:
            n[f"{h['id']}_status"] = h["status"]
            n[f"{h['id']}_summary"] = h["summary"]
        for r in ev["groups"]:
            k = r["name"]
            n[f"{k}_n"] = str(r["n"])
            for metric in ("G", "loss_E", "loss_A", "loss_F", "loss_S1", "isgram", "prev", "isrand", "ood_rand_top1", "ood_shuffled_top1"):
                n[f"{k}_{metric}"] = _f(r[metric]["mean"])
                n[f"{k}_{metric}_ci"] = _ci(r[metric])
        for rid, s in ev.get("single_models", {}).items():
            n[f"{rid}_G"] = _ci(s["G"])
            for m in ("E", "A", "F", "S1"):
                n[f"{rid}_loss_{m}"] = _f(s["losses"][m]["mean"])
        n["n_runs_evaluated"] = str(ev["n_runs_evaluated"])
        # Seed counts that separate induction *behaviour* from the textbook *wiring* (main runs).
        mains = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "results" / "runs").glob("main_s*/eval_test.json"))]
        if mains:
            n["main_n_isgram_ge"] = str(sum(max(e["scores"]["induction_gram"][-1]) >= 0.4 for e in mains))
            n["main_n_prev_ge"] = str(sum(max(e["scores"]["prev_token"][0]) >= 0.4 for e in mains))
            n["main_n_seeds"] = str(len(mains))
    # Per-run numbers (for the experiment reports): G, losses, head scores, interventions.
    for p in sorted((ROOT / "results" / "runs").glob("*/eval_test.json")):
        rid, e = p.parent.name, json.loads(p.read_text(encoding="utf-8"))
        n[f"run_{rid}_G"] = _ci(e["G"])
        for m in ("E", "A", "F", "S1"):
            n[f"run_{rid}_loss_{m}"] = _f(e["losses"][m]["mean"])
        n[f"run_{rid}_prev"] = " / ".join(_f(x, 2) for x in e["scores"]["prev_token"][0])
        n[f"run_{rid}_isgram"] = " / ".join(_f(x, 2) for x in e["scores"]["induction_gram"][-1])
        n[f"run_{rid}_isrand"] = " / ".join(_f(x, 2) for x in e["scores"]["induction_rand"][-1])
        n[f"run_{rid}_ood_rand"] = _f(e["ood"]["rand_second_copy_top1"])
        n[f"run_{rid}_ood_shuf"] = _f(e["ood"]["shuffled_copy_top1"])
        n[f"run_{rid}_H3"] = _ci(e["H3_gain_removed_by_mean_ablating_induction_head"])
        hs = e["heads_selected_on_val"]
        n[f"run_{rid}_heads"] = f"prev L{hs['prev'][0]}H{hs['prev'][1]}, induction L{hs['induction'][0]}H{hs['induction'][1]}"
        cs = e["circuits"]["copying_score"][hs["induction"][0]][hs["induction"][1]]
        n[f"run_{rid}_copy"] = _f(cs, 2)
        if "kwire_cut" in e:
            kw = e["kwire_cut"][f"L0H{hs['prev'][1]}->L1H{hs['induction'][1]}"]["relative_drop"]
            n[f"run_{rid}_kwire"] = _f(kw, 2)
        for comp in ("L0H0", "L0H1", "MLP0", "L1H0", "L1H1", "MLP1"):
            if f"{comp}:mean" in e["ablations"]:
                n[f"run_{rid}_abl_{comp}_E"] = _f(e["ablations"][f"{comp}:mean"]["E"])
        ti = e.get("term_importance", {})
        for k, v in ti.items():
            n[f"run_{rid}_ti{k}_E"] = _f(v["E"])
    return n


# Templates rendered by `tfviz numbers` ({{key}} placeholders -> numbers; unknown keys -> "pending").
TEMPLATES = [
    (DOCS / "README.template.md", ROOT / "README.md"),
    (DOCS / "templates" / "experiments.template.md", ROOT / "reports" / "experiments" / "experiments.md"),
]


def render_readme(n: dict[str, str]) -> None:
    """Render every template in TEMPLATES (README.md, the experiment summary, ...)."""
    for tpl, out_path in TEMPLATES:
        if not tpl.exists():
            continue
        text = tpl.read_text(encoding="utf-8")
        out = re.sub(r"\{\{(\w+)\}\}", lambda m: n.get(m.group(1), "pending"), text)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out, encoding="utf-8", newline="\n")
        log.info("rendered %s (%d keys available)", out_path.name, len(n))


def phase_numbers(force: bool = False, **_) -> dict[str, str]:
    """Write results/numbers.json and re-render the README."""
    from tfviz.pipeline import _write_json

    n = collect()
    _write_json(RESULTS / "numbers.json", n)
    render_readme(n)
    return n

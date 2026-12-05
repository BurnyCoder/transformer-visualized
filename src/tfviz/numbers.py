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
    """Fixed-point string; a value that rounds to zero is written without a sign ("-0.000" -> "0.000")."""
    if x is None:
        return "—"
    s = f"{x:.{nd}f}"
    return s[1:] if s.startswith("-") and float(s) == 0.0 else s


def _mean(v) -> float:
    return sum(v) / len(v)


def _lst(v, nd=2) -> str:
    """Per-seed list, e.g. '0.43, 0.74, 0.73'."""
    return ", ".join(_f(x, nd) for x in v)


def collect_audit(n: dict[str, str]) -> None:
    """Keys from the independent audit (results/audit/*.json, written by `tfviz audit`); prefix `au_`."""
    A = RESULTS / "audit"
    if (A / "links.json").exists():  # written by scripts/check_links.py (external-link audit)
        lk = json.loads((A / "links.json").read_text(encoding="utf-8"))
        n["links_n"], n["links_ok"] = str(lk["n_urls"]), str(lk["ok"])
        n["links_refused"], n["links_broken"] = str(lk["refused"]), str(lk["broken"])
        n["anchors_n"], n["anchors_ok"] = str(lk["anchors_checked"]), str(lk["anchors_found"])
    if (A / "cpu_drift.json").exists():
        d = json.loads((A / "cpu_drift.json").read_text(encoding="utf-8"))
        n["au_cpu_drift_max"] = f"{max(d['val']['max_abs'], d['test']['max_abs']):.1e}"
        n["au_cpu_drift_pass"] = "passed" if d["pass"] else "FAILED"
    if (A / "bootstrap_check.json").exists():
        b = json.loads((A / "bootstrap_check.json").read_text(encoding="utf-8"))
        n["au_boot_diff"] = f"{b['max_abs_endpoint_diff']:.0e}"
    if (A / "recompute.json").exists():
        r = json.loads((A / "recompute.json").read_text(encoding="utf-8"))
        n["au_splits_ok"] = f"{sum(r['splits'].values())}/{len(r['splits'])}"
        vr = r["val_reference"]
        for k in ("L_E_bigram", "L_E_bayes", "L_E_ih", "G_ih"):
            n[f"au_val_{k}"] = _f(vr[k], 4)
        n["test_G_ih"] = _f(r["test_reference"]["G_ih"])
        n["au_bruteforce_diff"] = f"{r['bayes_bruteforce_max_abs_diff']:.0e}"
        n["au_max_point_diff"] = f"{max(d['max_abs_point'] for d in r['run_diffs'].values()):.0e}"
        n["au_heads_equal"] = f"{sum(d['heads_equal'] for d in r['run_diffs'].values())}/{len(r['run_diffs'])}"
        n["au_hyp_agree"] = "agree" if r["hypotheses_agree"] else "DISAGREE"
        n["au_n_runs"] = str(len(r["run_diffs"]))
        for a in ("A1", "A2"):
            n[f"au_{a}_status"] = r["A_recomputed"][a]
            n[f"{a}_split_half"] = r["A_split_half"][a]
        for fam, short in (("ind_spans", "a1"), ("ind_spans_attnonly_sf", "a2")):
            rs = [r["addendum"][f"{fam}_s{s}"] for s in range(5)]
            n[f"{short}_textbook_k"] = str(sum(x["full"]["textbook_circuit"] for x in rs))
            n[f"{short}_split_half_k"] = str(sum(x["split_half"]["textbook_circuit"] for x in rs))
            for k in ("prev_score", "induction", "single_head_k_cut_drop", "copy_top1", "copy_loss",
                      "single_head_q_cut_drop", "all_layer0_k_cut_drop", "all_layer0_q_cut_drop"):
                n[f"{short}_{k}_seeds"] = _lst([x["full"][k] for x in rs])
                n[f"{short}_{k}"] = _f(_mean([x["full"][k] for x in rs]), 2)
                for s, x in enumerate(rs):
                    n[f"{short}_s{s}_{k}"] = _f(x["full"][k], 2)
    if not (A / "checks.json").exists():
        return
    c = json.loads((A / "checks.json").read_text(encoding="utf-8"))
    x1 = c["X1"]
    n["x1_frac_amb"] = f"{100 * x1['frac_E_ambiguous']:.0f}%"
    for o in ("class", "ih"):
        n[f"x1_{o}_G_E"], n[f"x1_{o}_G_amb"] = _f(x1["oracles"][o]["G_E"]), _f(x1["oracles"][o]["G_amb"])
    for fam in ("main", "base_1layer", "abl_attnonly"):
        rs = [x1["runs"][f"{fam}_s{s}"] for s in range(5)]
        for k in ("G_E", "G_amb", "stat"):
            n[f"x1_{fam}_{k}"] = _f(_mean([x[k] for x in rs]))
            n[f"x1_{fam}_{k}_seeds"] = _lst([x[k] for x in rs], 3)
    hc = x1["runs"]["handcrafted"]
    n["x1_hc_G_E"], n["x1_hc_G_amb"], n["x1_hc_stat"] = _f(hc["G_E"]), _f(hc["G_amb"]), _f(hc["stat"])
    n["x1_stat_diff_seeds"] = _lst(x1["main_minus_1layer_stat"], 3)
    n["x1_stat_diff_k"] = str(sum(d >= 0.10 for d in x1["main_minus_1layer_stat"]))
    n["x1_wording"] = "induction-style attention" if x1["wording_induction_style"] else "attention to class-appropriate earlier words"
    n["x1_targets_outside"] = str(sum(x["targets_outside_candidates"] for x in x1["runs"].values()))
    x2 = c["X2"]
    for k in ("eig_raw", "eig_effective", "top5_raw", "top5_effective"):
        n[f"x2_{k}_seeds"] = _lst([x2[f"main_s{s}"][k] for s in range(5)])
        n[f"x2_hc_{k}"] = _f(x2["handcrafted"][k], 2)
    n["x2_eff_k"] = str(sum(x2[f"main_s{s}"]["eig_effective"] >= 0.7 for s in range(5)))
    x3 = c["X3"]
    for k, v in x3["summary"].items():
        if "drops" in v:
            n[f"x3_{k}_seeds"] = _lst(v["drops"])
            n[f"x3_{k}_min"] = _f(v["min"], 2)
            n[f"x3_{k}_every"] = "yes" if v["every_seed_ge_0.5"] else "no"
        else:
            n[f"x3_{k}_n"] = str(v["n"])
    x4 = c["X4"]
    for fam, short in (("ind_spans", "a1"), ("ind_spans_attnonly_sf", "a2")):
        n[f"x4_{short}_rho_seeds"] = _lst([x4[f"{fam}_s{s}"]["partial_spearman_mass_distance"] for s in range(5)])
        n[f"x4_{short}_dup_max_seeds"] = _lst([max(h["duplicate"] for h in x4[f"{fam}_s{s}"]["layer0"].values()) for s in range(5)])
        for s in range(5):
            n[f"x4_{short}_s{s}_dup_max"] = _f(max(h["duplicate"] for h in x4[f"{fam}_s{s}"]["layer0"].values()), 2)
        n[f"x4_{short}_off1_max_seeds"] = _lst([max(h["offset"][1] for h in x4[f"{fam}_s{s}"]["layer0"].values()) for s in range(5)])
        n[f"x4_{short}_off0_max_seeds"] = _lst([max(h["offset"][0] for h in x4[f"{fam}_s{s}"]["layer0"].values()) for s in range(5)])
        n[f"x4_{short}_rho_ci_seeds"] = "; ".join(f"[{lo:.2f}, {hi:.2f}]" for lo, hi in (x4[f"{fam}_s{s}"]["ci95"] for s in range(5)))
        # Post hoc, chosen after seeing spans_distance_check.png: unweighted mean induction mass over distances 3-9
        # and over distances >= 12 (two A2 seeds attend only inside a band of distances).
        mm = [x4[f"{fam}_s{s}"]["mean_mass_by_distance"] for s in range(5)]
        n[f"x4_{short}_mass_mid_seeds"] = _lst([_mean([m[k] for k in m if 3 <= int(k) <= 9]) for m in mm])
        n[f"x4_{short}_mass_far_seeds"] = _lst([_mean([m[k] for k in m if int(k) >= 12]) for m in mm])
    for fam, v in c["X5"]["by_family"].items():
        for k in ("n", "H1", "H4a", "H4b", "H5", "textbook_on_grammar"):
            n[f"x5_{fam}_{k}"] = str(v[k])
        if v.get("G_minus_main_paired"):
            n[f"x5_{fam}_dG_seeds"] = _lst(v["G_minus_main_paired"], 3)
    for k in ("H1", "H4a", "H4b", "H5", "textbook_on_grammar"):
        pr = c["X5"]["per_run"]
        n[f"x5_textbook_runs" if k == "textbook_on_grammar" else f"x5_{k}_runs"] = ", ".join(
            sorted(rid for rid, v in pr.items() if v[k] and rid.startswith("sens_"))) or "none"
    n["x6_bayes_rand"], n["x6_bayes_shuffled"] = _f(c["X6"]["bayes_top1_rand"]), _f(c["X6"]["bayes_top1_shuffled"])
    l0 = c["layer0_isgram"]
    for fam in ("main", "abl_attnonly", "gram_attnonly_sf", "gram_wide"):
        v = [x for rid, x in l0.items() if rid.rsplit("_s", 1)[0] == fam]
        if v:
            n[f"l0_isgram_{fam}"] = f"{min(v):.2f}–{max(v):.2f}"
    v = list(l0.values())
    n["l0_isgram_range"] = f"{min(v):.2f}–{max(v):.2f}"


def collect_data_facts(n: dict[str, str]) -> None:
    """Facts about the grammar and the test split (sentence counts per context, vocabulary), from code and data."""
    import numpy as np

    from tfviz import grammar as g

    t = g.sentence_table()
    n["n_sentence_types"] = f"{len(t.lengths):,}"
    n["sent_len_mean"] = _f(float((t.lengths * t.probs).sum()), 1)
    n["n_words"] = str(sum(len(g.CLASS_TOKENS[i]) for i, c in enumerate(g.CLASSES) if c not in ("BOS", "END")))
    n["n_word_classes"] = str(sum(c not in ("BOS", "END") for c in g.CLASSES))
    p = RESULTS / "data" / "test.npz"
    if p.exists():
        tok = np.load(p)["tokens"]
        ends = (tok == g.END).sum(1)
        started = ends + (tok[:, -1] != g.END)
        n["sents_completed_mean"] = _f(float(ends.mean()), 1)
        n["sents_started_mean"] = _f(float(started.mean()), 1)
        n["sents_started_max"] = str(int(started.max()))


def collect_run_counts(n: dict[str, str]) -> None:
    """How many runs of each kind exist on disk (configs), so no run count is typed by hand."""
    from collections import Counter

    cnt: Counter = Counter()
    for p in (RESULTS / "runs").glob("*/config.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        cnt[d["spec"]["group"] if "spec" in d else d.get("group", "?")] += 1
    for k, v in cnt.items():
        n[f"runs_{k}"] = str(v)
    prereg = sum(cnt[k] for k in ("main", "baseline", "ablation", "control", "sensitivity"))
    n["runs_prereg_trained"] = str(prereg)
    n["runs_trained_total"] = str(prereg + cnt["addendum1"])
    n["runs_trained_with_pilot"] = str(prereg + cnt["addendum1"] + cnt["pilot"])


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
    # previous-token score of uniform causal attention over a 24-token context (positions t = 1..23 attend to t + 1 keys)
    n["uniform_prev"] = _f(sum(1.0 / (t + 1) for t in range(1, 24)) / 23, 2)
    ot = ORACLES / "test.json"  # test-split oracles (IH lambda fitted on val): descriptive rows next to the test models
    if ot.exists():
        tv = json.loads(ot.read_text(encoding="utf-8"))
        for o in ("bigram", "bayes", "ih"):
            for m in ("E", "F", "S1", "A"):
                n[f"test_{o}_{m}"] = _f(tv["losses"][o][m]["mean"])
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
        pbj = json.loads(pb.read_text(encoding="utf-8"))
        n["posbigram_G"] = _f(pbj["G_val"])
        if "G_test" in pbj:  # written since audit 4 (Y8)
            n["posbigram_G_test"] = _f(pbj["G_test"])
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
        for row in ev.get("induction_control") or []:  # addendum-1 decisions (analyze.induction_control_summary)
            if "hypothesis" in row:
                n[f"{row['hypothesis']}_status"] = row["status"]
        # Seed counts that separate induction *behaviour* from the textbook *wiring* (main runs).
        mains = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "results" / "runs").glob("main_s*/eval_test.json"))]
        if mains:
            n["main_n_isgram_ge"] = str(sum(max(e["scores"]["induction_gram"][-1]) >= 0.4 for e in mains))
            n["main_n_prev_ge"] = str(sum(max(e["scores"]["prev_token"][0]) >= 0.4 for e in mains))
            n["main_n_seeds"] = str(len(mains))
    # Per-run numbers (for the experiment reports): G, losses, head scores, interventions (grammar-trained runs only).
    from tfviz.analyze import load_evals

    for rid, e in load_evals("test").items():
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
    collect_audit(n)
    collect_data_facts(n)
    collect_run_counts(n)
    return n


# Templates rendered by `tfviz numbers` ({{key}} placeholders -> numbers; unknown keys -> "pending").
TEMPLATES = [
    (DOCS / "README.template.md", ROOT / "README.md"),
    (DOCS / "templates" / "experiments.template.md", ROOT / "reports" / "experiments" / "experiments.md"),
    (DOCS / "templates" / "summary.template.md", ROOT / "reports" / "summary.md"),
    (DOCS / "templates" / "review-3.template.md", ROOT / "reports" / "reviews" / "review-3.md"),
    (DOCS / "templates" / "addendum-1-outcome.template.md", ROOT / "reports" / "preregistration-addendum-1-outcome.md"),
    (DOCS / "templates" / "exp04-sensitivity.template.md", ROOT / "reports" / "experiments" / "04-sensitivity" / "experiment.md"),
    (DOCS / "templates" / "exp05-addendum1.template.md", ROOT / "reports" / "experiments" / "05-addendum1" / "experiment.md"),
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

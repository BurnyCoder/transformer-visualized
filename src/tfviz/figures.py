"""All figures for the paper and README, generated from results/ files only (one command: `tfviz figures`).

Global context: every plotted number is read from results/runs/*/metrics.jsonl, eval_test.json or
results/summary/evidence.json. Figures follow the project's chart rules: one y-axis per chart, thin marks,
direct labels, error bars as 95% intervals, the same component colours as the web app.
"""

from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from tfviz import grammar as g  # noqa: E402
from tfviz.paths import ORACLES, REPORTS, RESULTS, RUNS, SUMMARY  # noqa: E402

log = logging.getLogger("tfviz.figures")
FIG = REPORTS / "paper" / "figures"
COL = {"embed": "#52514e", "L0H0": "#eb6834", "L0H1": "#6250d6", "MLP0": "#008300", "L1H0": "#e87ba4", "L1H1": "#eda100", "MLP1": "#1baf7a"}
INK, INK2, RULE = "#10131a", "#52514e", "#e1e0d9"
GROUP_LABEL = {
    "main": "2-layer (main)", "abl_attnonly": "attention-only 2-layer", "base_1layer": "1-layer", "base_mlponly": "MLP-only (no attention)",
    "ctrl_norep": "trained without repeats", "random": "untrained", "handcrafted": "hand-crafted",
    "sens_lrlow": "lr ÷3", "sens_lrhigh": "lr ×3", "sens_d16": "d_model 16", "sens_d64": "d_model 64", "sens_shortformer": "shortformer positions",
    "sens_standard": "standard positions", "sens_prep025": "p_rep 0.25 (train)", "sens_prep075": "p_rep 0.75 (train)",
    "gram_attnonly_sf": "attention-only + shortformer", "gram_wide": "wider (d_model 64, d_head 32)",
}
UNIFORM_PREV = float(np.mean([1.0 / (t + 1) for t in range(1, 24)]))  # prev score of uniform causal attention, T = 24


def _style() -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.grid": True, "grid.color": RULE, "grid.linewidth": 0.6, "figure.dpi": 150, "savefig.bbox": "tight"})


def _save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    log.info("figure %s", name)


def _metrics(run_id: str) -> list[dict]:
    p = RUNS / run_id / "metrics.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def fig_training(main_ids: list[str], oracle: dict, groups: list[dict]) -> None:
    """Validation G and head scores over training, every main seed (seed 0 bold), with reference lines."""
    ref = {r["name"]: r for r in groups}
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    for rid in main_ids:
        m = [r for r in _metrics(rid) if r["step"] > 0]
        if not m:
            continue
        st = np.array([r["step"] for r in m])
        lw, a = (1.8, 1.0) if rid.endswith("_s0") else (0.9, 0.55)
        axes[0].plot(st, [r["G"] for r in m], color=INK, lw=lw, alpha=a)
        axes[1].plot(st, [max(r["prev_L0"]) for r in m], color=COL["L0H0"], lw=lw, alpha=a)
        axes[2].plot(st, [max(r["isgram_L1"]) for r in m], color=COL["L1H0"], lw=lw, alpha=a)
    for ax, t in zip(axes, ["gain fraction G (val)", "best L0 previous-token score", "best L1 induction score (IS_gram)"]):
        ax.set_xscale("log"); ax.set_xlabel("training step"); ax.set_title(t, fontsize=9, loc="left"); ax.set_ylim(-0.02, 1.02)
    # G starts far below 0 (an untrained model is worse than the bigram oracle); show the whole range, 0 marked.
    g_all = [r["G"] for rid in main_ids for r in _metrics(rid) if r["step"] > 0]
    axes[0].set_ylim(min(-0.05, min(g_all, default=0.0) - 0.05), 1.05)
    axes[0].axhline(0, color=INK2, lw=0.8)
    axes[0].axhline(oracle["G_ih"]["mean"], color=INK2, ls="--", lw=0.8)
    axes[0].annotate("1-word induction oracle", (0.02, oracle["G_ih"]["mean"]), xycoords=("axes fraction", "data"),
                     xytext=(0, -9), textcoords="offset points", color=INK2, fontsize=7)
    refs = [(axes[1], UNIFORM_PREV, "uniform attention"), (axes[1], 0.4, "H1 threshold 0.4"), (axes[2], 0.4, "H1 threshold 0.4")]
    if "random" in ref:
        refs.append((axes[2], ref["random"]["isgram"]["mean"], "untrained"))
    if "base_1layer" in ref:
        refs.append((axes[2], ref["base_1layer"]["isgram"]["mean"], "1-layer models (no layer-to-layer composition)"))
    for ax, y, lab in refs:
        ax.axhline(y, color=INK2, ls=":" if "threshold" in lab else "--", lw=0.8)
        ax.annotate(lab, (0.02, y), xycoords=("axes fraction", "data"), xytext=(0, 2), textcoords="offset points", color=INK2, fontsize=6.5)
    _save(fig, "training_curves")


def _dot_rows(ax, rows: list[dict], evals: dict, label_values: bool = True, show_n: bool = False) -> None:
    """One row per family: 95% t-interval (bar), seed dots, mean (large dot); main highlighted; y tick = family label."""
    for i, r in enumerate(rows):
        lo, hi = r["G"]["ci95"]
        ax.plot([lo, hi], [i, i], color=INK2, lw=2, solid_capstyle="round")
        seeds = [e["G"]["mean"] for rid, e in evals.items() if rid.rsplit("_s", 1)[0] == r["name"] or rid == r["name"]]
        ax.scatter(seeds, [i] * len(seeds), s=14, color=INK2, alpha=0.6, zorder=3)
        ax.scatter([r["G"]["mean"]], [i], s=36, color=COL["L1H0"] if r["name"] == "main" else INK, zorder=4)
        if label_values:
            x0, x1 = ax.get_xlim()
            txt = f"{r['G']['mean']:.3f}" + (f" (n={r['n']})" if show_n else "")
            ax.text(max(hi, max(seeds, default=hi)) + 0.02 * (x1 - x0), i, txt, va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(rows)), [GROUP_LABEL.get(r["name"], r["name"]) for r in rows])


def fig_groups(groups: list[dict], evals: dict) -> None:
    """G per run family on test. Left: full range (untrained models are far below 0). Right: zoom on G >= 0.8."""
    rows = sorted([r for r in groups if not r["name"].startswith("sens_")], key=lambda r: r["G"]["mean"])
    # constrained layout keeps panel (b)'s tick labels out of panel (a) and the shared caption below both x labels
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 0.36 * len(rows) + 1.2), layout="constrained")
    a1.set_xlim(min(-0.1, min(r["G"]["ci95"][0] for r in rows) - 0.1), 1.1)
    _dot_rows(a1, rows, evals, label_values=False)
    a1.axvline(0, color=INK2, lw=0.8)
    a1.set_xlabel("G on test, full range")
    top = [r for r in rows if r["G"]["mean"] >= 0.8]
    # the right edge follows the widest interval: with n = 3 seeds a t-interval of G can pass 1 (audit 4, Y6)
    a2.set_xlim(0.8, max(1.03, max(r["G"]["ci95"][1] for r in top) + 0.01))
    _dot_rows(a2, top, evals, show_n=True)
    a2.set_xlabel("G on test, zoom: x-axis starts at 0.8")
    for ax, t in ((a1, "(a) all families"), (a2, "(b) families with G >= 0.8")):
        ax.set_title(t, fontsize=9, loc="left")
    fig.supxlabel("gain fraction G (0 = bigram oracle, 1 = Bayes-optimal); dots = seeds, bar = 95% t-interval over seeds"
                  " (n per family in panel b)", fontsize=8)
    _save(fig, "gain_by_group")


def fig_sensitivity(groups: list[dict], main: dict | None, evals: dict) -> None:
    """G of the sensitivity variants next to the main configuration."""
    rows = [r for r in groups if r["name"].startswith("sens_")] + ([main] if main else [])
    if len(rows) < 2:  # keep the paper buildable before the sensitivity runs exist
        fig, ax = plt.subplots(figsize=(6.2, 1.2))
        ax.axis("off")
        ax.text(0.5, 0.5, "sensitivity runs pending", ha="center", va="center", color=INK2)
        _save(fig, "sensitivity")
        return
    rows.sort(key=lambda r: r["G"]["mean"])
    fig, ax = plt.subplots(figsize=(6.6, 0.35 * len(rows) + 0.8))
    ax.set_xlim(min(r["G"]["ci95"][0] for r in rows) - 0.01, max(1.03, max(r["G"]["ci95"][1] for r in rows) + 0.01))
    _dot_rows(ax, rows, evals, show_n=True)
    ax.set_xlabel("gain fraction G on test (dots = seeds; bar = 95% t-interval; x-axis does not start at 0)")
    _save(fig, "sensitivity")


def fig_ablations(evals: dict) -> None:
    """Per-component mean-ablation effect on the copy-position loss L_E, main seeds."""
    main = {rid: e for rid, e in evals.items() if rid.startswith("main_s")}
    if not main:
        return
    comps = ["L0H0", "L0H1", "MLP0", "L1H0", "L1H1", "MLP1"]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    for j, comp in enumerate(comps):
        d = [e["ablations"][f"{comp}:mean"]["E"] - e["losses"]["E"]["mean"] for e in main.values()]
        ax.bar(j, np.mean(d), color=COL[comp], width=0.6)
        ax.scatter([j] * len(d), d, s=10, color=INK, zorder=3)
    ax.set_xticks(range(len(comps)), comps)
    ax.set_ylabel("increase in L_E (nats)")
    ax.set_title("Mean-ablating one component (bars: mean over seeds; dots: seeds)", fontsize=9, loc="left")
    ax.axhline(0, color=INK2, lw=0.8)
    _save(fig, "ablations")


def fig_attention(example_tokens: list[int], models: list[str]) -> None:
    """Attention patterns of all four heads on one repeated-sentence example, for each model."""
    from tfviz.model import model_from_weights
    from tfviz.export_web import _arch_of

    models = [m for m in models if (RUNS / m / "final.safetensors").exists()]
    if not models:
        return
    labels = [g.VOCAB[t] for t in example_tokens]
    fig, axes = plt.subplots(len(models), 4, figsize=(11, 2.9 * len(models)), squeeze=False)
    for i, mid in enumerate(models):
        model = model_from_weights(_arch_of(mid), RUNS / mid / "final.safetensors", device="cpu")
        _, cache = model.run_with_cache(torch.tensor([example_tokens]))
        for l in range(2):
            for h in range(2):
                ax = axes[i][l * 2 + h]
                pat = cache[f"blocks.{l}.attn.hook_pattern"][0, h].numpy()
                ax.imshow(pat, cmap="Blues", vmin=0, vmax=1)
                ax.set_title(f"{GROUP_LABEL.get(mid, mid) if mid != 'main_s0' else 'trained (seed 0)'}: L{l}H{h}", fontsize=8, loc="left")
                ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=5)
                ax.set_yticks(range(len(labels)), labels, fontsize=5)
                ax.grid(False)
    _save(fig, "attention_patterns")


def fig_term_importance(evals: dict) -> None:
    """Loss on E when keeping only paths up to a given order (frozen patterns and gates): every main seed + hand-crafted."""
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    for rid in sorted(r for r in evals if r.startswith("main_s")) + ["handcrafted"]:
        if rid not in evals:
            continue
        ti = evals[rid]["term_importance"]
        k = sorted(int(x) for x in ti)
        hand = rid == "handcrafted"
        ax.plot(k, [ti[str(x)]["E"] for x in k], marker="o", ms=3, lw=1.6 if hand or rid.endswith("_s0") else 0.9,
                color=INK if hand else COL["L1H0"], alpha=1.0 if hand or rid.endswith("_s0") else 0.6,
                label="hand-crafted" if hand else ("trained, seed 0 (others thin)" if rid.endswith("_s0") else None))
    ax.set_xticks(range(0, 5))
    ax.set_xlabel("maximum path order kept (0 = direct path only)")
    ax.set_ylabel("loss on E (nats)")
    ax.set_title("Truncated path expansion (first 2,000 test sequences)", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    _save(fig, "term_importance")


def fig_class_lookup(checks: dict) -> None:
    """Audit check X1: G on all copy positions (E) vs ambiguous ones (E_amb), and the candidate statistic per seed."""
    x1 = checks["X1"]
    fams = [("main", "2-layer (main)"), ("abl_attnonly", "attention-only 2-layer"), ("base_1layer", "1-layer")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.0), gridspec_kw={"width_ratios": [1.5, 1]})
    rows = [("Bayes-optimal", [1.0], [1.0]), ("1-word induction oracle", [x1["oracles"]["ih"]["G_E"]], [x1["oracles"]["ih"]["G_amb"]]),
            ("class-successor oracle", [x1["oracles"]["class"]["G_E"]], [x1["oracles"]["class"]["G_amb"]])]
    rows += [(lab, [x1["runs"][f"{f}_s{s}"]["G_E"] for s in range(5)], [x1["runs"][f"{f}_s{s}"]["G_amb"] for s in range(5)]) for f, lab in fams]
    rows.append(("hand-crafted", [x1["runs"]["handcrafted"]["G_E"]], [x1["runs"]["handcrafted"]["G_amb"]]))
    for i, (lab, ge, ga) in enumerate(rows):
        a1.scatter(ge, [i + 0.12] * len(ge), s=14, color=INK2, label="all copy positions E" if i == 0 else None)
        a1.scatter(ga, [i - 0.12] * len(ga), s=14, color=COL["L1H0"], label="ambiguous copy positions E_amb" if i == 0 else None)
    a1.set_yticks(range(len(rows)), [r[0] for r in rows])
    a1.axvline(0, color=INK2, lw=0.8)
    a1.set_xlabel("gain fraction G on test (dots = seeds)")
    a1.set_title(f"(a) E_amb = {100 * x1['frac_E_ambiguous']:.0f}% of E: >= 2 grammatical candidates in context", fontsize=8.5, loc="left")
    a1.legend(fontsize=7, frameon=False, loc="lower left")
    for s in range(5):
        a2.plot([0, 1], [x1["runs"][f"base_1layer_s{s}"]["stat"], x1["runs"][f"main_s{s}"]["stat"]], color=INK2, lw=0.9, marker="o", ms=4)
    a2.axhline(0, color=INK2, lw=0.8)
    a2.set_xticks([0, 1], ["1-layer", "2-layer (main)"])
    a2.set_xlim(-0.3, 1.3)
    a2.set_ylabel("A(T)/A(C) - |T|/|C| on E_amb")
    a2.set_title("(b) preference for induction targets among candidates\n(lines = same seed)", fontsize=8.5, loc="left")
    _save(fig, "class_lookup_check")


def fig_spans_distance(checks: dict) -> None:
    """Audit check X4: induction mass vs distance to the nearest target, random-span models (A1 vs A2 families)."""
    x4 = checks["X4"]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    for fam, col, lab in (("ind_spans", COL["L1H0"], "main architecture (A1)"), ("ind_spans_attnonly_sf", COL["L0H1"], "attention-only + shortformer (A2)")):
        for s in range(5):
            r = x4[f"{fam}_s{s}"]
            d = sorted(int(k) for k in r["mean_mass_by_distance"])
            ax.plot(d, [r["mean_mass_by_distance"][str(k)] for k in d], color=col, lw=1, alpha=0.8, marker="o", ms=2.5,
                    label=lab if s == 0 else None)
    ax.set_xlabel("distance from the query to its nearest induction target (positions)")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))  # distances are whole positions
    ax.set_ylabel("induction mass")
    ax.set_ylim(0, 1)
    ax.set_title("Held-out random spans, copy positions (one line per seed)", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    _save(fig, "spans_distance_check")


def fig_examples(models: list[str], prompts: list[list[int]]) -> None:
    """Greedy continuations of each model for a few prompts (output examples), as a text figure."""
    from tfviz.model import model_from_weights
    from tfviz.export_web import _arch_of

    models = [m for m in models if (RUNS / m / "final.safetensors").exists()]
    lines = []
    for p in prompts:
        lines.append(("prompt", " ".join(g.VOCAB[t] for t in p[1:])))
        for mid in models:
            model = model_from_weights(_arch_of(mid), RUNS / mid / "final.safetensors", device="cpu")
            toks = list(p)
            with torch.no_grad():
                while len(toks) < 24:
                    toks.append(int(model(torch.tensor([toks]))[0, -1].argmax()))
            lines.append((GROUP_LABEL.get(mid, mid) if mid != "main_s0" else "trained (seed 0)", "… " + " ".join(g.VOCAB[t] for t in toks[len(p):])))
        lines.append(("", ""))
    fig, ax = plt.subplots(figsize=(10, 0.24 * len(lines) + 0.3))
    ax.axis("off")
    for i, (who, txt) in enumerate(lines):
        ax.text(0.0, 1 - i / len(lines), who, fontsize=8, fontweight="bold" if who == "prompt" else "normal", color=INK2, va="top", transform=ax.transAxes)
        ax.text(0.2, 1 - i / len(lines), txt, fontsize=8, color=INK, va="top", family="monospace", transform=ax.transAxes)
    _save(fig, "output_examples")


def phase_figures(force: bool = False, **_) -> None:
    """Regenerate every figure from the results files."""
    _style()
    ev = json.loads((SUMMARY / "evidence.json").read_text(encoding="utf-8"))
    oracle = json.loads((ORACLES / "val.json").read_text(encoding="utf-8"))
    from tfviz.analyze import load_evals

    evals = load_evals("test")
    main_ids = sorted(r for r in evals if r.startswith("main_s"))
    groups = ev["groups"]
    fig_training(main_ids, oracle, groups)
    fig_groups(groups, evals)
    fig_sensitivity(groups, next((r for r in groups if r["name"] == "main"), None), evals)
    fig_ablations(evals)
    ex = [g.BOS] + g.encode("the big cat sat on my rug . a dog ran . the big cat sat on my rug .")
    fig_attention(ex[:24], ["main_s0", "handcrafted", "random_s0"])
    fig_term_importance(evals)
    prompts = [[g.BOS] + g.encode("the big cat sat on my rug . a dog ran . the big cat"),
               [g.BOS] + g.encode("a small fox hid under your box . the"),
               [g.BOS] + g.encode("fox my under happy log sat . fox my")]
    fig_examples(["main_s0", "handcrafted", "base_1layer_s0", "ctrl_norep_s0", "random_s0"], prompts)
    checks_p = RESULTS / "audit" / "checks.json"
    if checks_p.exists():  # audit figures (results/audit/checks.json, written by `tfviz audit`)
        checks = json.loads(checks_p.read_text(encoding="utf-8"))
        fig_class_lookup(checks)
        fig_spans_distance(checks)

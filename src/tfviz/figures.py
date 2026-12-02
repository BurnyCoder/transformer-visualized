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

from tfviz import config as c  # noqa: E402
from tfviz import grammar as g  # noqa: E402
from tfviz.paths import ORACLES, REPORTS, RUNS, SUMMARY  # noqa: E402

log = logging.getLogger("tfviz.figures")
FIG = REPORTS / "paper" / "figures"
COL = {"embed": "#52514e", "L0H0": "#eb6834", "L0H1": "#6250d6", "MLP0": "#008300", "L1H0": "#e87ba4", "L1H1": "#eda100", "MLP1": "#1baf7a"}
INK, INK2, RULE = "#10131a", "#52514e", "#e1e0d9"
GROUP_LABEL = {
    "main": "2-layer (main)", "abl_attnonly": "attention-only 2-layer", "base_1layer": "1-layer", "base_mlponly": "MLP-only (no attention)",
    "ctrl_norep": "trained without repeats", "random": "untrained", "handcrafted": "hand-crafted",
    "sens_lrlow": "lr ÷3", "sens_lrhigh": "lr ×3", "sens_d16": "d_model 16", "sens_d64": "d_model 64", "sens_shortformer": "shortformer positions",
    "sens_standard": "standard positions", "sens_prep025": "p_rep 0.25 (train)", "sens_prep075": "p_rep 0.75 (train)",
}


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


def fig_training(main_ids: list[str], oracle: dict) -> None:
    """Validation G and head scores over training, every main seed (seed 0 bold)."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
    for rid in main_ids:
        m = [r for r in _metrics(rid) if r["step"] > 0]
        if not m:
            continue
        st = np.array([r["step"] for r in m])
        lw, a = (1.8, 1.0) if rid.endswith("_s0") else (0.9, 0.55)
        axes[0].plot(st, [r["G"] for r in m], color=INK, lw=lw, alpha=a)
        axes[1].plot(st, [max(r["prev_L0"]) for r in m], color=COL["L0H0"], lw=lw, alpha=a)
        axes[2].plot(st, [max(r["isgram_L1"]) for r in m], color=COL["L1H0"], lw=lw, alpha=a)
    axes[0].axhline(oracle["G_ih"]["mean"], color=INK2, ls="--", lw=0.8)
    axes[0].text(1.2, oracle["G_ih"]["mean"] + 0.02, "1-word-copying oracle", color=INK2, fontsize=7)
    for ax, t in zip(axes, ["gain fraction G (val)", "best L0 previous-token score", "best L1 induction score (IS_gram)"]):
        ax.set_xscale("log"); ax.set_xlabel("training step"); ax.set_title(t, fontsize=9, loc="left"); ax.set_ylim(-0.02, 1.02)
    # G starts far below 0 (an untrained model is worse than the bigram oracle); show the whole range, 0 marked.
    g_min = min((r["G"] for rid in main_ids for r in _metrics(rid) if r["step"] > 0), default=0.0)
    axes[0].set_ylim(min(-0.05, g_min - 0.05), 1.05)
    axes[0].axhline(0, color=INK2, lw=0.8)
    _save(fig, "training_curves")


def fig_groups(groups: list[dict], hand: dict | None, evals: dict) -> None:
    """G per run family: seed dots and 95% t-interval, sorted, one axis."""
    order = [r for r in groups if not r["name"].startswith("sens_")]
    order += [{"name": "handcrafted", "n": 1, "G": {"mean": hand["G"]["mean"], "ci95": hand["G"]["ci95"]}}] if hand else []
    order.sort(key=lambda r: r["G"]["mean"])
    fig, ax = plt.subplots(figsize=(6.2, 0.35 * len(order) + 0.8))
    for i, r in enumerate(order):
        lo, hi = r["G"]["ci95"]
        ax.plot([lo, hi], [i, i], color=INK2, lw=2, solid_capstyle="round")
        seeds = [e["G"]["mean"] for rid, e in evals.items() if rid.rsplit("_s", 1)[0] == r["name"]]
        ax.scatter(seeds, [i] * len(seeds), s=14, color=INK2, alpha=0.6, zorder=3)
        ax.scatter([r["G"]["mean"]], [i], s=36, color=COL["L1H0"] if r["name"] == "main" else INK, zorder=4)
        ax.text(max(hi, r["G"]["mean"]) + 0.02, i, f"{r['G']['mean']:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(order)), [GROUP_LABEL.get(r["name"], r["name"]) for r in order])
    ax.set_xlabel("gain fraction G on test (0 = bigram oracle, 1 = Bayes-optimal)")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlim(min(-0.1, min(r["G"]["ci95"][0] for r in order) - 0.05), 1.05)
    _save(fig, "gain_by_group")


def fig_sensitivity(groups: list[dict], main: dict | None) -> None:
    """G of the sensitivity variants next to the main configuration."""
    rows = [r for r in groups if r["name"].startswith("sens_")] + ([main] if main else [])
    if len(rows) < 2:  # keep the paper buildable before the sensitivity runs exist
        fig, ax = plt.subplots(figsize=(6.2, 1.2))
        ax.axis("off")
        ax.text(0.5, 0.5, "sensitivity runs pending", ha="center", va="center", color=INK2)
        _save(fig, "sensitivity")
        return
    rows.sort(key=lambda r: r["G"]["mean"])
    fig, ax = plt.subplots(figsize=(6.2, 0.35 * len(rows) + 0.8))
    for i, r in enumerate(rows):
        lo, hi = r["G"]["ci95"]
        ax.plot([lo, hi], [i, i], color=INK2, lw=2)
        ax.scatter([r["G"]["mean"]], [i], s=34, color=COL["L1H0"] if r["name"] == "main" else INK, zorder=3)
        ax.text(hi + 0.01, i, f"{r['G']['mean']:.2f} (n={r['n']})", va="center", fontsize=8)
    ax.set_yticks(range(len(rows)), [GROUP_LABEL.get(r["name"], r["name"]) for r in rows])
    ax.set_xlabel("gain fraction G on test (mean, 95% t-interval over seeds)")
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
    """Loss on E and A when keeping only paths up to a given order (frozen patterns and gates)."""
    rows = [("main_s0", "trained (seed 0)"), ("handcrafted", "hand-crafted")]
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    for rid, lab in rows:
        if rid not in evals:
            continue
        ti = evals[rid]["term_importance"]
        k = sorted(int(x) for x in ti)
        ax.plot(k, [ti[str(x)]["E"] for x in k], marker="o", ms=4, lw=1.5, color=COL["L1H0"] if rid == "main_s0" else INK, label=f"{lab}, E")
        ax.plot(k, [ti[str(x)]["A"] for x in k], marker="s", ms=3, lw=1, ls="--", color=COL["L1H0"] if rid == "main_s0" else INK, label=f"{lab}, A")
    ax.set_xlabel("maximum path order kept (0 = direct path only)")
    ax.set_ylabel("loss (nats)")
    ax.legend(fontsize=7, frameon=False)
    _save(fig, "term_importance")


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
    fig_training(main_ids, oracle)
    groups = ev["groups"]
    fig_groups(groups, evals.get("handcrafted"), evals)
    fig_sensitivity(groups, next((r for r in groups if r["name"] == "main"), None))
    fig_ablations(evals)
    ex = [g.BOS] + g.encode("the big cat sat on my rug . a dog ran . the big cat sat on my rug .")
    fig_attention(ex[:24], ["main_s0", "handcrafted", "random_s0"])
    fig_term_importance(evals)
    prompts = [[g.BOS] + g.encode("the big cat sat on my rug . a dog ran . the big cat"),
               [g.BOS] + g.encode("a small fox hid under your box . the"),
               [g.BOS] + g.encode("fox my under happy log sat . fox my")]
    fig_examples(["main_s0", "handcrafted", "base_1layer_s0", "ctrl_norep_s0", "random_s0"], prompts)
    void = c  # keep import for future config-driven figures
    del void

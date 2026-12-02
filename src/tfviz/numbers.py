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
    return n


def render_readme(n: dict[str, str]) -> None:
    """Render README.md from docs/README.template.md ({{key}} placeholders; unknown keys -> 'pending')."""
    tpl = DOCS / "README.template.md"
    if not tpl.exists():
        return
    text = tpl.read_text(encoding="utf-8")
    out = re.sub(r"\{\{(\w+)\}\}", lambda m: n.get(m.group(1), "pending"), text)
    (ROOT / "README.md").write_text(out, encoding="utf-8", newline="\n")
    log.info("rendered README.md from template (%d keys available)", len(n))


def phase_numbers(force: bool = False, **_) -> dict[str, str]:
    """Write results/numbers.json and re-render the README."""
    from tfviz.pipeline import _write_json

    n = collect()
    _write_json(RESULTS / "numbers.json", n)
    render_readme(n)
    return n

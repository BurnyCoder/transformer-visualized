"""Independent audit: file manifests, CPU drift check, from-scratch recomputation, validity checks.

Global context
--------------
`uv run tfviz audit` (CPU only, TFVIZ_DEVICE=cpu) re-derives the numbers that decide the preregistered
hypotheses without going through metrics.py / circuits.py / ablations.py, using a manual numpy forward
pass from the saved safetensors (audit_forward.py), and runs the post-hoc validity checks X1-X6
that reports/audit/prespec.md pre-specifies. Everything is written to results/audit/ and read back by
numbers.py, so no number in the paper or README is typed by hand.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from tfviz.paths import RESULTS

log = logging.getLogger("tfviz.audit")

AUDIT = RESULTS / "audit"  # every audit output lives here


def _sha256(path: Path) -> str:
    """SHA-256 hex digest of one file, read in 1 MiB chunks so large files do not fill memory."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):  # iter() with a sentinel stops at EOF (b"")
            h.update(chunk)
    return h.hexdigest()


def write_manifest(name: str) -> dict[str, str]:
    """Hash every file under results/ (except checkpoints and audit outputs) into results/audit/<name>.json.

    Taken before and after the audit, the two manifests show which stored results the audit changed;
    final.safetensors hashes tie the git results to the weights uploaded to Hugging Face.
    """
    skip = ("checkpoints", ".phases", "audit")  # intermediate checkpoints, phase stamps, our own outputs
    files = sorted(p for p in RESULTS.rglob("*") if p.is_file() and not any(s in p.relative_to(RESULTS).parts for s in skip))
    out = {p.relative_to(RESULTS).as_posix(): _sha256(p) for p in files}  # posix paths: same keys on every OS
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / f"{name}.json").write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
    log.info("manifest %s: %d files", name, len(out))
    return out


def _leaves(obj, prefix: str = "") -> dict[str, float]:
    """Flatten nested JSON (dicts/lists) into {"a.b.0": number} for numeric leaves; non-numbers are skipped."""
    if isinstance(obj, dict):
        return {k: v for key, val in obj.items() for k, v in _leaves(val, f"{prefix}{key}.").items()}
    if isinstance(obj, list):
        return {k: v for i, val in enumerate(obj) for k, v in _leaves(val, f"{prefix}{i}.").items()}
    if isinstance(obj, (int, float)) and not isinstance(obj, bool) and obj is not None:
        return {prefix[:-1]: float(obj)}  # drop the trailing "."
    return {}


def json_diff(a: dict, b: dict) -> dict:
    """Largest absolute difference over numeric leaves shared by two JSON trees, and the 10 worst keys."""
    la, lb = _leaves(a), _leaves(b)
    shared = sorted(set(la) & set(lb))
    d = {k: abs(la[k] - lb[k]) for k in shared if la[k] == la[k] and lb[k] == lb[k]}  # x == x drops NaN
    worst = sorted(d.items(), key=lambda kv: -kv[1])[:10]
    return {"n_shared": len(shared), "only_a": len(set(la) - set(lb)), "only_b": len(set(lb) - set(la)),
            "max_abs": max(d.values()) if d else 0.0, "worst": worst}


def cpu_drift_check(run_id: str = "main_s0", tol: float = 1e-4) -> dict:
    """Re-evaluate one GPU-evaluated run on the CPU and compare with its stored eval (prespec: |Δ| <= 1e-4).

    Uses the pipeline's own evaluate code (this checks the device, not the code); outputs go to
    results/audit/cpu_drift/ so stored results stay untouched.
    """
    import numpy as np

    from tfviz import evaluate as ev
    from tfviz import metrics as mt
    from tfviz.model import get_device, model_from_weights
    from tfviz.paths import RUNS
    from tfviz.phases_models import _test_oracles, _val_oracles, model_registry
    from tfviz.pipeline import _write_json, load_split

    assert get_device() == "cpu", "run with TFVIZ_DEVICE=cpu"
    out_dir = AUDIT / "cpu_drift"
    out_dir.mkdir(parents=True, exist_ok=True)
    arch = model_registry()[run_id]
    model = model_from_weights(arch, RUNS / run_id / "final.safetensors", device="cpu")
    val, test = load_split("val"), load_split("test")
    ood = {"rand": load_split("ood_rand"), "shuffled": load_split("ood_shuffled")}
    oa = {"val": _val_oracles(), "test": _test_oracles()}
    heads = ev.select_heads(model, val.tokens[:2000], oa["val"]["mask_E"][:2000])  # same call as phase_evaluate
    # Head-selection margins on the selection data: best minus second-best score in each selection layer.
    _, cache, _, _ = ev._run(model, val.tokens[:2000])
    pats = ev._patterns(cache, arch.n_layers)
    prev = np.sort(mt.prev_token_score(pats[0]))[::-1]
    isg = np.sort(mt.induction_score_gram(pats[-1], val.tokens[:2000], oa["val"]["mask_E"][:2000]))[::-1]
    margins = {"prev": float(prev[0] - prev[1]), "induction": float(isg[0] - isg[1])}
    report = {"run": run_id, "tol": tol, "heads_cpu": heads, "selection_margins": margins}
    for split, b in (("val", val), ("test", test)):
        res = ev.evaluate_model(model, b.tokens, oa[split], heads, ood, means_tokens=val.tokens[:2000])
        _write_json(out_dir / f"{run_id}_eval_{split}.json", res)
        stored = json.loads((RUNS / run_id / f"eval_{split}.json").read_text(encoding="utf-8"))
        report[split] = json_diff(res, stored)
        report[f"{split}_heads_equal"] = stored["heads_selected_on_val"] == heads
    worst = max(report["val"]["max_abs"], report["test"]["max_abs"])
    report["pass"] = bool(worst <= tol and report["val_heads_equal"] and report["test_heads_equal"]
                          and min(margins.values()) > worst)
    _write_json(AUDIT / "cpu_drift.json", report)
    log.info("cpu drift %s: max |diff| %.2e, pass=%s", run_id, worst, report["pass"])
    return report


# ------------------------------------------------------------------------------------------------------------------
# Independent recomputation (no metrics.py / circuits.py / ablations.py / oracles.py formulas; grammar facts only).
# ------------------------------------------------------------------------------------------------------------------

def bayes_independent(seq, p_rep: float = 0.5):
    """Exact Bayes next-token distribution for one sequence, written from scratch (docs/model-math.md, §Bayes).

    For each prefix: split into completed sentences s_1..s_K and the partial sentence u; the fresh hypothesis has prior
    1 - p_rep [K >= 1] and likelihood prod P_g(u_m | u_{m-1}); copy-of-j has prior p_rep / K and likelihood
    1[s_j starts with u]. Returns (dist [T-1, V], pi [T-1]); pi = posterior mass of the copy hypotheses.
    """
    import numpy as np

    from tfviz import grammar as g

    P = g.bigram_matrix()  # exact grammar bigram P(next | current)
    T, V = len(seq), len(g.VOCAB)
    dist, pi = np.zeros((T - 1, V)), np.zeros(T - 1)
    for t in range(T - 1):
        prefix = [int(v) for v in seq[1 : t + 1]]  # tokens after BOS up to and including x_t
        ends = [i for i, v in enumerate(prefix) if v == g.END]
        starts = [0] + [e + 1 for e in ends]
        sents = [prefix[a : e + 1] for a, e in zip(starts[:-1], ends)]  # completed sentences (with ".")
        u = prefix[starts[-1] :]  # current partial sentence
        K = len(sents)
        lik, prev = 1.0, g.END
        for v in u:  # grammar likelihood of the partial sentence under "fresh"
            lik *= P[prev, v]
            prev = v
        w_f = (1.0 - p_rep * (K >= 1)) * lik
        match = [s for s in sents if len(s) > len(u) and s[: len(u)] == u]  # copy sources consistent with u
        w_c = p_rep / K if K else 0.0
        Z = w_f + w_c * len(match)
        cur = int(seq[t])
        if Z > 0:
            dist[t] = (w_f / Z) * P[cur]  # fresh: grammar continuation of x_t
            for s in match:
                dist[t, s[len(u)]] += w_c / Z  # copy j: its next token with certainty
            pi[t] = 1.0 - w_f / Z
        else:  # zero-probability prefix (only on ungrammatical OOD inputs): bigram row, pi = 0
            dist[t] = P[cur]
    return dist, pi


def _bayes_batch(tokens, p_rep: float = 0.5):
    """(p of the actual next token [B, T-1], pi [B, T-1], argmax [B, T-1]) of the independent Bayes predictor."""
    import numpy as np

    p, pi, top = (np.zeros(tokens[:, 1:].shape) for _ in range(3))
    for b, seq in enumerate(tokens):
        d, pi[b] = bayes_independent(seq, p_rep)
        p[b] = d[np.arange(len(seq) - 1), seq[1:]]
        top[b] = d.argmax(-1)
    return p, pi, top.astype(int)


def _ih_actual(tokens, lam_by_class):
    """1-token induction oracle probability of the actual next token (own vectorised formulation)."""
    import numpy as np

    from tfviz import grammar as g

    x, nxt = tokens[:, :-1], tokens[:, 1:]  # current tokens x_t and targets x_{t+1}, t = 0..T-2
    n = x.shape[1]
    earlier = np.tril(np.ones((n, n), dtype=bool), k=-1)  # [t, s]: s < t
    occ = (x[:, :, None] == x[:, None, :]) & earlier[None]  # earlier occurrence s of the current token x_t
    hit = occ & (nxt[:, None, :] == nxt[:, :, None])  # ... whose follower x_{s+1} equals the actual target x_{t+1}
    cnt = occ.sum(-1)
    pc = np.divide(hit.sum(-1), cnt, out=np.zeros(cnt.shape), where=cnt > 0)  # uniform over earlier occurrences
    pb = g.bigram_matrix()[x, nxt]
    lam = np.where(cnt > 0, np.asarray(lam_by_class)[np.asarray(g.TOKEN_CLASS)[x]], 0.0)
    return lam * pc + (1 - lam) * pb, pc, pb, cnt > 0


def _fit_lambda(pc, pb, has, cls, n_classes: int, grid=None):
    """Grid-search lambda per class minimising mean nll of lam * pc + (1 - lam) * pb (own implementation)."""
    import numpy as np

    grid = np.linspace(0.0, 0.99, 100) if grid is None else grid
    lam = np.zeros(n_classes)
    for c in range(n_classes):
        sel = has & (cls == c)
        if sel.any():
            with np.errstate(divide="ignore"):
                losses = [-np.log(g_ * pc[sel] + (1 - g_) * pb[sel]).mean() for g_ in grid]
            lam[c] = grid[int(np.argmin(losses))]
    return lam


def oracle_reference(split: str, lam=None) -> dict:
    """Independent oracle quantities on a split: bigram/Bayes/IH nll, pi, masks, Bayes top-1, IH lambda."""
    import numpy as np

    from tfviz import grammar as g
    from tfviz.pipeline import load_split

    b = load_split(split)
    tok = b.tokens
    P = g.bigram_matrix()
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.where(P > 0, P * np.log(P), 0.0).sum(1)  # entropy of each grammar row
    p_bay, pi, top = _bayes_batch(tok)
    _, pc, pb, has = _ih_actual(tok, np.zeros(len(g.CLASSES)))
    cls = np.asarray(g.TOKEN_CLASS)[tok[:, :-1]]
    lam = _fit_lambda(pc, pb, has, cls, len(g.CLASSES)) if lam is None else lam
    lamt = np.where(has, np.asarray(lam)[cls], 0.0)
    x = tok[:, :-1]
    K = np.cumsum(x == g.END, axis=1)
    E = (pi >= 0.9) & (H[x] > 0)
    return {"tokens": tok, "nll_bigram": -np.log(pb), "nll_bayes": -np.log(p_bay),
            "nll_ih": -np.log(lamt * pc + (1 - lamt) * pb), "pi": pi, "E": E,
            "F": (K >= 1) & (pi <= 0.1) & (H[x] > 0), "bayes_top1": top, "lam": lam}


def _G(nll_model, ref, mask) -> float:
    """Gain fraction pooled over masked positions."""
    lb, lbay, lm = (ref["nll_bigram"][mask].mean(), ref["nll_bayes"][mask].mean(), nll_model[mask].mean())
    return float((lb - lm) / (lb - lbay))


def _boot_G(nll_model, ref, mask, B: int = 2000, seed: int = 12345):
    """Cluster bootstrap (resample sequences) 95% percentile interval of G, own implementation."""
    import numpy as np

    sums = [np.where(mask, a, 0.0).sum(1) for a in (ref["nll_bigram"], ref["nll_bayes"], nll_model)]
    cnt = mask.sum(1).astype(float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        i = rng.integers(0, len(cnt), len(cnt))  # n sequences with replacement
        lb, lbay, lm = (s[i].sum() / cnt[i].sum() for s in sums)
        vals.append((lb - lm) / (lb - lbay))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def prev_score(pat):
    """Mean attention from t to t-1 over batch and t >= 1, per head; pat [B, H, T, T]."""
    import numpy as np

    T = pat.shape[-1]
    return np.array([pat[:, h, np.arange(1, T), np.arange(T - 1)].mean() for h in range(pat.shape[1])])


def induction_targets(tokens):
    """[B, T, T] bool: key j is an induction target of query t iff j >= 1, j - 1 < t and x_{j-1} == x_t."""
    import numpy as np

    B, T = tokens.shape
    j = np.arange(T)
    tgt = np.zeros((B, T, T), dtype=bool)
    tgt[:, :, 1:] = tokens[:, None, :-1] == tokens[:, :, None]  # x_{j-1} == x_t
    return tgt & ((j[None, :] - 1) < j[:, None])[None]  # j - 1 < t


def isgram(pat, tokens, mask):
    """Attention mass on induction targets averaged over masked query positions t (mask is [B, T-1]), per head."""
    import numpy as np

    mass = (pat * induction_targets(tokens)[:, None]).sum(-1)[:, :, :-1]  # [B, H, T-1] queries 0..T-2
    return np.array([mass[:, h][mask].mean() for h in range(pat.shape[1])])


def copying_score_full(W, layer: int, head: int) -> float:
    """sum(eig) / sum(|eig|) of the 25 x 25 full OV circuit W_E W_V W_O W_U without BOS rows/columns."""
    import numpy as np

    M = W["embed.W_E"][1:] @ W[f"blocks.{layer}.attn.W_V"][head] @ W[f"blocks.{layer}.attn.W_O"][head] @ W["unembed.W_U"][:, 1:]
    ev = np.linalg.eigvals(M)
    return float(ev.sum().real / np.abs(ev).sum())


def kcomp_matrix(W, n_heads: int):
    """K-composition score [L0 head, L1 head] = ||OV0 QK1^T||_F / (||OV0||_F ||QK1||_F)."""
    import numpy as np

    out = np.zeros((n_heads, n_heads))
    for h0 in range(n_heads):
        OV = W["blocks.0.attn.W_V"][h0] @ W["blocks.0.attn.W_O"][h0]
        for h1 in range(n_heads):
            QK = W["blocks.1.attn.W_Q"][h1] @ W["blocks.1.attn.W_K"][h1].T
            out[h0, h1] = np.linalg.norm(OV @ QK.T) / (np.linalg.norm(OV) * np.linalg.norm(QK))
    return out


def recompute_grammar_run(run_id: str, val_ref: dict, test_ref: dict) -> dict:
    """All decision-relevant numbers of one grammar-trained run through the manual forward pass."""
    import numpy as np

    from tfviz.audit_forward import forward, load_net, nll

    net = load_net(run_id)
    last = net.n_layers - 1
    vt, vE = val_ref["tokens"][:2000], val_ref["E"][:2000]
    sel = forward(net, vt)  # head selection on val[:2000], as preregistered
    prev_head = int(np.argmax(prev_score(sel.patterns[0])))
    ind_head = int(np.argmax(isgram(sel.patterns[last], vt, vE)))
    tt, E = test_ref["tokens"], test_ref["E"]
    tr = forward(net, tt)
    nl = nll(tr.logits, tt)
    out = {"heads": {"prev": [0, prev_head], "induction": [last, ind_head]}, "G": _G(nl, test_ref, E),
           "G_ci95": _boot_G(nl, test_ref, E), "prev": prev_score(tr.patterns[0]).tolist(),
           "isgram_last": isgram(tr.patterns[last], tt, E).tolist(),
           "copying_score": copying_score_full(net.W, last, ind_head)}
    zmean = sel.z[last][:, :, ind_head].mean(0)  # per-position mean z of the induction head on val[:2000]
    nl_abl = nll(forward(net, tt, z_replace={(last, ind_head): zmean}).logits, tt)
    lb, lm, la = test_ref["nll_bigram"][E].mean(), nl[E].mean(), nl_abl[E].mean()
    out["H3_gain_removed"] = float((la - lm) / (lb - lm))
    if net.n_layers >= 2:
        out["kcomp"] = kcomp_matrix(net.W, net.n_heads).tolist()
        cut = forward(net, tt, qk_delta={(1, ind_head, "k"): -tr.head_out[0][:, :, prev_head]})
        base, after = out["isgram_last"][ind_head], float(isgram(cut.patterns[1], tt, E)[ind_head])
        out["kwire_drop"] = float(1 - after / base) if base > 0 else None
    return out


def _copy_positions(b):
    """Random-span copy positions: next token inside a copied span and not its first token (addendum 1)."""
    return b.is_copy[:, 1:] & (b.pos_in_sent[:, 1:] >= 1)


def recompute_span_run(run_id: str, b, select=slice(None), score=slice(None)) -> dict:
    """Addendum-1 verdict of one run on held-out random spans; heads selected on `select`, scored on `score`."""
    import numpy as np

    from tfviz.audit_forward import forward, load_net, nll

    net = load_net(run_id)
    tok, cm = b.tokens, _copy_positions(b)
    tr = forward(net, tok)
    pr, ind = prev_score(tr.patterns[0][select]), isgram(tr.patterns[1][select], tok[select], cm[select])
    h0, h1 = int(np.argmax(pr)), int(np.argmax(ind))
    s_prev = float(prev_score(tr.patterns[0][score])[h0])
    s_ind = float(isgram(tr.patterns[1][score], tok[score], cm[score])[h1])
    def cut_drop(side: str, removed) -> float | None:
        """Relative drop of the induction head's mass when `removed` is subtracted from its query or key input only."""
        cut = forward(net, tok[score], qk_delta={(1, h1, side): -removed})
        after = float(isgram(cut.patterns[1], tok[score], cm[score])[h1])
        return 1 - after / s_ind if s_ind > 0 else None

    single = tr.head_out[0][score][:, :, h0]  # the selected layer-0 head's write
    all0 = tr.head_out[0][score].sum(2) + (tr.mlp_out[0][score] if net.has_mlp else 0.0)  # every layer-0 write (+ MLP0)
    drop = cut_drop("k", single)
    nl = nll(tr.logits[score], tok[score])
    top1 = (tr.logits[score][:, :-1].argmax(-1) == tok[score][:, 1:])
    return {"prev_head": h0, "induction_head": h1, "prev_score": s_prev, "induction": s_ind, "single_head_k_cut_drop": drop,
            "textbook_circuit": bool(s_prev >= 0.4 and s_ind >= 0.4 and drop is not None and drop >= 0.5),
            "copy_loss": float(nl[cm[score]].mean()), "copy_top1": float(top1[cm[score]].mean()),
            # exploratory query-side cuts promised by addendum 1, and the all-layer-0 cuts on both sides
            "single_head_q_cut_drop": cut_drop("q", single),
            "all_layer0_k_cut_drop": cut_drop("k", all0), "all_layer0_q_cut_drop": cut_drop("q", all0)}


def seed_rule(passes: list[bool]) -> str:
    """Preregistered rule (transcribed again from preregistration.yaml): >= 4/5 supported, <= 2/5 falsified."""
    k = sum(passes)
    return "supported" if k >= 4 else "falsified" if k <= 2 else "inconclusive"


def redecide(runs: dict[str, dict], G_ih: float) -> dict[str, str]:
    """H1-H7 from recomputed numbers, rules transcribed from reports/preregistration.yaml (not from analyze.py)."""
    import numpy as np
    from scipy import stats

    def t_interval(v):  # mean and 95% Student-t interval across seeds
        v = np.asarray(v, dtype=float)
        half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        return {"mean": float(v.mean()), "ci95": [float(v.mean() - half), float(v.mean() + half)]}

    fam = lambda f: [runs[f"{f}_s{s}"] for s in range(5)]  # noqa: E731
    main = fam("main")
    st = {"H1": seed_rule([max(r["prev"]) >= 0.4 and max(r["isgram_last"]) >= 0.4 for r in main])}
    gs = [r["G"] for r in main]
    mg = float(np.mean(gs))
    st["H2"] = ("supported" if mg >= 0.7 * G_ih and all(r["G_ci95"][0] > 0 for r in main)
                else "falsified" if mg < 0.3 * G_ih else "inconclusive")
    st["H3"] = seed_rule([r["H3_gain_removed"] >= 0.5 for r in main])
    h4 = []
    for r in main:
        K = np.array(r["kcomp"])
        a = tuple(np.unravel_index(np.argmax(K), K.shape)) == (r["heads"]["prev"][1], r["heads"]["induction"][1])
        h4.append(bool(a and r["kwire_drop"] is not None and r["kwire_drop"] >= 0.5))
    st["H4"] = seed_rule(h4)
    st["H5"] = seed_rule([r["copying_score"] >= 0.7 for r in main])
    g1 = [r["G"] for r in fam("base_1layer")]
    t1, t2 = t_interval(g1), t_interval(gs)
    st["H6a"] = ("supported" if t1["mean"] <= 0.5 * t2["mean"] and t1["ci95"][1] < t2["ci95"][0]
                 else "falsified" if t1["mean"] > 0.8 * t2["mean"] else "inconclusive")
    gm = abs(float(np.mean([r["G"] for r in fam("base_mlponly")])))
    st["H6b"] = "supported" if gm <= 0.05 else "falsified" if gm > 0.15 else "inconclusive"
    st["H7"] = seed_rule([max(r["isgram_last"]) <= 0.2 and r["G"] <= 0.1 for r in fam("ctrl_norep")])
    return st


def _stored(run_id: str) -> dict:
    """The pipeline's stored numbers for the same quantities (eval_val/eval_test.json)."""
    from tfviz.paths import RUNS

    e = json.loads((RUNS / run_id / "eval_test.json").read_text(encoding="utf-8"))
    hs = json.loads((RUNS / run_id / "eval_val.json").read_text(encoding="utf-8"))["heads_selected_on_val"]
    li, hi = hs["induction"]
    out = {"heads": hs, "G": e["G"]["mean"], "G_ci95": e["G"]["ci95"], "prev": e["scores"]["prev_token"][0],
           "isgram_last": e["scores"]["induction_gram"][-1], "copying_score": e["circuits"]["copying_score"][li][hi],
           "H3_gain_removed": e["H3_gain_removed_by_mean_ablating_induction_head"]["mean"]}
    if "kwire_cut" in e:
        out["kcomp"] = e["circuits"]["composition"]["K"]
        out["kwire_drop"] = e["kwire_cut"][f"L0H{hs['prev'][1]}->L1H{hi}"]["relative_drop"]
    return out


def phase_recompute() -> dict:
    """Recompute splits, oracle references, decision-run numbers and A1/A2; diff against the stored results."""
    import numpy as np
    import yaml

    from tfviz import data, oracles
    from tfviz.induction_check import heldout_spans
    from tfviz.paths import ORACLES, PREREG_YAML
    from tfviz.pipeline import _write_json, load_split

    prereg = yaml.safe_load(PREREG_YAML.read_text(encoding="utf-8"))
    rep: dict = {"splits": {}}
    for name, spec in prereg["data"]["splits"].items():  # split hashes against the frozen preregistration table
        rep["splits"][name] = data.tokens_hash(load_split(name).tokens) == spec["sha256"]
    spans = heldout_spans()
    ic = json.loads((RESULTS / "induction_check.json").read_text(encoding="utf-8"))
    rep["splits"]["heldout_spans"] = data.tokens_hash(spans.tokens) == ic["split"]["sha256"]

    # Oracle references (val frozen in the preregistration; test with the val lambda).
    val_ref = oracle_reference("val")
    test_ref = oracle_reference("test", lam=val_ref["lam"])
    fz = prereg["frozen_reference_values_val"]
    E = val_ref["E"]
    rep["val_reference"] = {"L_E_bigram": float(val_ref["nll_bigram"][E].mean()), "L_E_bayes": float(val_ref["nll_bayes"][E].mean()),
                            "L_E_ih": float(val_ref["nll_ih"][E].mean()), "G_ih": _G(val_ref["nll_ih"], val_ref, E),
                            "frozen": {"L_E_bigram": fz["L_E"]["bigram"], "L_E_bayes": fz["L_E"]["bayes"], "L_E_ih": fz["L_E"]["ih"], "G_ih": fz["G_ih"]}}
    rep["test_reference"] = {"G_ih": _G(test_ref["nll_ih"], test_ref, test_ref["E"]), "lam": val_ref["lam"].tolist()}
    for split, ref in (("val", val_ref), ("test", test_ref)):  # stored oracle arrays vs the independent ones
        st = np.load(ORACLES / f"{split}_arrays.npz")
        rep[f"{split}_arrays_max_abs_diff"] = {k: float(np.abs(st[f"nll_{k}"] - ref[f"nll_{k}"]).max()) for k in ("bigram", "bayes", "ih")}
        rep[f"{split}_arrays_max_abs_diff"]["pi"] = float(np.abs(st["pi"] - ref["pi"]).max())
        rep[f"{split}_mask_E_equal"] = bool((st["mask_E"] == ref["E"]).all())
    # Closed form vs brute-force enumeration on 12 random test sequences (brute force is exponential in sentences).
    idx = np.random.default_rng(7).choice(len(test_ref["tokens"]), 12, replace=False)
    rep["bayes_bruteforce_max_abs_diff"] = float(max(
        np.abs(bayes_independent(test_ref["tokens"][i])[0][:, 1:] - oracles.bayes_bruteforce(test_ref["tokens"][i])[:, 1:]).max()
        for i in idx))

    # Decision runs through the manual forward pass, compared with stored values.
    runs, diffs = {}, {}
    for fam in ("main", "base_1layer", "base_mlponly", "ctrl_norep"):
        for s in range(5):
            rid = f"{fam}_s{s}"
            runs[rid] = recompute_grammar_run(rid, val_ref, test_ref)
            stored = _stored(rid)
            point = lambda r: {k: v for k, v in r.items() if k != "G_ci95"}  # noqa: E731  bootstrap CIs differ by design
            d = json_diff(point(runs[rid]), point(stored))
            ci = json_diff({"c": runs[rid]["G_ci95"]}, {"c": stored["G_ci95"]})  # own bootstrap: B = 2,000, other seed
            diffs[rid] = {"max_abs_point": d["max_abs"], "worst_point": d["worst"][:3], "max_abs_ci_endpoint": ci["max_abs"],
                          "heads_equal": runs[rid]["heads"] == stored["heads"]}
            log.info("recomputed %s: G %.6f (stored %.6f), max |point diff| %.2e", rid, runs[rid]["G"], stored["G"], d["max_abs"])
    rep["runs"], rep["run_diffs"] = runs, diffs
    rep["hypotheses_recomputed"] = redecide(runs, fz["G_ih"])
    stored_h = {h["id"]: h["status"] for h in json.loads((RESULTS / "hypotheses.json").read_text(encoding="utf-8"))}
    rep["hypotheses_stored"] = stored_h
    rep["hypotheses_agree"] = rep["hypotheses_recomputed"] == stored_h

    # Addendum 1 (A1/A2): full split as preregistered, plus the split-half robustness check (X4).
    span = {}
    for fam in ("ind_spans", "ind_spans_attnonly_sf"):
        for s in range(5):
            rid = f"{fam}_s{s}"
            stored = json.loads((RESULTS / "runs" / rid / "eval_induction.json").read_text(encoding="utf-8"))["verdict"]
            full = recompute_span_run(rid, spans)
            half = recompute_span_run(rid, spans, select=slice(0, 1000), score=slice(1000, 2000))
            span[rid] = {"full": full, "split_half": half, "stored": {k: stored[k] for k in ("prev_score", "induction", "single_head_k_cut_drop", "textbook_circuit")}}
    rep["addendum"] = span
    rep["A_recomputed"] = {a: seed_rule([span[f"{f}_s{s}"]["full"]["textbook_circuit"] for s in range(5)])
                           for a, f in (("A1", "ind_spans"), ("A2", "ind_spans_attnonly_sf"))}
    rep["A_split_half"] = {a: seed_rule([span[f"{f}_s{s}"]["split_half"]["textbook_circuit"] for s in range(5)])
                           for a, f in (("A1", "ind_spans"), ("A2", "ind_spans_attnonly_sf"))}
    _write_json(AUDIT / "recompute.json", rep)
    log.info("hypotheses agree: %s; A recomputed %s, split-half %s", rep["hypotheses_agree"], rep["A_recomputed"], rep["A_split_half"])
    return rep


def phase_audit(force: bool = False, **_) -> dict:
    """`tfviz audit`: CPU drift check, independent recomputation and the pre-specified checks X1-X6 (CPU only)."""
    import os

    os.environ["TFVIZ_DEVICE"] = "cpu"  # the audit never uses the GPU
    from tfviz.audit_checks import phase_checks

    if not cpu_drift_check()["pass"]:
        # prespec: CPU evaluations that fail the drift check are not comparable with the GPU ones. Stop here, so no
        # figure, number or paper pooling them is produced; they must be re-evaluated on the GPU or kept out.
        raise RuntimeError("CPU drift check failed (results/audit/cpu_drift.json): CPU-evaluated runs are not "
                           "comparable with GPU-evaluated ones; see reports/audit/prespec.md")
    out = {"cpu_drift": True, "recompute": phase_recompute()["hypotheses_agree"]}
    bootstrap_impl_check()
    phase_checks()
    return out


def bootstrap_impl_check() -> dict:
    """Old (rng.multinomial, before commit 40c465c) vs current (rng.integers + bincount) cluster bootstrap of G_IH on val.

    Both draw the multinomial resampling weights of the same nonparametric cluster bootstrap, but from different random
    streams, so intervals agree only up to Monte-Carlo error; this measures how closely.
    """
    import numpy as np

    from tfviz import metrics as mt
    from tfviz.paths import ORACLES
    from tfviz.pipeline import _write_json

    a = np.load(ORACLES / "val_arrays.npz")
    E = a["mask_E"]
    sums = {k: mt.per_sequence_sums(a[f"nll_{k}"], E) for k in ("ih", "bigram", "bayes")}
    stat = lambda d: (d["bigram"] - d["ih"]) / (d["bigram"] - d["bayes"])  # noqa: E731  G of the IH oracle
    names = list(sums)
    S, C = np.stack([sums[k][0] for k in names]), np.stack([sums[k][1] for k in names])
    n, rng, vals = S.shape[1], np.random.default_rng(0), []
    for start in range(0, mt.BOOTSTRAP_B, 250):  # the pre-40c465c implementation, reproduced
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=min(250, mt.BOOTSTRAP_B - start)).astype(np.float64)
        means = ((w @ S.T) / (w @ C.T)).T
        vals.extend(np.asarray(stat({k: means[i] for i, k in enumerate(names)})).ravel())
    old = [float(x) for x in np.percentile(vals, [2.5, 97.5])]
    _, lo, hi = mt.cluster_bootstrap(sums, stat)
    out = {"old_multinomial_ci95": old, "current_bincount_ci95": [lo, hi], "max_abs_endpoint_diff": max(abs(old[0] - lo), abs(old[1] - hi))}
    _write_json(AUDIT / "bootstrap_check.json", out)
    return out

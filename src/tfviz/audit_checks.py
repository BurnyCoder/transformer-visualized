"""Post-hoc validity checks X1-X6 of the independent audit, exactly as pre-specified in reports/audit/prespec.md.

Global context
--------------
These checks never change a preregistered decision; they decide the *wording* of claims (rules in prespec.md).
They reuse the audit's manual forward pass (audit_forward.py) and its independent oracle references (audit.py),
and write results/audit/checks.json, which numbers.py turns into the keys the paper, README and reports quote.
"""

from __future__ import annotations

import json
import logging

import numpy as np
from scipy import stats

from tfviz import grammar as g
from tfviz.audit import AUDIT, _G, _bayes_batch, _copy_positions, _fit_lambda, induction_targets, isgram, oracle_reference
from tfviz.audit_forward import forward, load_net, mlp0, nll
from tfviz.paths import RUNS

log = logging.getLogger("tfviz.audit_checks")
SEEDS = range(5)


def _heads(run_id: str) -> dict:
    """Heads selected on val[:2000] by the pipeline (recompute.json confirms the same selection)."""
    return json.loads((RUNS / run_id / "eval_val.json").read_text(encoding="utf-8"))["heads_selected_on_val"]


def _eval(run_id: str) -> dict:
    return json.loads((RUNS / run_id / "eval_test.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------- X1 class lookup
def class_successor_parts(tokens: np.ndarray):
    """Pieces of the class-successor oracle: q_t(w) ∝ P_g(w | x_t) · #{s <= t : x_s = w}.

    Returns (pc: q_t of the actual next token, pb: bigram prob of it, has: q_t defined, n_cand: distinct candidates).
    """
    P = g.bigram_matrix()
    V = len(g.VOCAB)
    x, y = tokens[:, :-1], tokens[:, 1:]
    counts = np.cumsum(np.eye(V)[x], axis=1)  # [B, T-1, V]: occurrences of each word at positions 0..t
    w = P[x] * counts  # grammatical weight of each word present in the context
    denom = w.sum(-1)
    has = denom > 0
    pc = np.divide(np.take_along_axis(w, y[..., None], -1)[..., 0], denom, out=np.zeros(denom.shape), where=has)
    n_cand = ((P[x] > 0) & (counts > 0)).sum(-1)  # distinct grammatical successors present in the context
    return pc, P[x, y], has, n_cand


def class_oracle_nll(val_tok: np.ndarray, test_tok: np.ndarray):
    """Fit lambda per class(x_t) on val, return (nll on test [B, T-1], lambda per class, test candidate counts)."""
    cls_v, cls_t = (np.asarray(g.TOKEN_CLASS)[t[:, :-1]] for t in (val_tok, test_tok))
    pc, pb, has, _ = class_successor_parts(val_tok)
    lam = _fit_lambda(pc, pb, has, cls_v, len(g.CLASSES))
    pc, pb, has, n_cand = class_successor_parts(test_tok)
    lt = np.where(has, lam[cls_t], 0.0)
    return -np.log(lt * pc + (1 - lt) * pb), lam, n_cand


def candidate_stat(pat_head: np.ndarray, tokens: np.ndarray, mask: np.ndarray) -> dict:
    """Mean over masked queries of A(T_t)/A(C_t) - |T_t|/|C_t| (prespec X1c) for one head's patterns [B, T, T]."""
    P = g.bigram_matrix()
    B, T = tokens.shape
    tgt = induction_targets(tokens)  # T_t
    cand = (P[tokens[:, :, None], tokens[:, None, :]] > 0) & np.tril(np.ones((T, T), dtype=bool))[None]  # C_t: s <= t
    q = np.zeros((B, T), dtype=bool)
    q[:, :-1] = mask
    aT, aC = (pat_head * tgt).sum(-1)[q], (pat_head * cand).sum(-1)[q]
    nT, nC = tgt.sum(-1)[q], cand.sum(-1)[q]
    ok = aC > 0
    return {"stat": float((aT[ok] / aC[ok] - nT[ok] / nC[ok]).mean()), "targets_outside_candidates": int((tgt & ~cand).sum(-1)[q].sum()),
            "mean_targets": float(nT.mean()), "mean_candidates": float(nC.mean()), "n_queries": int(ok.sum())}


def check_x1(val_ref: dict, test_ref: dict) -> dict:
    tt, E = test_ref["tokens"], test_ref["E"]
    nll_cls, lam, n_cand = class_oracle_nll(val_ref["tokens"], tt)
    Eamb = E & (n_cand >= 2)
    out = {"lambda_class": lam.tolist(), "frac_E_ambiguous": float(Eamb.sum() / E.sum()), "n_E_amb": int(Eamb.sum()),
           "oracles": {"class": {"G_E": _G(nll_cls, test_ref, E), "G_amb": _G(nll_cls, test_ref, Eamb)},
                       "ih": {"G_E": _G(test_ref["nll_ih"], test_ref, E), "G_amb": _G(test_ref["nll_ih"], test_ref, Eamb)}},
           "runs": {}}
    ids = [f"{f}_s{s}" for f in ("main", "base_1layer", "abl_attnonly") for s in SEEDS] + ["handcrafted"]
    for rid in ids:
        net = load_net(rid)
        tr = forward(net, tt)
        nl = nll(tr.logits, tt)
        li, hi = _heads(rid)["induction"]
        out["runs"][rid] = {"G_E": _G(nl, test_ref, E), "G_amb": _G(nl, test_ref, Eamb), "head": [li, hi],
                            **candidate_stat(tr.patterns[li][:, hi], tt, Eamb)}
    diffs = [out["runs"][f"main_s{s}"]["stat"] - out["runs"][f"base_1layer_s{s}"]["stat"] for s in SEEDS]
    out["main_minus_1layer_stat"] = diffs
    out["wording_induction_style"] = bool(sum(d >= 0.10 for d in diffs) >= 4)  # prespec X1 wording rule
    return out


# ---------------------------------------------------------------------------------------------- X2 copying score
def effective_embedding(net) -> np.ndarray:
    """W_E + MLP0(W_E [+ mean position]) (prespec X2); positions only if they are in the residual stream."""
    WE = net.W["embed.W_E"]
    x = WE + (0.0 if net.shortformer else net.W["pos_embed.W_pos"].mean(0))
    return WE + mlp0(net, x)


def copy_scores(net, layer: int, head: int) -> dict:
    W = net.W
    OVU = W[f"blocks.{layer}.attn.W_V"][head] @ W[f"blocks.{layer}.attn.W_O"][head] @ W["unembed.W_U"][:, 1:]
    out = {}
    for name, emb in (("raw", W["embed.W_E"]), ("effective", effective_embedding(net) if layer > 0 else W["embed.W_E"])):
        M = emb[1:] @ OVU  # [source token, output token], BOS excluded on both sides
        ev = np.linalg.eigvals(M)
        top5 = np.argsort(-M, axis=1)[:, :5]
        out[f"eig_{name}"] = float(ev.sum().real / np.abs(ev).sum())
        out[f"top5_{name}"] = float(np.mean([i in top5[i] for i in range(M.shape[0])]))
    return out


def check_x2() -> dict:
    res = {}
    for rid in [f"main_s{s}" for s in SEEDS] + ["handcrafted"]:
        li, hi = _heads(rid)["induction"]
        res[rid] = {"head": [li, hi], **copy_scores(load_net(rid), li, hi)}
    return res


# ---------------------------------------------------------------------------------------------- X3 cut controls
def check_x3(val_ref: dict) -> dict:
    tok, E = val_ref["tokens"][:2000], val_ref["E"][:2000]
    res = {}
    for s in SEEDS:
        rid = f"main_s{s}"
        net = load_net(rid)
        hs = _heads(rid)
        h0, h1 = hs["prev"][1], hs["induction"][1]
        tr = forward(net, tok)
        base = float(isgram(tr.patterns[1], tok, E)[h1])
        w = tr.head_out[0]  # [B, T, H, d] layer-0 head writes
        w_all = w.sum(2) + tr.mlp_out[0]  # every layer-0 write (attention + MLP0)
        w_attn = w.sum(2)
        mean_pos = lambda a: a.mean(0, keepdims=True)  # noqa: E731  per-position mean over the sequences
        mlp_change = mlp0(net, tr.resid_mid[0] - w[:, :, h0]) - tr.mlp_out[0]  # MLP0's response to removing h0
        deltas = {
            "k_single_zero": ("k", -w[:, :, h0]),
            "k_single_mean": ("k", -(w[:, :, h0] - mean_pos(w[:, :, h0]))),
            "k_single_total": ("k", -w[:, :, h0] + mlp_change),
            "k_attn0_zero": ("k", -w_attn), "q_attn0_zero": ("q", -w_attn),
            "k_all0_zero": ("k", -w_all), "q_all0_zero": ("q", -w_all),
            "k_all0_mean": ("k", -(w_all - mean_pos(w_all))), "q_all0_mean": ("q", -(w_all - mean_pos(w_all))),
        }
        row = {"heads": [h0, h1], "base": base}
        for name, (side, d) in deltas.items():
            cut = float(isgram(forward(net, tok, qk_delta={(1, h1, side): d}).patterns[1], tok, E)[h1])
            row[name] = {"isgram": cut, "drop": 1 - cut / base}
        res[rid] = row
    summary = {}
    for name in ("k_single_zero", "k_single_mean", "k_single_total", "k_attn0_zero", "k_all0_zero", "k_all0_mean", "q_attn0_zero", "q_all0_zero", "q_all0_mean"):
        drops = [res[f"main_s{s}"][name]["drop"] for s in SEEDS]
        summary[name] = {"drops": drops, "min": min(drops), "every_seed_ge_0.5": bool(min(drops) >= 0.5)}
    for kind in ("zero", "mean"):
        k_gt_q = [res[f"main_s{s}"][f"k_all0_{kind}"]["drop"] > res[f"main_s{s}"][f"q_all0_{kind}"]["drop"] for s in SEEDS]
        summary[f"key_side_larger_{kind}"] = {"n": int(sum(k_gt_q)), "rule_ge_4": bool(sum(k_gt_q) >= 4)}
    return {"runs": res, "summary": summary}


# ---------------------------------------------------------------------------------------------- X4 A2 mechanism
def partial_spearman(y: np.ndarray, x: np.ndarray, z: np.ndarray) -> float:
    """Spearman correlation of y and x controlling for z: correlate rank residuals after linear regression on rank(z)."""
    ry, rx, rz = (stats.rankdata(v) for v in (y, x, z))
    Z = np.column_stack([np.ones_like(rz), rz])
    res = [r - Z @ np.linalg.lstsq(Z, r, rcond=None)[0] for r in (ry, rx)]
    return float(np.corrcoef(res[0], res[1])[0, 1])


def check_x4(B: int = 2000) -> dict:
    from tfviz.explore import offset_profile
    from tfviz.induction_check import heldout_spans

    b = heldout_spans()
    tok, cm = b.tokens, _copy_positions(b)
    T = tok.shape[1]
    tgt = induction_targets(tok)
    dup = (tok[:, :, None] == tok[:, None, :]) & np.tril(np.ones((T, T), dtype=bool), k=-1)[None]
    res = {}
    rng = np.random.default_rng(2026)
    for fam in ("ind_spans", "ind_spans_attnonly_sf"):
        for s in SEEDS:
            rid = f"{fam}_s{s}"
            v = json.loads((RUNS / rid / "eval_induction.json").read_text(encoding="utf-8"))["verdict"]
            net = load_net(rid)
            tr = forward(net, tok)
            l0 = {f"L0H{h}": {"offset": offset_profile(tr.patterns[0][:, h]),
                              "duplicate": float((tr.patterns[0][:, h] * dup).sum(-1)[:, 1:].mean())} for h in range(net.n_heads)}
            A = tr.patterns[1][:, v["induction_head"]]  # [B, T, T]
            q = np.zeros(tok.shape, dtype=bool)
            q[:, :-1] = cm
            bi, ti = np.nonzero(q)
            mass = (A * tgt).sum(-1)[bi, ti]
            jmax = np.array([np.max(np.nonzero(tgt[b_, t_])[0]) for b_, t_ in zip(bi, ti)])  # nearest target position
            dist = ti - jmax
            rho = partial_spearman(mass, dist, ti)
            rows_of = [np.nonzero(bi == p)[0] for p in range(len(tok))]  # query rows of each sequence
            boots = []
            for _ in range(B):  # cluster bootstrap: resample whole sequences with replacement
                idx = np.concatenate([rows_of[p] for p in rng.integers(0, len(tok), len(tok))])
                boots.append(partial_spearman(mass[idx], dist[idx], ti[idx]))
            res[rid] = {"layer0": l0, "partial_spearman_mass_distance": rho,
                        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                        "mean_mass_by_distance": {int(d): float(mass[dist == d].mean()) for d in np.unique(dist) if (dist == d).sum() >= 30}}
    return res


# ---------------------------------------------------------------------------------------------- X5 sensitivity
def check_x5() -> dict:
    from tfviz.analyze import group_of

    fams = ("sens_lrlow", "sens_lrhigh", "sens_d16", "sens_d64", "sens_shortformer", "sens_prep025", "sens_prep075",
            "gram_attnonly_sf", "gram_wide", "abl_attnonly", "main")
    per, out = {}, {}
    for p in sorted(RUNS.glob("*/eval_test.json")):
        rid = p.parent.name
        if group_of(rid) not in fams:
            continue
        e, hs = _eval(rid), _heads(rid)
        li, hi = hs["induction"]
        K = np.array(e["circuits"]["composition"]["K"], dtype=float)
        h4a = bool(np.nanargmax(K) == hs["prev"][1] * K.shape[1] + hi)
        drop = e["kwire_cut"][f"L0H{hs['prev'][1]}->L1H{hi}"]["relative_drop"]
        h1 = bool(max(e["scores"]["prev_token"][0]) >= 0.4 and max(e["scores"]["induction_gram"][-1]) >= 0.4)
        per[rid] = {"G": e["G"]["mean"], "H1": h1, "H4a": h4a, "H4b": bool(drop is not None and drop >= 0.5),
                    "H5": bool(e["circuits"]["copying_score"][li][hi] >= 0.7), "kwire_drop": drop,
                    "prev": max(e["scores"]["prev_token"][0]), "isgram": max(e["scores"]["induction_gram"][-1])}
        per[rid]["textbook_on_grammar"] = per[rid]["H1"] and per[rid]["H4b"]
    for f in fams:
        rs = {k: v for k, v in per.items() if group_of(k) == f}
        if not rs:
            continue
        out[f] = {"n": len(rs), **{c: int(sum(v[c] for v in rs.values())) for c in ("H1", "H4a", "H4b", "H5", "textbook_on_grammar")},
                  "G_minus_main_paired": [rs[k]["G"] - per[f"main_s{k.rsplit('_s', 1)[1]}"]["G"] for k in sorted(rs)
                                          if f != "main" and f"main_s{k.rsplit('_s', 1)[1]}" in per]}
    sens = [v for k, v in per.items() if group_of(k).startswith("sens_")]
    out["all_sensitivity"] = {"n": len(sens), **{c: int(sum(v[c] for v in sens)) for c in ("H1", "H4a", "H4b", "H5", "textbook_on_grammar")}}
    return {"per_run": per, "by_family": out}


# ---------------------------------------------------------------------------------------------- X6 OOD Bayes
def check_x6() -> dict:
    from tfviz.pipeline import load_split

    rb, sb = load_split("ood_rand"), load_split("ood_shuffled")
    rand_pos = np.zeros(rb.tokens[:, 1:].shape, dtype=bool)
    rand_pos[:, 12:] = True  # same positions as evaluate._ood_accuracy
    shuf_pos = sb.is_copy[:, 1:] & (sb.pos_in_sent[:, 1:] >= 1)
    out = {}
    for name, b, pos in (("rand", rb, rand_pos), ("shuffled", sb, shuf_pos)):
        _, _, top = _bayes_batch(b.tokens)
        out[f"bayes_top1_{name}"] = float((top == b.tokens[:, 1:])[pos].mean())
    out["wording_models_copy_less_than_bayes"] = {k: out[f"bayes_top1_{k}"] >= 0.9 for k in ("rand", "shuffled")}
    return out


# ---------------------------------------------------------------------------------------------- layer-0 IS_gram
def check_layer0_isgram() -> dict:
    """Max IS_gram over layer-0 heads per run (layer-0 heads cannot implement induction: keys see only x_s)."""
    from tfviz.analyze import group_of, load_evals

    out = {}
    for rid, e in load_evals("test").items():
        if len(e["scores"]["induction_gram"]) >= 2 and group_of(rid) in ("main", "abl_attnonly", "gram_attnonly_sf", "gram_wide"):
            out[rid] = max(e["scores"]["induction_gram"][0])
    return out


def phase_checks() -> dict:
    """Run X1-X6 and write results/audit/checks.json."""
    from tfviz.pipeline import _write_json

    val_ref = oracle_reference("val")
    test_ref = oracle_reference("test", lam=val_ref["lam"])
    out = {"X1": check_x1(val_ref, test_ref)}
    log.info("X1 done: induction-style wording %s", out["X1"]["wording_induction_style"])
    out["X2"] = check_x2()
    out["X3"] = check_x3(val_ref)
    log.info("X3 done")
    out["X4"] = check_x4()
    log.info("X4 done")
    out["X5"] = check_x5()
    out["X6"] = check_x6()
    out["layer0_isgram"] = check_layer0_isgram()
    _write_json(AUDIT / "checks.json", out)
    return out


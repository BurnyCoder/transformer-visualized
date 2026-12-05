"""Pre-specified checks Y0-Y8 of audit 4 (reports/audit/prespec-2.md) and the `tfviz audit4` phase. CPU only.

Global context
--------------
Phase 1 (audit_indep.py) recomputes every decision-relevant number from the written definitions. The checks below
quantify how much the *wording* of the paper may claim from those numbers: exact tests for contrasts that the text
reads as effects (Y1), distances of per-seed values from their thresholds (Y2), stability of the val-selected heads
(Y3), agreement of the data generator with the Bayes reference (Y4), zero-probability inputs in the OOD probes (Y5),
intervals that leave the range of a bounded metric (Y6), the sensitivity of two scores to one definitional entry (Y7),
and the provenance of the (word, position) reference predictor (Y8). They are post hoc and change no preregistered
decision. They reuse the independent implementation in audit_indep.py, not the pipeline's metric code.

Output: results/audit/audit4/checks.json.
"""

from __future__ import annotations

import json
import logging
import math

import numpy as np
from scipy import stats

from tfviz import audit_indep as ai
from tfviz import data
from tfviz import grammar as g
from tfviz.paths import RESULTS, RUNS

log = logging.getLogger("tfviz.audit4")

# ---------------------------------------------------------------------------------------------------------------
# Y0 - configuration conformance (expected values transcribed from reports/planned-runs.md, preregistration
#      section 4 and addendum 1)
# ---------------------------------------------------------------------------------------------------------------
BASE_ARCH = dict(n_layers=2, d_model=32, n_heads=2, d_head=8, d_mlp=64, n_ctx=24, d_vocab=26, act_fn="relu",
                 positional_embedding_type="standard", attn_only=False, mlp_only=False)
TRAIN = dict(steps=20000, batch_size=256, warmup=500, min_lr_frac=0.1, weight_decay=0.01, betas=[0.9, 0.98], grad_clip=1.0)
SF_ATTN = {"attn_only": True, "positional_embedding_type": "shortformer"}
FAMILIES: dict[str, tuple[dict, str, float, float, range]] = {  # family: (arch changes, data kind, p_rep, lr, seeds)
    "main": ({}, "grammar", 0.5, 0.003, range(5)),
    "base_1layer": ({"n_layers": 1}, "grammar", 0.5, 0.003, range(5)),
    "base_mlponly": ({"mlp_only": True}, "grammar", 0.5, 0.003, range(5)),
    "abl_attnonly": ({"attn_only": True}, "grammar", 0.5, 0.003, range(5)),
    "ctrl_norep": ({}, "grammar", 0.0, 0.003, range(5)),
    "sens_lrlow": ({}, "grammar", 0.5, 0.001, range(3)),
    "sens_lrhigh": ({}, "grammar", 0.5, 0.009, range(3)),
    "sens_d16": ({"d_model": 16, "d_mlp": 32}, "grammar", 0.5, 0.003, range(3)),
    "sens_d64": ({"d_model": 64, "d_mlp": 128}, "grammar", 0.5, 0.003, range(3)),
    "sens_shortformer": ({"positional_embedding_type": "shortformer"}, "grammar", 0.5, 0.003, range(3)),
    "sens_prep025": ({}, "grammar", 0.25, 0.003, range(3)),
    "sens_prep075": ({}, "grammar", 0.75, 0.003, range(3)),
    "ind_spans": ({}, "random_spans", 0.5, 0.003, range(5)),
    "ind_spans_attnonly_sf": (SF_ATTN, "random_spans", 0.5, 0.003, range(5)),
    "gram_attnonly_sf": (SF_ATTN, "grammar", 0.5, 0.003, range(3)),
    "gram_wide": ({"d_model": 64, "d_head": 32, "d_mlp": 128}, "grammar", 0.5, 0.003, range(3)),
}
FAMILIES.update({f"pilot_standard_lr{lr}": ({}, "grammar", 0.5, lr, range(100, 103)) for lr in (0.0003, 0.001, 0.003)})


def check_y0() -> dict:
    """Every trained run's config matches its family; every metrics.jsonl ends at step 20,000 with a finite loss."""
    expected = {f"{fam}_s{s}": fam for fam, spec in FAMILIES.items() for s in spec[4]}
    found = sorted(p.parent.name for p in RUNS.glob("*/metrics.jsonl"))
    problems = []
    for rid in found:
        fam = expected.get(rid)
        if fam is None:
            problems.append(f"{rid}: not in the planned run matrix")
            continue
        changes, kind, p_rep, lr, _ = FAMILIES[fam]
        spec = json.loads((RUNS / rid / "config.json").read_text(encoding="utf-8"))
        cfg = spec["spec"]
        arch = {**BASE_ARCH, **changes}
        for k, v in arch.items():
            if k == "d_mlp" and arch["attn_only"]:
                continue  # no MLP blocks: d_mlp is unused
            if cfg["arch"].get(k) != v:
                problems.append(f"{rid}: arch.{k} = {cfg['arch'].get(k)} (expected {v})")
        for k, v in {**TRAIN, "lr": lr}.items():
            got = cfg["train"].get(k)
            same = math.isclose(got, v, rel_tol=1e-9) if isinstance(v, float) and isinstance(got, float) else got == v
            if not same:  # floats compared with a relative tolerance (3 x 0.003 is stored as 0.009000000000000001)
                problems.append(f"{rid}: train.{k} = {cfg['train'].get(k)} (expected {v})")
        if cfg["data"].get("kind", "grammar") != kind or cfg["data"].get("p_rep") != p_rep:
            problems.append(f"{rid}: data = {cfg['data']} (expected kind {kind}, p_rep {p_rep})")
        if cfg["seed"] != int(rid.rsplit("_s", 1)[1]) or spec.get("steps_override") is not None:
            problems.append(f"{rid}: seed {cfg['seed']} / steps_override {spec.get('steps_override')}")
        rows = [json.loads(l) for l in (RUNS / rid / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        losses = [r["train_loss"] for r in rows if r.get("train_loss") is not None]
        if rows[-1]["step"] != TRAIN["steps"] or not losses or not all(math.isfinite(x) for x in losses):
            problems.append(f"{rid}: last step {rows[-1]['step']}, non-finite training loss present: "
                            f"{not all(math.isfinite(x) for x in losses)}")
    missing = sorted(set(expected) - set(found))
    return {"n_runs_checked": len(found), "n_planned": len(expected), "missing": missing, "problems": problems,
            "pass": not problems and not missing}


# ---------------------------------------------------------------------------------------------------------------
# Y1 - exact tests and paired seed differences
# ---------------------------------------------------------------------------------------------------------------
def textbook_on_grammar(r: dict) -> bool:
    """H1 and H4(b) together: a prev-token head >= 0.4, an L1 head with IS_gram >= 0.4, and the K-wire cut between the
    val-selected heads lowering IS_gram by >= 50% (the grammar-side counterpart of the addendum's textbook circuit)."""
    hp, hi = r["heads_selected_on_val"]["prev"][1], r["heads_selected_on_val"]["induction"][1]
    drop = r["kwire_cut"][f"L0H{hp}->L1H{hi}"]["relative_drop"]
    return bool(max(r["prev_token"][0]) >= 0.4 and max(r["induction_gram"][1]) >= 0.4 and drop is not None and drop >= 0.5)


def fisher(a: int, n1: int, b: int, n2: int) -> dict:
    """Two-sided Fisher exact test of a/n1 vs b/n2 (scipy.stats.fisher_exact)."""
    res = stats.fisher_exact([[a, n1 - a], [b, n2 - b]], alternative="two-sided")
    return {"a": a, "n1": n1, "b": b, "n2": n2, "p": float(res.pvalue)}


def paired(x: list[float], y: list[float]) -> dict:
    """Mean of same-seed differences x - y with a 95% Student-t interval."""
    m, lo, hi = ai.t_interval(np.subtract(x, y))
    return {"n": len(x), "diffs": np.subtract(x, y).tolist(), "mean": m, "ci95": [lo, hi]}


def ambiguous_mask(tokens: np.ndarray, E: np.ndarray) -> np.ndarray:
    """E_amb (reports/audit/prespec.md X1b): E-positions with >= 2 distinct grammatical successors of x_t seen in x_0..x_t."""
    B, T = tokens.shape
    out = np.zeros_like(E)
    for t in range(T - 1):
        succ = ai.P_GRAM[tokens[:, t]] > 0  # (B, V) grammatical successors of the current token
        seen = np.zeros_like(succ)
        np.put_along_axis(seen, tokens[:, : t + 1], True, axis=1)  # words occurring at some s <= t
        out[:, t] = E[:, t] & ((succ & seen).sum(1) >= 2)
    return out


def check_y1(rec: dict, ref: dict) -> dict:
    """Fisher tests on seed counts (prespec-2 Y1, contrasts 1-6) and paired differences of test G."""
    R, V = rec["runs"], rec["span_verdicts"]
    tb = {rid: textbook_on_grammar(r) for rid, r in R.items() if "kwire_cut" in r}
    count = lambda ids: sum(tb[i] for i in ids)  # noqa: E731
    main = [f"main_s{i}" for i in range(5)]
    sens = sorted(r for r in tb if r.startswith("sens_"))
    a1 = sum(V[f"ind_spans_s{i}"]["textbook_circuit"] for i in range(5))
    h1 = sum(max(R[r]["prev_token"][0]) >= 0.4 and max(R[r]["induction_gram"][1]) >= 0.4 for r in main)
    main_spans = sum(V[r]["textbook_circuit"] for r in main)
    tests = {
        "1_A1_vs_main_textbook_on_grammar": fisher(a1, 5, count(main), 5),
        "2_A1_vs_main_H1": fisher(a1, 5, int(h1), 5),
        "3_sens_lrhigh_vs_main": fisher(count([f"sens_lrhigh_s{i}" for i in range(3)]), 3, count(main), 5),
        "4_sens_shortformer_vs_main": fisher(count([f"sens_shortformer_s{i}" for i in range(3)]), 3, count(main), 5),
        "5_all_sensitivity_vs_main": fisher(count(sens), len(sens), count(main), 5),
        "6_A1_vs_main_on_heldout_spans": fisher(a1, 5, main_spans, 5),
    }
    G = lambda fam, n: [R[f"{fam}_s{i}"]["G"] for i in range(n)]  # noqa: E731
    pairs = {
        "main_minus_base_1layer": paired(G("main", 5), G("base_1layer", 5)),
        "main_minus_abl_attnonly": paired(G("main", 5), G("abl_attnonly", 5)),
        "gram_wide_minus_main": paired(G("gram_wide", 3), G("main", 3)),
        "gram_wide_minus_sens_d64": paired(G("gram_wide", 3), G("sens_d64", 3)),
        "main_minus_gram_attnonly_sf": paired(G("main", 3), G("gram_attnonly_sf", 3)),
    }
    # G on the ambiguous subset of E (needs per-position losses, recomputed here with the independent forward pass).
    tok, M = ref["test"].tokens, ref["test_masks"]
    Eamb = ambiguous_mask(tok, M["E"])
    big, bay = ref["test_nll_bigram"], ref["test_nll_bayes"]
    gamb = {}
    for fam in ("main", "base_1layer"):
        for i in range(5):
            W, arch = ai.load_run(f"{fam}_s{i}")
            nll = ai.next_token_nll(ai.forward(W, arch, tok)["logits"], tok)
            gamb[f"{fam}_s{i}"] = float((big[Eamb] - nll[Eamb]).sum() / (big[Eamb] - bay[Eamb]).sum())
    pairs["main_minus_base_1layer_on_E_amb"] = paired([gamb[f"main_s{i}"] for i in range(5)],
                                                      [gamb[f"base_1layer_s{i}"] for i in range(5)])
    return {"textbook_on_grammar": tb, "fisher": tests, "paired_G": pairs, "G_E_amb": gamb,
            "frac_E_ambiguous": float(Eamb.sum() / M["E"].sum())}


# ---------------------------------------------------------------------------------------------------------------
# Y2 - threshold margins and decisions under shifted thresholds
# ---------------------------------------------------------------------------------------------------------------
def criteria(rec: dict) -> dict[str, dict]:
    """Per-seed criterion values: {criterion: {"op": ">=" or "<=", "thr": t, "values": {run: v}}}."""
    R, V = rec["runs"], rec["span_verdicts"]
    main, ctrl = [f"main_s{i}" for i in range(5)], [f"ctrl_norep_s{i}" for i in range(5)]
    sel = lambda r, k: R[r]["heads_selected_on_val"][k][1]  # noqa: E731
    c = {
        "H1_prev": (">=", 0.4, {r: max(R[r]["prev_token"][0]) for r in main}),
        "H1_isgram": (">=", 0.4, {r: max(R[r]["induction_gram"][1]) for r in main}),
        "H3_ratio": (">=", 0.5, {r: R[r]["H3"]["ratio"] for r in main}),
        "H4b_drop": (">=", 0.5, {r: R[r]["kwire_cut"][f"L0H{sel(r, 'prev')}->L1H{sel(r, 'induction')}"]["relative_drop"] for r in main}),
        "H5_copying": (">=", 0.7, {r: R[r]["copying_score"][1][sel(r, "induction")] for r in main}),
        "H7_isgram": ("<=", 0.2, {r: max(R[r]["induction_gram"][1]) for r in ctrl}),
        "H7_G": ("<=", 0.1, {r: R[r]["G"] for r in ctrl}),
    }
    for fam, key in (("ind_spans", "A1"), ("ind_spans_attnonly_sf", "A2")):
        ids = [f"{fam}_s{i}" for i in range(5)]
        c[f"{key}_prev"] = (">=", 0.4, {r: V[r]["prev_score"] for r in ids})
        c[f"{key}_induction"] = (">=", 0.4, {r: V[r]["induction"] for r in ids})
        c[f"{key}_drop"] = (">=", 0.5, {r: V[r]["single_head_k_cut_drop"] for r in ids})
    return {k: {"op": op, "thr": t, "values": v} for k, (op, t, v) in c.items()}


def check_y2(rec: dict) -> dict:
    """Margins value - threshold per seed and the per-seed decisions with every threshold shifted by -0.05 / +0.05."""
    C = criteria(rec)
    passes = lambda c, d: {r: (v >= c["thr"] + d) if c["op"] == ">=" else (v <= c["thr"] + d)  # noqa: E731
                           for r, v in c["values"].items()}
    margins = {k: {r: round(v - c["thr"], 3) for r, v in c["values"].items()} for k, c in C.items()}
    groups = {"H1": ["H1_prev", "H1_isgram"], "H3": ["H3_ratio"], "H5": ["H5_copying"], "H7": ["H7_isgram", "H7_G"],
              "A1": ["A1_prev", "A1_induction", "A1_drop"], "A2": ["A2_prev", "A2_induction", "A2_drop"]}
    shifted = {}
    for d in (-0.05, 0.0, 0.05):
        row = {}
        for h, ks in groups.items():
            ps = [passes(C[k], d) for k in ks]
            n = sum(all(p[r] for p in ps) for r in ps[0])
            row[h] = {"n_pass": n, "status": ai.per_seed_status([True] * n + [False] * (len(ps[0]) - n))}
        # H4 needs (a) the K-composition argmax as well; (a) has no threshold.
        R = rec["runs"]
        h4 = 0
        for r, v in C["H4b_drop"]["values"].items():
            K = np.array(R[r]["composition_K"])
            a = tuple(int(i) for i in np.unravel_index(np.argmax(K), K.shape))
            sel = (R[r]["heads_selected_on_val"]["prev"][1], R[r]["heads_selected_on_val"]["induction"][1])
            h4 += bool(a == sel and v >= 0.5 + d)
        row["H4"] = {"n_pass": h4, "status": ai.per_seed_status([True] * h4 + [False] * (5 - h4))}
        shifted[f"{d:+.2f}"] = row
    flips = sorted(h for h in shifted["+0.00"] if len({shifted[d][h]["status"] for d in shifted}) > 1)
    return {"margins": margins, "shifted": shifted, "threshold_sensitive": flips}


# ---------------------------------------------------------------------------------------------------------------
# Y3 - head-selection stability
# ---------------------------------------------------------------------------------------------------------------
def check_y3(rec: dict, ref: dict) -> dict:
    """Val-selected head vs the test argmax, and the val margin (best - second best), for 2-layer grammar runs."""
    out = {}
    for rid, r in rec["runs"].items():
        if r["arch"]["n_layers"] < 2:
            continue
        W, arch = ai.load_run(rid)
        f = ai.forward(W, arch, ref["val2k"].tokens)
        pv = ai.prev_token_score(f["patterns"][0])
        iv = ai.induction_mass(f["patterns"][-1], ref["val2k"].tokens, ref["val2k_E"])
        out[rid] = {"prev_same_on_test": int(np.argmax(r["prev_token"][0])) == int(np.argmax(pv)),
                    "induction_same_on_test": int(np.argmax(r["induction_gram"][1])) == int(np.argmax(iv)),
                    "prev_val_margin": float(np.sort(pv)[-1] - np.sort(pv)[-2]),
                    "induction_val_margin": float(np.sort(iv)[-1] - np.sort(iv)[-2])}
    fam = lambda p: [v for k, v in out.items() if k.startswith(p)]  # noqa: E731
    return {"runs": out, "n": len(out),
            "prev_same": sum(v["prev_same_on_test"] for v in out.values()),
            "induction_same": sum(v["induction_same_on_test"] for v in out.values()),
            "main_prev_same": sum(v["prev_same_on_test"] for v in fam("main_s")),
            "main_induction_same": sum(v["induction_same_on_test"] for v in fam("main_s")),
            "main_min_margin": min(min(v["prev_val_margin"], v["induction_val_margin"]) for v in fam("main_s"))}


# ---------------------------------------------------------------------------------------------------------------
# Y4 - agreement between the data generator and the Bayes reference
# ---------------------------------------------------------------------------------------------------------------
def calibration_gap(tokens: np.ndarray, B: int = 2000, seed: int = 2026) -> dict:
    """D = mean over masked positions of (-log p*(x_{t+1}) - H(p*_t)) with a percentile cluster bootstrap CI.

    For a correct posterior predictive p*, E[-log p*(x_{t+1}) | prefix] = H(p*_t) at every position (the expected
    log loss of the true conditional is its entropy, Cover & Thomas 2006, ch. 2), so D has expectation 0 on any mask
    that depends on the prefix only.
    """
    probs, pi, zero = ai.bayes_batch(tokens)
    assert not zero.any()
    y = tokens[:, 1:]
    nll = -np.log(np.take_along_axis(probs, y[..., None], -1)[..., 0])
    H = -(np.where(probs > 0, probs * np.log(np.where(probs > 0, probs, 1.0)), 0.0)).sum(-1)
    d = nll - H
    M = ai.masks_from_prefix(tokens, pi)
    rng = np.random.default_rng(seed)
    out = {}
    for k in ("E", "A"):
        s, n = np.where(M[k], d, 0.0).sum(1), M[k].sum(1)
        idx = rng.integers(0, len(s), size=(B, len(s)))
        boot = s[idx].sum(1) / n[idx].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out[k] = {"D": float(s.sum() / n.sum()), "ci95": [float(lo), float(hi)], "n_pos": int(n.sum()),
                  "covers_0": bool(lo <= 0.0 <= hi)}
    return out


def generator_frequencies(b: data.Batch) -> dict:
    """Copy rate, copy-source uniformity, within-class word uniformity and class transitions (latent labels)."""
    first = (b.pos_in_sent == 0) & (b.sent_idx >= 1)  # first visible token of every sentence slot k >= 1
    n_slots, n_copy = int(first.sum()), int(b.is_copy[first].sum())
    ci = stats.binomtest(n_copy, n_slots, 0.5).proportion_ci(confidence_level=0.95)
    chi = {}
    k_of, src = b.sent_idx[first & b.is_copy], b.copy_src[first & b.is_copy]
    for k in range(2, int(k_of.max()) + 1):
        obs = np.bincount(src[k_of == k], minlength=k)
        if obs.sum() >= 5 * k:  # expected count >= 5 per cell
            chi[f"copy_source_k{k}"] = float(stats.chisquare(obs).pvalue)
    fresh = (b.sent_idx >= 0) & ~b.is_copy
    cls_of = {w: c for c, (ws, _) in ai.PREREG_GRAMMAR.items() for w in ws}
    tok_cls = np.array([cls_of[w] for w in g.VOCAB])
    for c, (ws, _) in ai.PREREG_GRAMMAR.items():
        if len(ws) >= 2:
            obs = np.array([(b.tokens[fresh] == g.VOCAB.index(w)).sum() for w in ws])
            chi[f"words_{c}"] = float(stats.chisquare(obs).pvalue)
    same = fresh[:, :-1] & fresh[:, 1:] & (b.sent_idx[:, :-1] == b.sent_idx[:, 1:])  # transition inside one fresh sentence
    cur, nxt = tok_cls[b.tokens[:, :-1]][same], tok_cls[b.tokens[:, 1:]][same]
    trans = {}
    for c in ("DET_S", "VERB"):  # the two classes with a random next class
        nexts = list(ai.PREREG_GRAMMAR[c][1])
        obs = np.array([(nxt[cur == c] == c2).sum() for c2 in nexts])
        exp = np.array([ai.PREREG_GRAMMAR[c][1][c2] for c2 in nexts]) * obs.sum()
        chi[f"transition_{c}"] = float(stats.chisquare(obs, exp).pvalue)
        trans[c] = {c2: float(o / obs.sum()) for c2, o in zip(nexts, obs)}
    return {"copy_rate": n_copy / n_slots, "copy_rate_ci95": [float(ci.low), float(ci.high)], "n_slots": n_slots,
            "transition_freq": trans, "chi2_p": chi, "min_chi2_p": min(chi.values())}


def check_y4(ref: dict) -> dict:
    """D on test and on 50,000 fresh sequences (spawn key (99,)); generator frequencies on the fresh sequences."""
    fresh = data.sample_sequences(np.random.default_rng(np.random.SeedSequence(data.ROOT_ENTROPY, spawn_key=(99,))), 50_000)
    out = {"test": calibration_gap(ref["test"].tokens), "fresh": calibration_gap(fresh.tokens),
           "frequencies": generator_frequencies(fresh)}
    out["pass"] = bool(all(out[s][k]["covers_0"] for s in ("test", "fresh") for k in ("E", "A"))
                       and out["frequencies"]["min_chi2_p"] >= 0.001)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Y5 - zero-probability inputs in the OOD probes
# ---------------------------------------------------------------------------------------------------------------
def check_y5() -> dict:
    """Share of scored OOD positions whose visible prefix is impossible under the training distribution."""
    from tfviz import oracles
    from tfviz.pipeline import load_split

    out = {}
    for name in ("ood_rand", "ood_shuffled"):
        b = load_split(name)
        if name == "ood_rand":
            pos = np.zeros(b.tokens[:, 1:].shape, dtype=bool)
            pos[:, 12:] = True  # second copy (as in evaluate.py)
        else:
            pos = b.is_copy[:, 1:] & (b.pos_in_sent[:, 1:] >= 1)
        _, _, zero = ai.bayes_batch(b.tokens)
        probs_cf, _ = oracles.bayes_probs(b.tokens)  # the pipeline's closed form, as used for the reported top-1
        top1_cf = (probs_cf.argmax(-1) == b.tokens[:, 1:])[pos].mean()
        bigram_top1 = (ai.P_GRAM[b.tokens[:, :-1]].argmax(-1) == b.tokens[:, 1:])[pos].mean()
        out[name] = {"n_scored": int(pos.sum()), "share_zero_probability_prefix": float(zero[pos].mean()),
                     "closed_form_top1": float(top1_cf), "bigram_row_top1": float(bigram_top1)}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Y6 - across-seed intervals of bounded metrics
# ---------------------------------------------------------------------------------------------------------------
BOUNDED = {"G": (-math.inf, 1.0), "isgram": (0.0, 1.0), "prev": (0.0, 1.0), "isrand": (0.0, 1.0),
           "ood_rand_top1": (0.0, 1.0), "ood_shuffled_top1": (0.0, 1.0)}


def check_y6() -> dict:
    """Flag every family t-interval (as in analyze.group_table) whose bounds leave the metric's range; n=3 min-max."""
    evals = {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in RUNS.glob("*/eval_test.json")
             if not p.parent.name.startswith("pilot")}
    fams = sorted({rid.rsplit("_s", 1)[0] for rid in evals if "_s" in rid})
    get = {"G": lambda e: e["G"]["mean"], "isgram": lambda e: max(e["scores"]["induction_gram"][-1]),
           "prev": lambda e: max(e["scores"]["prev_token"][0]), "isrand": lambda e: max(e["scores"]["induction_rand"][-1]),
           "ood_rand_top1": lambda e: e["ood"]["rand_second_copy_top1"],
           "ood_shuffled_top1": lambda e: e["ood"]["shuffled_copy_top1"]}
    flags, minmax = [], {}
    for fam in fams:
        es = [evals[r] for r in sorted(evals) if r.rsplit("_s", 1)[0] == fam]
        for k, f in get.items():
            v = [f(e) for e in es]
            m, lo, hi = ai.t_interval(v)
            lo_b, hi_b = BOUNDED[k]
            if lo < lo_b or hi > hi_b:
                flags.append({"family": fam, "metric": k, "n": len(v), "mean": m, "ci95": [lo, hi],
                              "min": min(v), "max": max(v)})
            if len(v) == 3:
                minmax[f"{fam}_{k}"] = [min(v), max(v)]
    return {"flags": flags, "n_flags": len(flags), "seed_minmax_n3": minmax}


# ---------------------------------------------------------------------------------------------------------------
# Y7 - definitional sensitivity of the previous-token score and IS_rand
# ---------------------------------------------------------------------------------------------------------------
def check_y7(rec: dict, ref: dict) -> dict:
    """(a) prev-token score without the t=1 -> BOS entry (main seeds, test); (b) IS_rand without the t=span entry."""
    from tfviz.pipeline import load_split

    tok = ref["test"].tokens
    a = {}
    for i in range(5):
        rid = f"main_s{i}"
        W, arch = ai.load_run(rid)
        A0 = ai.forward(W, arch, tok)["patterns"][0]
        t = np.arange(2, tok.shape[1])
        narrow = A0[:, :, t, t - 1].mean(dim=(0, 2)).numpy()
        a[rid] = {"with_bos_entry": max(rec["runs"][rid]["prev_token"][0]), "without_bos_entry": float(narrow.max())}
    n_with = sum(v["with_bos_entry"] >= 0.4 for v in a.values())
    n_without = sum(v["without_bos_entry"] >= 0.4 for v in a.values())
    rb = load_split("ood_rand").tokens
    span = 11
    b = {}
    for rid, r in rec["runs"].items():
        W, arch = ai.load_run(rid)
        A = ai.forward(W, arch, rb)["patterns"][-1]
        t = np.arange(span, rb.shape[1])  # queries t >= span: key t - (span - 1)
        diag = A[:, :, t, t - (span - 1)].numpy()  # (B, H, len(t))
        stored = json.loads((RUNS / rid / "eval_test.json").read_text(encoding="utf-8"))["scores"]["induction_rand"][-1]
        b[rid] = {"broad_max": float(diag.mean((0, 2)).max()), "narrow_max": float(diag[:, :, 1:].mean((0, 2)).max()),
                  "stored_max": float(max(stored))}
    return {"prev_without_bos": a, "n_main_prev_pass_with": int(n_with), "n_main_prev_pass_without": int(n_without),
            "isrand": b, "isrand_broad_matches_stored": max(abs(v["broad_max"] - v["stored_max"]) for v in b.values())}


# ---------------------------------------------------------------------------------------------------------------
# Y8 - provenance of the (word, position) reference predictor
# ---------------------------------------------------------------------------------------------------------------
def check_y8() -> dict:
    """Regenerate results/exploratory_position_bigram.json with the committed function, on val and test."""
    from tfviz import explore

    old = json.loads((RESULTS / "exploratory_position_bigram.json").read_text(encoding="utf-8"))
    new = explore.position_bigram_reference()
    (RESULTS / "exploratory_position_bigram.json").write_text(json.dumps(new, indent=1), encoding="utf-8")
    return {"stored_before": old, "regenerated": new,
            "G_val_diff": abs(old["G_val"] - new["G_val"]), "replaced": old != new}


# ---------------------------------------------------------------------------------------------------------------
# Phase entry point
# ---------------------------------------------------------------------------------------------------------------
def phase_audit4(force: bool = False, **_) -> dict:
    """`tfviz audit4`: Phase 1 recomputation (if missing or --force), then Y0-Y8 -> results/audit/audit4/checks.json."""
    ref = ai.build_reference()
    rec_path = ai.OUT / "recompute.json"
    rec = ai.recompute_all(ref) if force or not rec_path.exists() else json.loads(rec_path.read_text(encoding="utf-8"))
    out = {"prespec": "reports/audit/prespec-2.md", "device": "cpu"}
    for name, fn in (("Y0", check_y0), ("Y1", lambda: check_y1(rec, ref)), ("Y2", lambda: check_y2(rec)),
                     ("Y3", lambda: check_y3(rec, ref)), ("Y4", lambda: check_y4(ref)), ("Y5", check_y5),
                     ("Y6", check_y6), ("Y7", lambda: check_y7(rec, ref)), ("Y8", check_y8)):
        out[name] = fn()
        log.info("%s done: %s", name, json.dumps(out[name], default=str)[:600])
    (ai.OUT / "checks.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out

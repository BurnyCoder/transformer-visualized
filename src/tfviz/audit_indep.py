"""Independent recomputation for audit 4 (pre-specified in reports/audit/prespec-2.md, Phase 1). CPU only.

Global context
--------------
Every confirmatory decision of the study (H1-H7 in reports/preregistration.md, A1/A2 in
reports/preregistration-addendum-1.md) rests on numbers that the pipeline's own code computed: oracles.py, metrics.py,
circuits.py, ablations.py, evaluate.py. An error in that code would propagate silently into every table. This module
recomputes those numbers a second time, *on purpose duplicating* the pipeline, from the written definitions only:

* the grammar is transcribed from the table in preregistration section 2 (not read from grammar.py);
* the Bayes-optimal predictor is written from the generative process in section 2 (not from oracles.py);
* the transformer forward pass is written from the equations of Elhage et al. 2021, "A Mathematical Framework for
  Transformer Circuits" (https://transformer-circuits.pub/2021/framework/index.html), in float64, directly from the
  stored safetensors (not through TransformerLens);
* metrics (masks, G, previous-token score, IS_gram, the H3 mean ablation, the K-wire cut, the OV copying score,
  K-composition) and the decision rules are written from preregistration sections 3 and 5 and the addendum.

Only I/O is reused: hash-verified splits (pipeline.load_split), the data generator (data.py, for the held-out random
spans), token ids (grammar.VOCAB) and the stored weights. tests/test_audit_indep.py checks the pieces against
independent references (TransformerLens logits, brute-force Bayes enumeration, grammar.bigram_matrix).

Output: results/audit/audit4/recompute.json, comparing every recomputed value with the stored one under the tolerances
fixed in prespec-2 (1e-4 on point values, 5e-3 on bootstrap CI endpoints, identical heads and decisions).
"""

from __future__ import annotations

import json
import logging
import math

import numpy as np
import torch
from safetensors.torch import load_file

from tfviz import data
from tfviz import grammar as g
from tfviz.paths import RESULTS, RUNS

log = logging.getLogger("tfviz.audit4")
OUT = RESULTS / "audit" / "audit4"

RHO = 0.5  # p_rep of the main data (preregistration section 2)
TOL_POINT, TOL_CI = 1e-4, 5e-3  # pre-set tolerances (prespec-2, Phase 1)
G_IH_FROZEN = 0.8705  # frozen validation yardstick for H2 (preregistration section 3)

# ---------------------------------------------------------------------------------------------------------------
# 1. Grammar, transcribed from the table in reports/preregistration.md section 2
# ---------------------------------------------------------------------------------------------------------------
PREREG_GRAMMAR: dict[str, tuple[list[str], dict[str, float]]] = {  # class: (its words, {next class: probability})
    "BOS": (["<bos>"], {"DET_S": 1.0}),
    ".": (["."], {"DET_S": 1.0}),
    "DET_S": (["the", "a"], {"ADJ": 0.4, "ANIMAL": 0.6}),
    "ADJ": (["big", "small", "happy"], {"ANIMAL": 1.0}),
    "ANIMAL": (["cat", "dog", "fox", "pig", "hen"], {"VERB": 1.0}),
    "VERB": (["sat", "ran", "hid", "slept"], {".": 0.4, "PREP": 0.6}),
    "PREP": (["on", "under", "near"], {"DET_O": 1.0}),
    "DET_O": (["my", "your"], {"PLACE": 1.0}),
    "PLACE": (["bed", "box", "rug", "log", "mat"], {".": 1.0}),
}
# Split hashes transcribed from the table in preregistration section 2 (SHA-256 of the token arrays).
PREREG_HASHES: dict[str, str] = {
    "val": "0a72ea1fc00d0f17cd59a284791e087d9d2f251a44bc983c47130dd54770355b",
    "test": "556266fff605c7f19679df7d2960b5438f9e0f8abd484858fb13924a653eecf7",
    "ood_rand": "dd483d15fcb2678b43b43fb25c2ebe84e7ae036940ba9931aa7e2590f561292e",
    "ood_shuffled": "5c49fd00a537d28704eb90eca5fdb00696b01164ecbadc13737b90fe1d11b8c5",
}


def transcribed_bigram() -> np.ndarray:
    """P[t, t'] = P(class(t') | class(t)) / |class(t')| from PREREG_GRAMMAR, indexed by grammar.VOCAB ids (26 x 26)."""
    V = len(g.VOCAB)
    cls_of = {w: c for c, (ws, _) in PREREG_GRAMMAR.items() for w in ws}  # word -> its class
    P = np.zeros((V, V))
    for w, c in cls_of.items():  # current token w of class c
        for c2, p in PREREG_GRAMMAR[c][1].items():  # every next class with its probability
            nxt = PREREG_GRAMMAR[c2][0]
            for w2 in nxt:  # the word is uniform inside its class (section 2)
                P[g.VOCAB.index(w), g.VOCAB.index(w2)] = p / len(nxt)
    return P


P_GRAM = transcribed_bigram()
END, BOS = g.VOCAB.index("."), g.VOCAB.index("<bos>")
_H_ROW = -(np.where(P_GRAM > 0, P_GRAM * np.log(np.where(P_GRAM > 0, P_GRAM, 1.0)), 0.0)).sum(1)  # grammar entropy


# ---------------------------------------------------------------------------------------------------------------
# 2. Bayes-optimal predictor, written from the generative process (section 2)
# ---------------------------------------------------------------------------------------------------------------
def bayes_sequence(seq: np.ndarray, rho: float = RHO, P: np.ndarray = P_GRAM) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Posterior predictive p*(x_{t+1} | x_0..x_t) for t = 0..T-2 of one sequence.

    Generative process: BOS, then sentences; sentence k >= 1 is with probability rho a copy of a uniformly chosen
    earlier sentence j < k (prior rho/k each), otherwise a fresh grammar draw (prior 1 - rho; sentence 0 is always
    fresh). The hypothesis of the current sentence is independent of how earlier sentences were generated, and the
    earlier sentences are fully visible, so the posterior only needs, for the current partial sentence c:
      w_fresh = (1 - rho [K >= 1]) * prod_i P(c_i | c_{i-1})     (grammar likelihood, starting after "." or BOS)
      w_j     = rho / K * [sentence j starts with c]             (exact prefix agreement)
    and p*(w) = (w_fresh P(w | x_t) + sum_j w_j [sentence_j[|c|] = w]) / (w_fresh + sum_j w_j).

    Returns (probs (T-1, V), pi (T-1,) posterior copy belief, zero (T-1,) True where the visible prefix has probability
    0 under the generative process; there the predictive falls back to the grammar row P(. | x_t)).
    """
    T, V = len(seq), P.shape[0]
    probs, pi, zero = np.zeros((T - 1, V)), np.zeros(T - 1), np.zeros(T - 1, dtype=bool)
    sents: list[tuple[int, ...]] = []  # completed earlier sentences, each ending with "."
    cur: list[int] = []  # current partial sentence (never contains ".")
    w_fresh, past_zero = 1.0, False  # fresh weight of cur; whether an earlier sentence already had probability 0
    for t in range(T - 1):
        x = int(seq[t])
        if t > 0:  # x_0 is BOS, which only starts the first sentence
            K = len(sents)
            if x == END:  # cur + "." completes a sentence: check it had positive probability, then start a new one
                full = tuple(cur) + (END,)
                prev = cur[-1] if cur else (END if sents else BOS)
                p_sent = w_fresh * P[prev, END] + sum(rho / K for s in sents if s == full)  # fresh + matching copies
                past_zero |= p_sent == 0.0
                sents.append(full)
                cur, w_fresh = [], 1.0 - rho  # every later sentence has K >= 1, so its fresh prior is 1 - rho
            else:
                prev = cur[-1] if cur else (END if sents else BOS)
                w_fresh *= P[prev, x]  # grammar likelihood of the new token
                cur.append(x)
        K, m = len(sents), len(cur)
        p = w_fresh * P[x]  # fresh hypothesis predicts the grammar row of the current token
        w_copy = 0.0
        for s in sents:
            if s[:m] == tuple(cur):  # copy of s is still consistent with the prefix (p is a fresh array)
                p[s[m]] += rho / K
                w_copy += rho / K
        total = w_fresh + w_copy
        if total == 0.0 or past_zero:  # visible prefix impossible under the generative process
            zero[t] = True
            probs[t] = P[x]
            pi[t] = w_copy / total if total > 0 else 0.0
        else:
            probs[t], pi[t] = p / total, w_copy / total
    return probs, pi, zero


def bayes_batch(tokens: np.ndarray, rho: float = RHO) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """bayes_sequence over a (B, T) batch -> probs (B, T-1, V), pi (B, T-1), zero (B, T-1)."""
    out = [bayes_sequence(s, rho) for s in tokens]
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out]), np.stack([o[2] for o in out])


def masks_from_prefix(tokens: np.ndarray, pi: np.ndarray) -> dict[str, np.ndarray]:
    """Masks E, F, S1, A over prediction positions t = 0..T-2 (preregistration section 3).

    H_t is the grammar entropy of P(. | x_t); K_t the number of completed sentences in x_0..x_t (count of ".").
    """
    x = tokens[:, :-1]
    H = _H_ROW[x]
    K = np.cumsum(x == END, axis=1)
    nd = H > 1e-12  # deterministic rows (after a place word) have entropy exactly 0
    return {"E": (pi >= 0.9) & nd, "F": (K >= 1) & (pi <= 0.1) & nd, "S1": (K == 0) & nd, "A": np.ones_like(nd)}


# ---------------------------------------------------------------------------------------------------------------
# 3. Forward pass in float64, written from Elhage et al. 2021 (no TransformerLens)
# ---------------------------------------------------------------------------------------------------------------
def load_run(rid: str) -> tuple[dict[str, torch.Tensor], dict]:
    """Stored weights (float64) and architecture of a run. Trained runs keep it in config['spec']['arch']."""
    cfg = json.loads((RUNS / rid / "config.json").read_text(encoding="utf-8"))
    arch = cfg["spec"]["arch"] if "spec" in cfg else cfg["arch"]
    W = {k: v.double() for k, v in load_file(str(RUNS / rid / "final.safetensors")).items()}
    return W, arch


def _b(W: dict, key: str) -> torch.Tensor | float:
    """A bias if it was stored, else 0 (the study freezes every bias at zero and does not store them)."""
    return W[key] if key in W else 0.0


@torch.no_grad()
def forward(W: dict, arch: dict, tokens: np.ndarray, ablate: tuple | None = None, kcut: tuple | None = None) -> dict:
    """Logits, attention patterns and per-head outputs of a bias-free, LayerNorm-free transformer.

    resid_0 = W_E[x] + W_pos (standard) or W_E[x] (shortformer: positions are added to the query and key inputs of
    every layer instead, Press et al. 2021, https://arxiv.org/abs/2012.15832). Each layer:
      A^h = softmax(causal(q^h k^h^T / sqrt(d_head))), q = qk_in W_Q, k = qk_in W_K, v = resid W_V,
      head output h = A^h v^h W_O^h; resid += sum_h output; then (unless attention-only) resid += ReLU(resid W_in) W_out.
    logits = resid W_U.
    ablate = (layer, head, mean (T, d_model)): replace that head's output by the given per-position mean (H3).
    kcut = (h0, h1): subtract layer-0 head h0's output from layer-1 head h1's key input only (direct path; H4b).
    """
    x = torch.as_tensor(tokens, dtype=torch.long)
    T = x.shape[1]
    sf = arch["positional_embedding_type"] == "shortformer"
    pos = W["pos_embed.W_pos"][:T]
    resid = W["embed.W_E"][x] + (0.0 if sf else pos)
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    scale = math.sqrt(arch["d_head"])
    pats, heads = [], []
    for l in range(arch["n_layers"]):
        p = f"blocks.{l}."
        qk_in = resid + pos if sf else resid
        q = torch.einsum("btd,hde->bhte", qk_in, W[p + "attn.W_Q"]) + _b_heads(W, p + "attn.b_Q")
        k = torch.einsum("btd,hde->bhte", qk_in, W[p + "attn.W_K"]) + _b_heads(W, p + "attn.b_K")
        if kcut is not None and l == 1:
            h0, h1 = kcut
            k_in = qk_in - heads[0][:, :, h0]  # remove the layer-0 head's write from this head's key input only
            bK = W.get(p + "attn.b_K")
            k[:, h1] = k_in @ W[p + "attn.W_K"][h1] + (bK[h1] if bK is not None else 0.0)
        v = torch.einsum("btd,hde->bhte", resid, W[p + "attn.W_V"]) + _b_heads(W, p + "attn.b_V")
        scores = (q @ k.transpose(-1, -2)) / scale
        A = torch.softmax(scores.masked_fill(~causal, float("-inf")), dim=-1)
        out = torch.einsum("bhte,hed->bthd", A @ v, W[p + "attn.W_O"])  # (B, T, H, d_model)
        if ablate is not None and ablate[0] == l:
            out[:, :, ablate[1]] = ablate[2][:T]
        resid = resid + out.sum(2) + _b(W, p + "attn.b_O")
        if not arch["attn_only"]:
            resid = resid + torch.relu(resid @ W[p + "mlp.W_in"] + _b(W, p + "mlp.b_in")) @ W[p + "mlp.W_out"] + _b(W, p + "mlp.b_out")
        pats.append(A)
        heads.append(out)
    return {"logits": resid @ W["unembed.W_U"] + _b(W, "unembed.b_U"), "patterns": pats, "heads": heads}


def _b_heads(W: dict, key: str):
    """Per-head bias (H, d_head) broadcast to (1, H, 1, d_head), or 0."""
    return W[key][None, :, None, :] if key in W else 0.0


def next_token_nll(logits: torch.Tensor, tokens: np.ndarray) -> np.ndarray:
    """-log softmax(logits_t)[x_{t+1}] for t = 0..T-2, (B, T-1) float64."""
    lp = torch.log_softmax(logits[:, :-1], dim=-1)
    y = torch.as_tensor(tokens[:, 1:], dtype=torch.long)
    return (-lp.gather(-1, y[..., None])[..., 0]).numpy()


# ---------------------------------------------------------------------------------------------------------------
# 4. Metrics (preregistration sections 3 and 5)
# ---------------------------------------------------------------------------------------------------------------
def prev_token_score(A: torch.Tensor) -> np.ndarray:
    """Per head: mean attention from t to t-1 over every sequence and every t >= 1 (ARENA ch. 1.2). A: (B, H, T, T)."""
    T = A.shape[-1]
    t = torch.arange(1, T)
    return A[:, :, t, t - 1].mean(dim=(0, 2)).numpy()


def induction_targets(tokens: np.ndarray) -> np.ndarray:
    """tgt[b, t, u] = True iff u = s + 1 for some s < t with x_s = x_t (the token after an earlier copy of x_t)."""
    T = tokens.shape[1]
    m = (tokens[:, :, None] == tokens[:, None, :]) & np.tril(np.ones((T, T), dtype=bool), k=-1)[None]
    tgt = np.zeros_like(m)
    tgt[:, :, 1:] = m[:, :, :-1]
    return tgt


def induction_mass(A: torch.Tensor, tokens: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per head: attention mass on induction targets, averaged over the query positions in mask (B, T-1)."""
    tgt = torch.as_tensor(induction_targets(tokens))
    mass = (A * tgt[:, None]).sum(-1)[:, :, :-1].numpy()  # (B, H, T-1) query positions 0..T-2
    return np.array([mass[:, h][mask].mean() for h in range(A.shape[1])])


def pooled_loss(nll: np.ndarray, mask: np.ndarray) -> float:
    """Mean loss over all masked positions (pooled across sequences)."""
    return float(nll[mask].mean())


def gain_and_ci(nll_m: np.ndarray, nll_big: np.ndarray, nll_bay: np.ndarray, E: np.ndarray, B: int = 10_000,
                seed: int = 2026) -> tuple[float, list[float]]:
    """G = (L_E[bigram] - L_E[model]) / (L_E[bigram] - L_E[Bayes]) with a percentile cluster bootstrap over sequences.

    Positions are pooled, so G = sum(bigram - model) / sum(bigram - Bayes) over masked positions; resampling sequences
    with replacement keeps all positions of a sequence together (Field & Welsh 2007, https://doi.org/10.1111/j.1467-9868.2007.00593.x).
    """
    num = np.where(E, nll_big - nll_m, 0.0).sum(1)  # per-sequence numerator sums
    den = np.where(E, nll_big - nll_bay, 0.0).sum(1)
    G = float(num.sum() / den.sum())
    rng = np.random.default_rng(seed)
    N, out = len(num), []
    for i in range(0, B, 1000):
        idx = rng.integers(0, N, size=(min(1000, B - i), N))
        out.append(num[idx].sum(1) / den[idx].sum(1))
    lo, hi = np.percentile(np.concatenate(out), [2.5, 97.5])
    return G, [float(lo), float(hi)]


def copying_score(W: dict, l: int, h: int) -> float:
    """Re(sum lambda) / sum |lambda| over the eigenvalues of W_E[1:] W_V W_O W_U[:, 1:] (BOS row/column removed).

    Elhage et al. 2021, section "Copying / Primitive In-Context Learning" (positive eigenvalues = copying).
    The 25 x 25 matrix has the same non-zero eigenvalues as the d_head x d_head product.
    """
    keep = [i for i in range(len(g.VOCAB)) if i != BOS]
    M = (W["embed.W_E"][keep] @ W[f"blocks.{l}.attn.W_V"][h] @ W[f"blocks.{l}.attn.W_O"][h] @ W["unembed.W_U"][:, keep]).numpy()
    lam = np.linalg.eigvals(M)
    return float(lam.sum().real / np.abs(lam).sum())


def k_composition(W: dict, arch: dict) -> np.ndarray:
    """K[h0, h1] = ||OV_{0,h0} QK_{1,h1}^T||_F / (||OV|| ||QK||), OV = W_V W_O, QK = W_Q W_K^T (row-vector convention).

    Elhage et al. 2021, section "Virtual weights and composition"; the same as TransformerLens all_composition_scores("K").
    """
    H = arch["n_heads"]
    K = np.zeros((H, H))
    for h0 in range(H):
        OV = W["blocks.0.attn.W_V"][h0] @ W["blocks.0.attn.W_O"][h0]
        for h1 in range(H):
            QK = W["blocks.1.attn.W_Q"][h1] @ W["blocks.1.attn.W_K"][h1].T
            K[h0, h1] = float(torch.linalg.norm(OV @ QK.T) / (torch.linalg.norm(OV) * torch.linalg.norm(QK)))
    return K


def t_interval(x) -> tuple[float, float, float]:
    """Mean and 95% Student-t interval across seeds."""
    from scipy import stats

    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / math.sqrt(len(x))
    q = stats.t.ppf(0.975, len(x) - 1)
    return float(m), float(m - q * se), float(m + q * se)


# ---------------------------------------------------------------------------------------------------------------
# 5. Per-run recomputation
# ---------------------------------------------------------------------------------------------------------------
def recompute_grammar_run(rid: str, ref: dict) -> dict:
    """All decision-relevant numbers of one grammar-trained (or untrained / hand-crafted) run, on val[:2000] and test."""
    W, arch = load_run(rid)
    L, H = arch["n_layers"], arch["n_heads"]
    # Head selection on val[:2000] (preregistration section 5).
    fv = forward(W, arch, ref["val2k"].tokens)
    prev_v = prev_token_score(fv["patterns"][0])
    ind_v = induction_mass(fv["patterns"][-1], ref["val2k"].tokens, ref["val2k_E"])
    prev_h, ind_h = int(np.argmax(prev_v)), int(np.argmax(ind_v))
    # Test split: losses, G, scores.
    tok = ref["test"].tokens
    ft = forward(W, arch, tok)
    nll = next_token_nll(ft["logits"], tok)
    M = ref["test_masks"]
    out = {"arch": arch, "heads_selected_on_val": {"prev": [0, prev_h], "induction": [L - 1, ind_h]},
           "losses": {k: pooled_loss(nll, m) for k, m in M.items()},
           "n_pos": {k: int(m.sum()) for k, m in M.items()}}
    out["G"], out["G_ci95"] = gain_and_ci(nll, ref["test_nll_bigram"], ref["test_nll_bayes"], M["E"])
    out["prev_token"] = [prev_token_score(A).tolist() for A in ft["patterns"]]
    out["induction_gram"] = [induction_mass(A, tok, M["E"]).tolist() for A in ft["patterns"]]
    # H3: mean-ablate the val-selected induction head with its per-position mean over val[:2000].
    mean = fv["heads"][L - 1][:, :, ind_h].mean(0)  # (T, d_model)
    nll_abl = next_token_nll(forward(W, arch, tok, ablate=(L - 1, ind_h, mean))["logits"], tok)
    L_E, L_E_abl, L_E_big = out["losses"]["E"], pooled_loss(nll_abl, M["E"]), pooled_loss(ref["test_nll_bigram"], M["E"])
    out["H3"] = {"numerator": L_E_abl - L_E, "denominator": L_E_big - L_E, "ratio": (L_E_abl - L_E) / (L_E_big - L_E)}
    # Weight-based scores.
    out["copying_score"] = [[copying_score(W, l, h) for h in range(H)] for l in range(L)]
    if L >= 2:
        out["composition_K"] = k_composition(W, arch).tolist()
        cuts = {}
        for h0 in range(H):
            for h1 in range(H):
                base = out["induction_gram"][1][h1]
                cut = float(induction_mass(forward(W, arch, tok, kcut=(h0, h1))["patterns"][1], tok, M["E"])[h1])
                cuts[f"L0H{h0}->L1H{h1}"] = {"isgram_base": base, "isgram_cut": cut,
                                             "relative_drop": 1 - cut / base if base > 0 else None}
        out["kwire_cut"] = cuts
    return out


def span_verdict(rid: str, b: data.Batch) -> dict:
    """Addendum-1 textbook-circuit verdict of one run on the held-out random spans."""
    W, arch = load_run(rid)
    f = forward(W, arch, b.tokens)
    cm = b.is_copy[:, 1:] & (b.pos_in_sent[:, 1:] >= 1)  # next token inside a copied span, not its first token
    prev = prev_token_score(f["patterns"][0])
    ind = induction_mass(f["patterns"][-1], b.tokens, cm)
    h0, h1 = int(np.argmax(prev)), int(np.argmax(ind))
    cut = float(induction_mass(forward(W, arch, b.tokens, kcut=(h0, h1))["patterns"][1], b.tokens, cm)[h1])
    drop = 1 - cut / ind[h1]
    return {"prev_head": h0, "induction_head": h1, "prev_score": float(prev[h0]), "induction": float(ind[h1]),
            "single_head_k_cut_drop": float(drop),
            "textbook_circuit": bool(prev[h0] >= 0.4 and ind[h1] >= 0.4 and drop >= 0.5)}


# ---------------------------------------------------------------------------------------------------------------
# 6. Decision rules, transcribed from reports/preregistration.yaml and the addendum
# ---------------------------------------------------------------------------------------------------------------
def per_seed_status(passes: list[bool]) -> str:
    """Supported if >= 4/5 seeds pass, falsified if <= 2/5, inconclusive at 3/5 (section 5)."""
    n = sum(passes)
    return "supported" if n >= 4 else "falsified" if n <= 2 else "inconclusive"


def decide(R: dict, finite: dict) -> dict:
    """Re-decide H1-H7 from recomputed values R[run_id]; finite[run_id] is False if the run's training loss diverged."""
    main = [f"main_s{i}" for i in range(5)]
    ok = lambda r, cond: bool(finite.get(r, True) and cond)  # non-finite loss counts as not passing
    d = {}
    h1 = [ok(r, max(R[r]["prev_token"][0]) >= 0.4 and max(R[r]["induction_gram"][1]) >= 0.4) for r in main]
    d["H1"] = {"per_seed": h1, "status": per_seed_status(h1)}
    Gs = [R[r]["G"] for r in main]
    mG = float(np.mean(Gs))
    if mG >= 0.7 * G_IH_FROZEN and all(R[r]["G_ci95"][0] > 0 for r in main):
        s2 = "supported"
    elif mG < 0.3 * G_IH_FROZEN:
        s2 = "falsified"
    else:
        s2 = "inconclusive"
    d["H2"] = {"mean_G": mG, "status": s2}
    h3 = [ok(r, R[r]["H3"]["ratio"] >= 0.5) for r in main]
    d["H3"] = {"per_seed": h3, "status": per_seed_status(h3)}
    h4 = []
    for r in main:
        K = np.array(R[r]["composition_K"])
        a = tuple(int(i) for i in np.unravel_index(np.argmax(K), K.shape))
        hp, hi = R[r]["heads_selected_on_val"]["prev"][1], R[r]["heads_selected_on_val"]["induction"][1]
        drop = R[r]["kwire_cut"][f"L0H{hp}->L1H{hi}"]["relative_drop"]
        h4.append(ok(r, a == (hp, hi) and drop >= 0.5))
    d["H4"] = {"per_seed": h4, "status": per_seed_status(h4)}
    h5 = [ok(r, R[r]["copying_score"][1][R[r]["heads_selected_on_val"]["induction"][1]] >= 0.7) for r in main]
    d["H5"] = {"per_seed": h5, "status": per_seed_status(h5)}
    one = [R[f"base_1layer_s{i}"]["G"] for i in range(5)]
    m2, lo2, hi2 = t_interval(Gs)
    m1, lo1, hi1 = t_interval(one)
    if m1 <= 0.5 * m2 and hi1 < lo2:
        s6 = "supported"
    elif m1 > 0.8 * m2:
        s6 = "falsified"
    else:
        s6 = "inconclusive"
    d["H6a"] = {"mean_G_1layer": m1, "mean_G_2layer": m2, "status": s6}
    mm = float(np.mean([R[f"base_mlponly_s{i}"]["G"] for i in range(5)]))
    d["H6b"] = {"mean_G": mm, "status": "supported" if abs(mm) <= 0.05 else "falsified" if abs(mm) > 0.15 else "inconclusive"}
    ctrl = [f"ctrl_norep_s{i}" for i in range(5)]
    h7 = [ok(r, max(R[r]["induction_gram"][1]) <= 0.2 and R[r]["G"] <= 0.1) for r in ctrl]
    d["H7"] = {"per_seed": h7, "status": per_seed_status(h7)}
    return d


# ---------------------------------------------------------------------------------------------------------------
# 7. Comparison with the stored values and the phase entry point
# ---------------------------------------------------------------------------------------------------------------
def _diffs(stored, mine, prefix: str, out: dict) -> None:
    """Flatten nested lists/dicts of numbers and record |stored - mine| under dotted keys."""
    if isinstance(stored, dict):
        for k in stored:
            if k in mine:
                _diffs(stored[k], mine[k], f"{prefix}.{k}", out)
    elif isinstance(stored, (list, tuple)):
        for i, (s, m) in enumerate(zip(stored, mine)):
            _diffs(s, m, f"{prefix}[{i}]", out)
    elif isinstance(stored, (int, float)) and isinstance(mine, (int, float)):
        if math.isfinite(stored) and math.isfinite(mine):
            out[prefix] = abs(float(stored) - float(mine))
        elif not (math.isnan(stored) and math.isnan(mine)):  # one side undefined, the other not
            out[prefix] = float("inf")


def compare_run(rid: str, mine: dict) -> dict:
    """Differences between the stored eval_test.json and the recomputation, with the pre-set tolerances."""
    e = json.loads((RUNS / rid / "eval_test.json").read_text(encoding="utf-8"))
    point, ci = {}, {}
    _diffs({k: v["mean"] for k, v in e["losses"].items()}, mine["losses"], "loss", point)
    _diffs(e["G"]["mean"], mine["G"], "G", point)
    _diffs(e["G"]["ci95"], mine["G_ci95"], "G_ci95", ci)
    _diffs(e["scores"]["prev_token"], mine["prev_token"], "prev_token", point)
    _diffs(e["scores"]["induction_gram"], mine["induction_gram"], "induction_gram", point)
    _diffs(e["circuits"]["copying_score"], mine["copying_score"], "copying_score", point)
    h3s = e["H3_gain_removed_by_mean_ablating_induction_head"]["mean"]
    if abs(mine["H3"]["denominator"]) >= 0.01:
        point["H3_ratio"] = abs(h3s - mine["H3"]["ratio"])
    else:  # tiny denominator (no-repeat control): compare the numerator implied by the stored ratio
        point["H3_numerator"] = abs(h3s * mine["H3"]["denominator"] - mine["H3"]["numerator"])
    if "kwire_cut" in mine and e.get("kwire_cut"):
        _diffs(e["kwire_cut"], mine["kwire_cut"], "kwire_cut", point)
    if "composition_K" in mine and "composition" in e["circuits"]:
        _diffs(e["circuits"]["composition"]["K"], mine["composition_K"], "composition_K", point)
    n_pos_ok = all(e["losses"][k]["n_pos"] == mine["n_pos"][k] for k in e["losses"])
    heads_ok = e["heads_selected_on_val"] == mine["heads_selected_on_val"]
    worst_p = max(point, key=point.get)
    return {"max_point_diff": point[worst_p], "max_point_key": worst_p, "max_ci_diff": max(ci.values()),
            "heads_equal": heads_ok, "n_pos_equal": n_pos_ok,
            "within_tolerance": bool(point[worst_p] <= TOL_POINT and max(ci.values()) <= TOL_CI and heads_ok and n_pos_ok),
            "over_tolerance": {k: v for k, v in point.items() if v > TOL_POINT}}


def grammar_run_ids() -> list[str]:
    """Every grammar-trained, untrained and hand-crafted run with a test evaluation (no pilots, no random-span runs)."""
    return sorted(p.parent.name for p in RUNS.glob("*/eval_test.json") if not p.parent.name.startswith("pilot"))


def build_reference() -> dict:
    """Splits (hash-verified), independent Bayes posteriors, masks and oracle losses on val[:2000] / val / test."""
    from tfviz.pipeline import load_split

    ref, hashes = {}, {}
    for name in PREREG_HASHES:
        b = load_split(name)  # verifies the stored manifest hash
        hashes[name] = data.tokens_hash(b.tokens) == PREREG_HASHES[name]
        ref[name] = b
    for name in ("val", "test"):
        tok = ref[name].tokens
        probs, pi, zero = bayes_batch(tok)
        y = tok[:, 1:]
        ref[f"{name}_nll_bayes"] = -np.log(np.take_along_axis(probs, y[..., None], -1)[..., 0])
        ref[f"{name}_nll_bigram"] = -np.log(P_GRAM[tok[:, :-1], y])
        ref[f"{name}_masks"] = masks_from_prefix(tok, pi)
        ref[f"{name}_zero_prob"] = int(zero.sum())
    ref["val2k"] = ref["val"].subset(slice(0, 2000))
    ref["val2k_E"] = ref["val_masks"]["E"][:2000]
    ref["hashes_match_prereg"] = hashes
    return ref


def _final_loss_finite(rid: str) -> bool:
    """Training loss at the last logged step is finite (untrained / hand-crafted runs have no log: True)."""
    p = RUNS / rid / "metrics.jsonl"
    if not p.exists():
        return True
    last = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()][-1]
    return all(math.isfinite(v) for k, v in last.items() if "loss" in k and isinstance(v, (int, float)))


def recompute_all(ref: dict | None = None) -> dict:
    """Phase 1 of audit 4: recompute, re-decide and compare. Writes results/audit/audit4/recompute.json."""
    ref = ref if ref is not None else build_reference()
    oracle = {}
    for name in ("val", "test"):  # data-only references vs the stored oracle files
        st = json.loads((RESULTS / "oracles" / f"{name}.json").read_text(encoding="utf-8"))["losses"]
        M = ref[f"{name}_masks"]
        oracle[name] = {f"{o}_{k}": {"mine": pooled_loss(ref[f"{name}_nll_{o}"], M[k]), "stored": st[o][k]["mean"],
                                     "n_pos_mine": int(M[k].sum()), "n_pos_stored": st[o][k]["n_pos"]}
                        for o in ("bayes", "bigram") for k in ("E", "F", "S1", "A")}
    R, cmp = {}, {}
    for rid in grammar_run_ids():
        R[rid] = recompute_grammar_run(rid, ref)
        cmp[rid] = compare_run(rid, R[rid])
        log.info("%s: max point diff %.2e (%s), CI diff %.2e, heads %s", rid, cmp[rid]["max_point_diff"],
                 cmp[rid]["max_point_key"], cmp[rid]["max_ci_diff"], cmp[rid]["heads_equal"])
    finite = {rid: _final_loss_finite(rid) for rid in R}
    decisions = decide(R, finite)
    stored_dec = {h["id"]: h["status"] for h in json.loads((RESULTS / "hypotheses.json").read_text(encoding="utf-8"))}
    # Addendum 1 on the held-out random spans.
    spans = data.sample_random_spans(np.random.default_rng(np.random.SeedSequence(data.ROOT_ENTROPY, spawn_key=(7,))),
                                     2000, data.N_CTX, data.P_REP)
    ic = json.loads((RESULTS / "induction_check.json").read_text(encoding="utf-8"))
    span_hash_ok = data.tokens_hash(spans.tokens) == ic["split"]["sha256"]
    V, vcmp = {}, {}
    for rid in sorted(p.parent.name for p in RUNS.glob("ind_spans*/final.safetensors")) + [f"main_s{i}" for i in range(5)]:
        V[rid] = span_verdict(rid, spans)
        s = ic[rid]
        vcmp[rid] = {"same_heads": s["prev_head"] == V[rid]["prev_head"] and s["induction_head"] == V[rid]["induction_head"],
                     "same_verdict": s["textbook_circuit"] == V[rid]["textbook_circuit"],
                     "max_diff": max(abs(s[k] - V[rid][k]) for k in ("prev_score", "induction", "single_head_k_cut_drop"))}
    for fam, key in (("ind_spans_s", "A1"), ("ind_spans_attnonly_sf_s", "A2")):
        passes = [V[f"{fam}{i}"]["textbook_circuit"] for i in range(5)]
        decisions[key] = {"per_seed": passes, "status": per_seed_status(passes)}
    res = {
        "prespec": "reports/audit/prespec-2.md",
        "device": "cpu",
        "split_hashes_match_prereg": ref["hashes_match_prereg"],
        "zero_probability_positions": {"val": ref["val_zero_prob"], "test": ref["test_zero_prob"]},
        "oracles": oracle,
        "runs": R,
        "comparison": cmp,
        "span_split_hash_matches": span_hash_ok,
        "span_verdicts": V,
        "span_comparison": vcmp,
        "decisions": decisions,
        "stored_decisions": stored_dec,
        "summary": {
            "n_runs": len(R),
            "max_point_diff": max(c["max_point_diff"] for c in cmp.values()),
            "max_ci_diff": max(c["max_ci_diff"] for c in cmp.values()),
            "runs_within_tolerance": sum(c["within_tolerance"] for c in cmp.values()),
            "heads_equal": sum(c["heads_equal"] for c in cmp.values()),
            "span_runs": len(V),
            "span_max_diff": max(c["max_diff"] for c in vcmp.values()),
            "span_verdicts_equal": sum(c["same_verdict"] and c["same_heads"] for c in vcmp.values()),
            "oracle_max_diff": max(abs(v["mine"] - v["stored"]) for o in oracle.values() for v in o.values()),
            "decisions_equal": all(decisions[k]["status"] == stored_dec[k] for k in stored_dec),
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "recompute.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log.info("summary: %s", json.dumps(res["summary"]))
    return res

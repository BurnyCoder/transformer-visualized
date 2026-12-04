# Pre-specification of the independent audit's post-hoc checks

**Written:** 2026-12-04, before any of the checks below was computed. It is committed before the code that runs them.
**Status:** post-hoc and exploratory. None of these checks changes a preregistered decision (H1–H7 in
[../preregistration.md](../preregistration.md), A1/A2 in [../preregistration-addendum-1.md](../preregistration-addendum-1.md)).
Their only effect is on the *wording* of claims, via the rules below.
**Code:** `src/tfviz/audit.py` (phase `uv run tfviz audit`, CPU only). **Outputs:** `results/audit/`.

**Common rules.**
- Heads are those selected on val[:2000] (`heads_selected_on_val` in each run's `eval_val.json`).
- Statistics are computed on the test split unless stated otherwise.
- Every check is reported per seed, then as the seed mean with a 95% t-interval (`metrics.t_interval`).
- Same-seed runs of different families share their training-data stream and their initialisation seed
  (`data.train_rng(seed)`), so comparisons between families are **paired by seed**.

## Before the checks: CPU drift check

The ten sensitivity runs whose evaluation stopped are evaluated on the CPU, unlike the other evaluations, which ran
on the GPU. To bound the effect of this, `main_s0` is re-evaluated on the CPU (into `results/audit/cpu_drift/`;
stored files are not touched) and compared with its stored GPU evaluation.

Pass condition, fixed now:
- |Δ| ≤ 1e-4 for every loss, for G and for every head score;
- the same val-selected heads;
- the head-selection margin (best minus second-best score) exceeds the largest |Δ|.

If it fails, the CPU evaluations are reported as not comparable and are kept out of every pooled number.

## X1: does layer 1 do more than look up the class-appropriate earlier word?

The concern is that IS_gram (attention mass on {s+1 : x_s = x_t}) cannot tell an induction head from a head that
attends to earlier words of the class that grammatically follows x_t. Two observations motivate it: 1-layer models
reach a mean max IS_gram of 0.59, and layer-0 heads reach 0.36–0.80. In this grammar every induction target is also
such a "class-successor" word.

- **(a) Class-successor oracle (loss-based, primary).**
  - Definition:
    `p_t = λ_c · q_t + (1 − λ_c) · P_g(· | x_t)`, where
    `q_t(w) ∝ P_g(w | x_t) · #{s ≤ t : x_s = w}`, and c = class(x_t).
  - q_t is copying from context restricted to, and weighted by, grammatical successors; pure bigram is used when
    q_t is empty.
  - λ is fitted per class on the full val split by the same grid search as `oracles.fit_ih_lambda`.
  - Report G_class on test, next to G_IH (test) and the models.
  - This oracle uses no information about which earlier word *preceded* a candidate, so a 1-layer model can
    implement it.
- **(b) Ambiguous subset E_amb ⊂ E.**
  - Definition: E-positions whose candidate set {distinct w : P_g(w | x_t) > 0 and w occurs at some s ≤ t} has
    ≥ 2 distinct words. This uses the visible prefix only.
  - On E_amb a class lookup cannot single out the copied word; matching the current word to an earlier occurrence can.
  - Report G restricted to E_amb, with bigram and Bayes restricted to E_amb, for main, base_1layer, abl_attnonly,
    the hand-crafted model, and the IH, class-successor and Bayes oracles.
- **(c) Attention statistic on E_amb** (val-selected induction head; for 1-layer models the head with max IS_gram,
  which is the val-selected head).
  - Definitions:
    - targets T_t = {s+1 : x_s = x_t, s < t};
    - candidate positions C_t = {s ≤ t : P_g(x_s | x_t) > 0};
    - T_t ⊆ C_t holds by construction of the grammar.
  - The statistic is the mean over E_amb of `A(T_t) / A(C_t) − |T_t| / |C_t|`, where A(·) is the head's attention
    mass on those positions; queries with A(C_t) = 0 are dropped.
  - It is 0 for a head that spreads its candidate attention uniformly and is positive for a head that prefers the
    induction targets among the candidates.
- **Wording rule.**
  - The trained models' layer-1 behaviour is called "induction-style attention" only if
    (c)(main) − (c)(base_1layer) ≥ 0.10 in ≥ 4/5 same-seed pairs.
  - Otherwise it is called "attention to class-appropriate earlier words (IS_gram ≥ 0.4)", and the text states that
    IS_gram does not separate the two.
  - (b) is reported in either case.

## X2: robustness of H5's copying score (decision unchanged)

The preregistered copying score (Σλ / Σ|λ| over the eigenvalues of W_E W_OV W_U) uses the raw token embedding,
although a layer-1 head reads tokens after MLP0 has transformed them.

- **Primary variant:** the same eigenvalue score with the effective embedding
  `W_E_eff = W_E + MLP0(W_E + mean_p W_pos)`. Shortformer and attention-only models have no position in the
  residual and no MLP0 respectively, and use the terms that exist.
- **Secondary variant:** an IOI-style top-k copy fraction. It is the fraction of tokens w ≠ BOS for which w is among
  the top-5 entries of `W_E_eff[w] · W_OV · W_U`. The recipe is checked against Wang et al. 2022
  (arXiv 2211.00593) before use, and any difference is disclosed.
- Report both for the val-selected induction head of every main seed and the hand-crafted model.
- H5 stays decided by the preregistered score.

## X3: controls for the exploratory input cuts (Table C)

Computed on val[:2000] with the same heads as Table C.

- Recompute Table C (zero-style subtraction of layer-0 writes from one side of a layer-1 head).
- **(i) Mean replacement.** Instead of subtracting a write, replace it with its per-position mean over the same
  sequences. Done for the single-head key cut and for the "all layer 0 + MLP0" key and query cuts.
- **(ii) Total-effect single-head key cut.** The key input of the layer-1 head becomes
  `resid − w_h0 + [MLP0(resid_mid0 − w_h0) − MLP0(resid_mid0)]`.
  This removes the head's direct write and the change it causes in MLP0's output, on the key side only.
- **Wording rule.**
  - "Removes most of the induction attention in every seed" is allowed only if every seed shows a relative drop
    ≥ 0.5 for that cut.
  - "The query side matters less" is allowed only if the key-side drop exceeds the query-side drop in ≥ 4/5 seeds.
  - Otherwise the per-seed numbers are reported without that summary.

## X4: the attention-only + shortformer random-span runs (A2)

These checks are descriptive, with no thresholds.

- `explore.offset_profile` and the duplicate-token score of every layer-0 head.
- **Positional-shortcut test** (in the spirit of Kawata et al. 2025, arXiv 2512.18634).
  - At copy positions of the held-out random-span split, take each query's induction mass and the distance
    d = t − (s*+1) to its nearest target.
  - Report the partial Spearman correlation ρ(mass, d | t): rank-transform all three, regress the ranks of mass
    and of d on rank(t), and correlate the residuals.
  - The 95% CI comes from a cluster bootstrap over sequences (B = 2,000).
  - Reported for A1 and A2 seeds.
- **Copy performance:** loss and top-1 on held-out copy positions for A1 and A2 (from the same forward pass).
- **Split-half robustness of A1/A2 verdicts.** Select the previous-token and induction heads on sequences
  0–999 of the held-out split, then compute scores, cut drop and verdict on sequences 1000–1999. Report how many
  verdicts change.
- No Bayes floor is computed for random spans: span boundaries are unmarked, so the exact posterior needs a sum
  over segmentations. This omission is disclosed.
- From these runs' `metrics.jsonl` only `train_loss` is used; its other fields are grammar-validation metrics
  of a model trained on random spans.

## X5: sensitivity runs (descriptive)

For each of the 21 sensitivity runs and the 3 + 3 grammar-trained addendum runs, compute the per-run criteria used for
the main seeds:
- H1-style: max L0 prev ≥ 0.4 and max last-layer IS_gram ≥ 0.4;
- H4-style: (a) argmax K-composition = selected heads, and (b) K-wire-cut drop ≥ 0.5;
- H5-style: copying score ≥ 0.7;
- "textbook on grammar": H1-style and H4(b)-style together.

Report counts k/n per family and the paired same-seed difference of G against main for seeds 0–2. No hypothesis
is decided. Text that generalises the main-seed dissociation must cite these counts.

## X6: Bayes reference on the OOD probes

Compute the exact Bayes predictor's top-1 accuracy, with prior p = 0.5, at the same positions as the models'
OOD numbers:
- `ood_rand`: predictions inside the second copy;
- `ood_shuffled`: copy positions after the first word.

On an input with zero probability under the fresh hypothesis and no earlier sentence, the closed form falls back to
the bigram row (`oracles._bayes_one`). This is reported as is.

**Wording rule.**
- If Bayes copies (top-1 ≥ 0.9) where the models do not, the text says the models copy less than the
  Bayes-optimal reader on these probes.
- If Bayes does not copy either, the text says the probe is outside what the training distribution rewards.

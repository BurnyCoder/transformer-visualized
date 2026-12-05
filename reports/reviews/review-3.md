<!-- Generated from docs/templates/review-3.template.md by `uv run tfviz numbers`. Edit the template. -->
# Review 3: independent audit (2026-12-05)

An audit done without relying on reviews 1 and 2. It re-derived every decision from the saved weights, ran six
post-hoc checks whose definitions and wording rules were committed before they were computed
([../audit/prespec.md](../audit/prespec.md)), checked every cited source, and corrected the paper, README, reports,
figures and web text. **No GPU was used:** all model work is CPU inference on the trained weights, and nothing was
retrained.

*Erratum pointer (added 2026-12-05):* a later independent audit, [review 4](review-4.md), revised some of the
wording this review introduced (the sensitivity and out-of-distribution statements, the label of `gram_wide`). The
findings below are left as written.

## Scope and method

1. **Freeze.** SHA-256 of every results file before the audit (`results/audit/manifest_before.json`); raw results of the
   addendum, attention-only and sensitivity runs committed as produced.
2. **Finish the stopped pipeline.** Ten sensitivity runs had no test evaluation (the GPU chain had stopped); they were
   evaluated on the CPU. A CPU re-evaluation of `main_s0` differs from its GPU evaluation by at most
   1.1e-07 (pre-set tolerance 1e-4): **passed**.
3. **Independent recomputation** (`uv run tfviz audit` → `results/audit/recompute.json`). A float64 numpy forward pass
   written from the equations, not from the project's metric code, recomputes G, previous-token score, IS_gram,
   induction mass, the H3 ablation ratio, the K-wire-cut drop and the copying score for 20 decision runs
   (main, 1-layer, MLP-only, no-repeat, A1, A2). It is tested against TransformerLens logits for every architecture
   variant.
   - largest absolute difference from the stored values: 8e-05;
   - the same val-selected heads: 20/20;
   - H1–H7, A1 and A2 re-decided from rules transcribed again from the preregistration: agree;
   - split hashes: 6/6 match the preregistration;
   - frozen validation references: bigram 1.2970, IH 0.2576, Bayes 0.1031,
     G_IH 0.8705;
   - closed-form Bayes vs brute-force enumeration: max difference 2e-16;
   - bootstrap CI endpoints recomputed: max difference 5e-05.
4. **Post-hoc checks X1–X6** (below).
5. **Citation audit.** Every cited source was opened and checked against the claim it supports; links were checked by
   `scripts/check_links.py`: of 166 external URLs, 164 load, 2 refuse automated
   clients (DOI landing pages, both resolvable in Crossref) and 0 are broken; 50 of
   50 page anchors are found after fixing one (`results/audit/links_review3.json`, the run reported
   here; later runs are in `links.json`).

## Findings

Severity: **major** = a claim in the paper or README was wrong or not supported; **minor** = a factual slip, a missing
disclosure or a presentation problem that does not change a conclusion. Every decision (H1–H7, A1, A2) is unchanged.

| # | severity | finding | evidence | fix |
|---|---|---|---|---|
| F1 | major | IS_gram, the preregistered induction score on the grammar, cannot separate induction from attention to class-appropriate earlier words. In this grammar every induction target is also such a word. | 1-layer models (no layer-to-layer composition) reach max IS_gram 0.592 vs main 0.615; layer-0 heads reach 0.04–0.60. X1(c): main − 1-layer statistic 0.077, 0.276, 0.126, -0.464, 0.230, ≥ 0.10 in only 3/5 seeds. | Wording rule applied: "*attention to class-appropriate earlier words*" instead of "induction-style attention". H1 and H4 stay decided as preregistered; limitation 2 in the paper. |
| F2 | major | The discussion said removing layer-0 attention and MLP0 from the keys "removes most of it in every seed; the query side matters less". | X3: drops 0.43, 0.74, 0.73, 0.44, 0.81 (zero-style) and 0.19, 0.99, 0.68, 0.89, 0.94 (mean replacement); key side larger in 4/5 seeds with zero cuts, 0/5 with mean cuts. | Replaced by the per-seed numbers and the statement that the comparison depends on the ablation baseline. Total-effect cut added. |
| F3 | major (reporting) | Addendum 1 was decided (A1 supported, A2 falsified) but reported nowhere; every Appendix F value and the attention-only row of the paper rendered "pending". | `results/induction_check.json`. | Reported in the paper (Section "Addendum 1", Appendix F), README, [outcome file](../preregistration-addendum-1-outcome.md) and [experiment 05](../experiments/05-addendum1/experiment.md); erratum for "standard synthetic task". |
| F4 | major | "Gradient descent does not form the textbook circuit" was stated without the sensitivity runs, which were never reported. | Textbook circuit in 2/21 sensitivity runs (sens_lrhigh_s2, sens_shortformer_s1); the pilot's lr is the largest in its grid. | Section "Sensitivity", [experiment 04](../experiments/04-sensitivity/experiment.md), limitation 5. |
| F5 | major (one claim) | "Copying is gated by grammar" implied the models behave as the data reward. | X6: the Bayes-optimal reader copies shuffled sentences (top-1 0.997); the main models reach 0.177. On random words Bayes gets 0.025. | Reworded: the models copy only grammatical continuations, more strictly than optimal. |
| F6 | minor | The H5 copying score uses the raw token embedding, although the layer-1 head reads tokens after MLP0. | X2 with the effective embedding: 0.63, 0.94, 0.54, 0.46, 0.78 (2/5 ≥ 0.7); IOI-style top-5 copy fraction 0.48, 0.40, 0.40, 0.32, 0.48. | Reported as robustness; H5 stays falsified under both. |
| F7 | minor | Term importance was shown for seed 0 only and computed on the first 2,000 test sequences without saying so; truncating the path expansion is not monotone in path order for three seeds. | `run_main_s*_ti*_E` keys. | All seeds shown with integer ticks; both facts disclosed. |
| F8 | minor | Theorem applied where it does not bind: H6a's rationale cites Sanford et al.'s h·m·p = Ω(n) bound. | It is a worst-case bound for exact solution with an unspecified constant; our 1-layer models have h·m·p = 2·32·32 bits at n = 24. | Rationale corrected in the discussion. |
| F9 | minor | Splits mixed in the main table (validation oracles next to test models); IH oracle described as "last occurrence" (it is uniform over all earlier occurrences); a "best L1 IS_gram" column that held a layer-0 value; the 4/5 seed-rule caption applied to the mean-based H2/H6a/H6b; tolerance stated as 1e-8 while logits were tested at 1e-7; the K-composition line drawn as if it held for every model; empty deviations section in the preregistration; incomplete run counts; "`tfviz all` regenerates everything" (the paper phase was missing). | Code and file inspection. | Test oracle rows added (validation values kept as the frozen yardstick); descriptions, captions and counts generated from results; logits test tightened to 1e-8 (passes); deviations appended; `paper` added to `tfviz all`. |
| F10 | minor | Citation problems: ARENA described as *training* on repeated random tokens (it only evaluates on them); Kawata et al.'s shortcut is positional; Aoyama et al. study 2-layer GPT-2 pretraining on natural text; Bietti et al.'s data only inspired ours; Edelman et al.'s author order; the Framework paper's own trained models used LayerNorm; a misquote in `circuits.py`; a broken anchor in `ablations.py`; missing sources for AdamW, cosine decay, clipping, √d scaling, attention sinks, Nelder–Mead, Gibbs' inequality, the bootstrap and the 1/√d composition baseline. | Full-text checks of each source. | Fixed in the paper, `refs.bib`, README, reports and code comments; the missing references added. |
| F11 | minor | `induction_score_rand` follows ARENA's recipe, whose diagonal includes one entry (the query right after BOS) that is not an induction target. | ARENA `solutions.py`. | Disclosed in the paper. |

## Post-hoc checks (pre-specified in [prespec.md](../audit/prespec.md))

- **X1, class lookup vs induction.** Class-successor oracle G = 0.545 on E and 0.222 on the
  ambiguous subset E_amb (30% of E). On E_amb: main 0.956, 1-layer 0.731,
  attention-only 0.796, hand-crafted 0.806, IH oracle 0.826. The 2-layer models
  tell the candidates apart; their selected head's attention statistic does not show it consistently (main
  0.324, 0.443, 0.367, -0.226, 0.433, 1-layer 0.247, 0.167, 0.241, 0.238, 0.203, hand-crafted 0.471).
- **X2, H5 robustness.** See F6. Hand-crafted model: eigenvalue score 1.00, top-5
  0.92.
- **X3, cut controls.** See F2. Total-effect single-head key cut 0.18, 0.66, 0.63, 0.12, 0.64 vs direct single-head cut
  -0.03, 0.29, 0.10, 0.07, 0.10: larger in every seed, consistent with a K-composition routed through MLP0 that the direct
  tests cannot see. Path patching is the confirming test and was not run.
- **X4, A2.** No previous-token head (best score 0.05, 0.04, 0.04, 0.04, 0.04); the query-side single-head cut removes
  0.64, 0.77, 0.70, 0.70, 0.68 of the induction attention, the key-side cut 0.03, 0.05, 0.41, 0.05, 0.01.
  Partial Spearman ρ(mass, distance | position) is small in every seed (-0.05, 0.08, -0.02, -0.02, 0.02), but two seeds attend only
  within a band of distances (mass 0.62, 0.72, 0.61, 0.64, 0.56 at 3–9 vs 0.01, 0.41, 0.61, 0.63, 0.01 at ≥ 12). Split-half:
  A1 4/5, A2 0/5, same verdicts.
- **X5, sensitivity.** See F4 and [experiment 04](../experiments/04-sensitivity/experiment.md).
- **X6, OOD reference.** See F5.

## Verified correct

- G, the evaluation masks, the paired cluster bootstrap and the alignment of per-token losses with masks.
- The closed-form Bayes predictor and the derivations in [docs/model-math.md](../../docs/model-math.md).
- Composition scores (equal to TransformerLens `all_composition_scores`), the previous-token score, the H3 mean ablation
  (means from validation), head selection on validation, and the IH oracle's λ fitted on validation.
- TransformerLens' shortformer handling, the decision rules in `analyze.py`, the OOD position masks and the labels of
  `sample_random_spans`.
- No leakage between data splits (disjoint spawn keys) and frozen validation references.

## Remaining weaknesses

1. **No discriminating induction metric on the grammar.** X1 shows IS_gram is not one; a metric that conditions on the
   preceding word (e.g. attention to induction targets vs. same-class non-targets with matched position) is needed
   before any claim about whether trained heads are induction heads.
2. **The MLP0 route is a hypothesis.** Path patching (layer-0 attention → MLP0 → layer-1 keys) is the test.
3. **The addendum's attention-only × shortformer confound.** Separate the two factors with two more families.
4. **Small samples in the sensitivity grid** (3 seeds per family) and composition scores near their random baseline at
   d_model 32.
5. **Mixed CPU/GPU evaluation** of the sensitivity runs; the drift check bounds the effect for one run only.
6. **No user study** of the visualization.

## Decision (as a reviewer)

Accept as a tool paper with a carefully bounded empirical study. The behavioural results (H2, H3, H7) and the addendum
(A1) are robust under recomputation. The mechanistic negative results (H1, H4, H5) stand as preregistered, but they are
weaker than the original text claimed, because the induction criterion cannot separate induction from class lookup and
because the textbook circuit does appear at other learning rates and with shortformer positions.

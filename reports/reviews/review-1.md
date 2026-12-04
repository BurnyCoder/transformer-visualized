# Review 1: adversarial self-review after the main runs (2026-12-02)

Written in the style of a NeurIPS review, of the work as it stands after the preregistration, the pilot, R0 (hand-crafted
and untrained models) and the five main seeds. Baselines, controls, ablations and sensitivity runs are still in progress.

## Summary of the submission
- An interactive visualization of a 2-layer transformer (attention + MLP, no LayerNorm, d_model 32).
- A toy grammar with in-context repeats, an exact Bayes-optimal reference, and a gain-fraction metric G computed on
  prefix-measurable masks.
- A hand-crafted model of identical shape.
- A preregistered test of whether training produces the textbook induction circuit.
- Main results: G ≈ 0.98 (H2 supported), a layer-1 head is causally needed (H3 supported), but the
  previous-token → induction circuit is mostly absent (H1, H4, H5 falsified).

## Strengths
1. **Exact references.** The Bayes-optimal predictor is checked against brute-force enumeration and Monte Carlo, so G
   has a meaningful ceiling. The masks depend only on the prefix, so a predictor cannot game them by over-copying, and
   mask F measures false positives directly.
2. **Preregistration before results**, with frozen data hashes, a pilot rule, mechanical decisions in `analyze.py`, and
   honest reporting of falsified hypotheses.
3. **Verification of the tool.** The TS forward pass matches TL float64 caches to 1e-8 for three models; KV-cache
   decoding equals full recomputation; path terms sum exactly to the logits; an E2E test runs at desktop and phone widths.
4. **The hand-crafted model as ground truth for every analysis tool.** Each score gives the intended answer on a known
   mechanism.

## Weaknesses and threats to validity
1. **Single-head selection rule (H3–H5).** The rule picks one "previous-token" and one "induction" head on val. When the
   trained model splits the work across both layer-1 heads, H3 can fail (one seed: 0.32), H4's single-pair wire cut can
   miss distributed K-composition, and H5's copying score reflects one head only.
   - *Assessment:* the falsifications of H4/H5 are valid *for the preregistered operationalisation* but do not rule out
     a distributed induction mechanism.
   - *Mitigation:* the paper reports both heads' scores and ablations, and adds an exploratory all-of-layer-0
     query/key input cut. Required: present H4/H5 as "the textbook single-pair circuit is absent", not "there is no
     induction".
2. **Arbitrary 0.4 thresholds** (taken from ARENA). One seed has a previous-token score of 0.396.
   - *Mitigation:* the paper shows per-seed scores and training curves, so readers can judge the continuum.
3. **Mechanism of the trained models is unexplained.** We show what the models do *not* do. Our explanation of what they
   *do* is limited to hypotheses: MLP paths, distributed previous-token information, calibration of the copy belief.
   - *Required:* label these clearly as hypotheses (done in the discussion). Recommended: run the input-cut test on all
     seeds and add path patching.
4. **Prefix-match analysis is uninformative.** Its chance precision is about 0.97 in this grammar. Reported as such;
   not used for claims.
5. **Composition scores near the baseline.** At d = 32 the baseline is ≈ 0.175 ≈ 1/√32.
   - *Mitigation:* scores are descriptive only, as preregistered; the causal tests carry the weight.
6. **Pilot lr at the grid edge** (3e-3). The sensitivity run at lr × 3 must be checked before claiming robustness.
7. **Possible leakage or contamination.**
   - Splits come from disjoint spawn keys, and val/test hashes are verified on load.
   - All 4,960 sentences appear in training by design. The in-context nature of the gain rests on two pieces of
     evidence: G is measured only where the sentence is a copy, and the no-repeat control shows G ≈ 0 (pending all
     seeds).
   - The test oracle arrays use test data, but only for data-only quantities. No decision depended on test results.
8. **OOD generalisation is weak.** Copy accuracy on random repeats and shuffled copies is low for every model, so we must
   not claim general-purpose induction. *Done:* the results section says "copying is gated by grammar".
9. **Visualization claims.** The first version of the tour said a *trained* induction circuit has a previous-token head.
   This was false for most seeds. *Fixed:* the textbook-circuit cards now use the hand-crafted model, and a new card
   asks the viewer to compare it with the trained model.

## Statistical review
- **Within-model uncertainty:** cluster bootstrap over sequences, B = 10,000, exact multinomial resampling.
- **Across seeds:** 95% t-intervals with n = 5. That is small but standard. Decisions use the preregistered seed-count
  rule, not p-values.
- **Multiplicity:** no correction, because decisions are threshold-based; this is acknowledged in the preregistration.
- **Graph checks:**
  - Figures use one y-axis each.
  - The G training panel now includes the negative early range instead of clipping it (fixed in figures.py).
  - Seed dots are shown next to the intervals.

## Code review (one pass)
- **Correctness bugs found by tests and fixed before any result was used:**
  - future leakage in the IH oracle;
  - the sentence-start index in the exploratory targets;
  - effect loops in the UI (found by E2E).
- **Reliability:**
  - Windows commit-memory limits caused one crash; worker failures are now isolated and retried, and the parent process
    no longer imports torch.
  - In-progress run files were once committed from a running job. *Recommendation:* commit run folders only after
    `final.safetensors` exists.
- **Security:** no secrets in the repo (`.env` is gitignored); HF uses the cached token.
- **Maintainability:**
  - The pipeline has clear phases.
  - Comments are dense but some modules are long (evaluate.py); acceptable at this size.

## Decision (as a reviewer)
Accept, after: (a) completing the controls, baselines, ablation and sensitivity runs; (b) wording H4/H5 precisely
(single-pair textbook circuit); (c) running the exploratory input cuts on all seeds; (d) a final fact-check of all
citations and numbers.

## Erratum (added 2026-12-05 by the independent audit, [review 3](review-3.md))

The text above is kept as written. Four of its statements were later found to be wrong or incomplete:
- **Item 1** speaks of "a distributed induction mechanism" and item 4 of the prefix-match analysis. The audit showed that
  IS_gram, the induction score behind both, cannot separate induction from attention to class-appropriate earlier
  words in this grammar (check X1), so the trained heads are not shown to be induction heads at all.
- **Item 4** quotes a chance precision of about 0.97. The output file of that analysis was not kept, so the number
  cannot be regenerated; the paper now reports the analysis qualitatively.
- **Item 8** accepted "copying is gated by grammar". The Bayes-optimal reader for the training data copies shuffled
  sentences almost perfectly, while the models do not (check X6), so the results now say the models copy only
  grammatical continuations, more strictly than optimal.
- **Item 6** asked for the lr × 3 sensitivity run to be checked. It was: the textbook circuit appears in one of its
  three seeds (check X5).

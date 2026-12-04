# Review 2: after baselines, controls and the attention-only ablation (2026-12-02)

Second adversarial self-review. All 8 preregistered hypotheses are now decided (`results/hypotheses.json`): H2, H3
and H7 supported; H1, H4, H5 and H6a falsified; H6b inconclusive. Addendum 1 (a control experiment) is registered and
running.

## What changed since review 1
- **Baselines and controls are complete:**
  - The no-repeat control shows no in-context gain (H7 supported).
  - The 1-layer model reaches most of the 2-layer model's gain (H6a falsified).
  - The MLP-only model sits just above the preregistered |G| bound (H6b inconclusive).
- **The MLP-only result is explained, not explained away.** A position-aware bigram reference (counted from fresh data,
  never from val/test) gives the same G. The bound in the preregistration was miscalibrated; the decision stays
  "inconclusive", as the frozen rule says.
- **Wording.** "Induction heads falsified" was corrected everywhere to "induction-style attention emerges, but mostly
  not through the textbook wiring". The seed counts are generated from the results.
- **Literature check → addendum.** Instead of explaining the mechanistic falsifications after the fact, we registered a
  2×2 control (git tag `prereg-addendum-1`) before running it. Its interpretation rule is fixed in advance.

## Remaining weaknesses
1. **Post-hoc flavour of the addendum.** Its *motivation* comes after seeing results, so it cannot rescue H1/H4/H5;
   it can only explain them. *Mitigation:* those decisions stand, and the addendum is reported as a separate,
   follow-up study with its own frozen predictions.
2. **Which factor explains the grammar result?** Data shortcuts, positions in the residual stream, short context and
   narrow heads are confounded in the main runs. The 2×2 separates data from architecture (attention-only + shortformer
   changes two factors together: MLPs and positions). `gram_wide` isolates width. Context length is not varied: n_ctx
   is fixed at 24 by the visualization. This is a limitation.
3. **H6a falsified and H6b inconclusive both point to stronger simple solutions than expected.** The paper must not
   present the 2-layer model's G as evidence for "induction" without the controls. *Done:* the discussion separates
   behaviour from mechanism.
4. **The attention-only grammar ablation reaches G well below the full model and near the 1-word-copying oracle.** This
   fits the MLPs adding the calibration benefit. It is exploratory (preregistered only as "G ≥ 0.8 × full model").
   Report it with the circuit check of these models (addendum A3, descriptive).
5. **Multiple-comparison risk across many exploratory analyses** (offset profiles, input cuts, the prefix-match
   analysis, position bigram). *Mitigation:* all are labelled exploratory, reported in full, and none of them changes a
   confirmatory decision.

## Code review (one pass, focused on new code)
- `data.sample_random_spans`: tested (copies match sources, copy rate ≈ p_rep, no grammar markers). The held-out split
  uses a new spawn key (7,), disjoint from the training keys.
- `DataCfg.kind`: adding the field would have changed every spec hash and triggered retraining. `spec_hash` now drops
  the field when it has its default value. Verified that the hashes of existing runs are unchanged.
- `induction_check.py`: reviewed line by line, because memory limits prevented running it before the chain reaches it.
  Risk: an error there stops the chain before the sensitivity runs. *Mitigation:* if that happens, relaunch the
  sensitivity group immediately.
- Glossary and UI texts come from torch-free single sources (`glossary.py`, `handcrafted_meta.py`). E2E covers the new
  tab.

## Decision (as a reviewer)
Accept after the addendum results are reported with the frozen interpretation rule, and the sensitivity runs are
completed. Then a final fact-check of citations (including the new literature-addendum sources, some of which were read
only as abstracts and are marked so).

## Erratum (added 2026-12-05 by the independent audit, [review 3](review-3.md))

The text above is kept as written. Corrections:
- **"Induction-style attention emerges, but mostly not through the textbook wiring."** IS_gram, the score behind
  "induction-style attention", does not separate induction from attention to class-appropriate earlier words in this
  grammar (check X1). The wording is now "attention to class-appropriate earlier words".
- **Weakness 4** refers to "addendum A3". The addendum defines only A1 and A2; the circuit check of the attention-only
  grammar models is one of its exploratory measurements, reported in the paper's Appendix F.
- **Weakness 2** lists narrow heads as a confound. The wide-head runs (`gram_wide`) do not form the textbook circuit on
  the grammar either, so width alone does not explain the grammar result.
- **The decision "accept after the addendum results are reported"**: they are now reported (A1 supported, A2
  falsified), together with the sensitivity runs, in the paper, README and
  [preregistration-addendum-1-outcome.md](../preregistration-addendum-1-outcome.md).

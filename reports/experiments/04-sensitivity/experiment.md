<!-- Generated from docs/templates/exp04-sensitivity.template.md by `uv run tfviz numbers`. Edit the template. -->
# 04 · Sensitivity runs (preregistered as descriptive)

**Question.** Do the main results (near-optimal G; the textbook circuit mostly absent) depend on the learning rate, the
width, the positional scheme or the share of repeated sentences? The preregistration lists these runs as sensitivity
analyses without decision rules ([preregistration.md](../../preregistration.md), §6). The per-run circuit criteria
below were pre-specified by the audit before they were computed ([prespec.md](../../audit/prespec.md), X5).

**Runs** (21 in total; seeds 0–2; everything else as in the main runs):

| family | difference from main | G (95% t-interval, test) | paired ΔG vs main, seeds 0–2 | textbook circuit on grammar |
|---|---|---|---|---|
| `sens_lrlow` | lr ÷ 3 | 0.890 [0.812, 0.969] | -0.121, -0.064, -0.095 | 0/3 |
| `sens_lrhigh` | lr × 3 | 0.993 [0.978, 1.007] | 0.010, 0.011, 0.004 | 1/3 |
| `sens_d16` | d_model 16 (d_head 8, MLP 32) | 0.893 [0.828, 0.958] | -0.062, -0.120, -0.091 | 0/3 |
| `sens_d64` | d_model 64 (d_head 8, MLP 128) | 0.996 [0.991, 1.000] | 0.013, 0.010, 0.013 | 0/3 |
| `sens_shortformer` | positions added only to queries and keys | 0.980 [0.947, 1.013] | -0.008, 0.008, -0.012 | 1/3 |
| `sens_prep025` | p_rep 0.25 in training | 0.954 [0.928, 0.981] | -0.015, -0.036, -0.038 | 0/3 |
| `sens_prep075` | p_rep 0.75 in training | 0.969 [0.967, 0.972] | -0.013, -0.018, -0.014 | 0/3 |
| `main` (reference) | – | 0.981 [0.971, 0.990] | – | 0/5 |

Per-run criteria, counted over all 21 sensitivity runs:
- H1-style (a layer-0 previous-token score ≥ 0.4 and a last-layer IS_gram ≥ 0.4): 5 runs
  (sens_lrhigh_s2, sens_lrlow_s1, sens_prep075_s1, sens_shortformer_s1, sens_shortformer_s2).
- H4(a)-style (the largest K-composition pair is the selected pair): 15 runs.
- H4(b)-style (the K-wire cut removes ≥ 50% of IS_gram): 3 runs (sens_lrhigh_s1, sens_lrhigh_s2, sens_shortformer_s1).
- H5-style (copying score ≥ 0.7): 2 runs (sens_lrhigh_s1, sens_prep075_s2).
- "Textbook circuit on grammar" (H1-style and H4(b)-style together): 2 runs
  (sens_lrhigh_s2, sens_shortformer_s1).

**How to read it.**
- Same-seed runs of different families share their training-data stream and initialisation seed
  (`data.train_rng(seed)`), so ΔG is a paired difference. With three seeds per family, the intervals are wide and the
  counts are small; nothing here is a hypothesis test.
- `sens_prep025` and `sens_prep075` are scored with masks and a Bayes reference computed for the preregistered
  p_rep = 0.5 test split, i.e. on a distribution they were not trained on.
- Ten of these runs (`sens_lrlow_s2`, `sens_prep025_s0–2`, `sens_prep075_s0–2`, `sens_shortformer_s0–2`) were evaluated
  on the CPU after the GPU evaluation chain stopped. Re-evaluating `main_s0` on the CPU changed no value by more than
  1.1e-07 ([../../reviews/review-3.md](../../reviews/review-3.md)).

**Results.**
- G stays high across the grid. Lowering the learning rate or halving the width lowers it in every paired seed;
  raising the learning rate or doubling the width raises it slightly in every paired seed (table above).
- The textbook circuit appears in 2 of 21 runs: one at
  lr × 3 and one with shortformer positions. The main-seed dissociation therefore holds across most of the grid, but
  not in every run. Whether it depends on the configuration is not resolved with 3 seeds per variant: lr × 3 gives
  1/3 vs 0/5 main seeds (two-sided Fisher exact p = 0.375), shortformer
  positions 1/3 (p = 0.375), all sensitivity runs together
  2/21 (p = 1.000) (audit 4, Y1).
- The pilot chose the largest learning rate in its grid ([00-pilot](../00-pilot/experiment.md)). G depends on the
  learning rate (the paired same-seed differences have the same sign in every seed); one textbook circuit at lr × 3
  is consistent with the grid edge mattering for the mechanism as well, but does not show it.
- Seed ranges of G, which matter with 3 seeds: lr ÷ 3 0.860–0.923, lr × 3 0.987–0.999, d_model 16
  0.867–0.919, d_model 64 0.994–0.997, shortformer 0.972–0.995, p_rep 0.25 0.945–0.966, p_rep 0.75 0.968–0.970.

Figure: [../../paper/figures/sensitivity.png](../../paper/figures/sensitivity.png). Paper: Section "Sensitivity" and
Appendix G.4.

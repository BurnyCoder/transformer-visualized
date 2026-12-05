<!-- Generated from docs/templates/exp04-sensitivity.template.md by `uv run tfviz numbers`. Edit the template. -->
# 04 · Sensitivity runs (preregistered as descriptive)

**Question.** Do the main results (near-optimal G; the textbook circuit mostly absent) depend on the learning rate, the
width, the positional scheme or the share of repeated sentences? The preregistration lists these runs as sensitivity
analyses without decision rules ([preregistration.md](../../preregistration.md), §6). The per-run circuit criteria
below were pre-specified by the audit before they were computed ([prespec.md](../../audit/prespec.md), X5).

**Runs** ({{runs_sensitivity}} in total; seeds 0–2; everything else as in the main runs):

| family | difference from main | G (95% t-interval, test) | paired ΔG vs main, seeds 0–2 | textbook circuit on grammar |
|---|---|---|---|---|
| `sens_lrlow` | lr ÷ 3 | {{sens_lrlow_G_ci}} | {{x5_sens_lrlow_dG_seeds}} | {{x5_sens_lrlow_textbook_on_grammar}}/{{x5_sens_lrlow_n}} |
| `sens_lrhigh` | lr × 3 | {{sens_lrhigh_G_ci}} | {{x5_sens_lrhigh_dG_seeds}} | {{x5_sens_lrhigh_textbook_on_grammar}}/{{x5_sens_lrhigh_n}} |
| `sens_d16` | d_model 16 (d_head 8, MLP 32) | {{sens_d16_G_ci}} | {{x5_sens_d16_dG_seeds}} | {{x5_sens_d16_textbook_on_grammar}}/{{x5_sens_d16_n}} |
| `sens_d64` | d_model 64 (d_head 8, MLP 128) | {{sens_d64_G_ci}} | {{x5_sens_d64_dG_seeds}} | {{x5_sens_d64_textbook_on_grammar}}/{{x5_sens_d64_n}} |
| `sens_shortformer` | positions added only to queries and keys | {{sens_shortformer_G_ci}} | {{x5_sens_shortformer_dG_seeds}} | {{x5_sens_shortformer_textbook_on_grammar}}/{{x5_sens_shortformer_n}} |
| `sens_prep025` | p_rep 0.25 in training | {{sens_prep025_G_ci}} | {{x5_sens_prep025_dG_seeds}} | {{x5_sens_prep025_textbook_on_grammar}}/{{x5_sens_prep025_n}} |
| `sens_prep075` | p_rep 0.75 in training | {{sens_prep075_G_ci}} | {{x5_sens_prep075_dG_seeds}} | {{x5_sens_prep075_textbook_on_grammar}}/{{x5_sens_prep075_n}} |
| `main` (reference) | – | {{main_G_ci}} | – | {{x5_main_textbook_on_grammar}}/{{x5_main_n}} |

Per-run criteria, counted over all {{x5_all_sensitivity_n}} sensitivity runs:
- H1-style (a layer-0 previous-token score ≥ 0.4 and a last-layer IS_gram ≥ 0.4): {{x5_all_sensitivity_H1}} runs
  ({{x5_H1_runs}}).
- H4(a)-style (the largest K-composition pair is the selected pair): {{x5_all_sensitivity_H4a}} runs.
- H4(b)-style (the K-wire cut removes ≥ 50% of IS_gram): {{x5_all_sensitivity_H4b}} runs ({{x5_H4b_runs}}).
- H5-style (copying score ≥ 0.7): {{x5_all_sensitivity_H5}} runs ({{x5_H5_runs}}).
- "Textbook circuit on grammar" (H1-style and H4(b)-style together): {{x5_all_sensitivity_textbook_on_grammar}} runs
  ({{x5_textbook_runs}}).

**How to read it.**
- Same-seed runs of different families share their training-data stream and initialisation seed
  (`data.train_rng(seed)`), so ΔG is a paired difference. With three seeds per family, the intervals are wide and the
  counts are small; nothing here is a hypothesis test.
- `sens_prep025` and `sens_prep075` are scored with masks and a Bayes reference computed for the preregistered
  p_rep = 0.5 test split, i.e. on a distribution they were not trained on.
- Ten of these runs (`sens_lrlow_s2`, `sens_prep025_s0–2`, `sens_prep075_s0–2`, `sens_shortformer_s0–2`) were evaluated
  on the CPU after the GPU evaluation chain stopped. Re-evaluating `main_s0` on the CPU changed no value by more than
  {{au_cpu_drift_max}} ([../../reviews/review-3.md](../../reviews/review-3.md)).

**Results.**
- G stays high across the grid. Lowering the learning rate or halving the width lowers it in every paired seed;
  raising the learning rate or doubling the width raises it slightly in every paired seed (table above).
- The textbook circuit appears in {{x5_all_sensitivity_textbook_on_grammar}} of {{x5_all_sensitivity_n}} runs: one at
  lr × 3 and one with shortformer positions. The main-seed dissociation therefore holds across most of the grid, but
  not in every run. Whether it depends on the configuration is not resolved with 3 seeds per variant: lr × 3 gives
  {{x5_sens_lrhigh_textbook_on_grammar}}/3 vs 0/5 main seeds (two-sided Fisher exact p = {{a4_p_lrhigh}}), shortformer
  positions {{x5_sens_shortformer_textbook_on_grammar}}/3 (p = {{a4_p_sf}}), all sensitivity runs together
  {{x5_all_sensitivity_textbook_on_grammar}}/{{x5_all_sensitivity_n}} (p = {{a4_p_sens}}) (audit 4, Y1).
- The pilot chose the largest learning rate in its grid ([00-pilot](../00-pilot/experiment.md)). G depends on the
  learning rate (the paired same-seed differences have the same sign in every seed); one textbook circuit at lr × 3
  is consistent with the grid edge mattering for the mechanism as well, but does not show it.
- Seed ranges of G, which matter with 3 seeds: lr ÷ 3 {{sens_lrlow_G_range}}, lr × 3 {{sens_lrhigh_G_range}}, d_model 16
  {{sens_d16_G_range}}, d_model 64 {{sens_d64_G_range}}, shortformer {{sens_shortformer_G_range}}, p_rep 0.25 {{sens_prep025_G_range}}, p_rep 0.75 {{sens_prep075_G_range}}.

Figure: [../../paper/figures/sensitivity.png](../../paper/figures/sensitivity.png). Paper: Section "Sensitivity" and
Appendix G.4.

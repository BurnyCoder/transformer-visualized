<!-- Generated from docs/templates/exp05-addendum1.template.md by `uv run tfviz numbers`. Edit the template. -->
# 05 · Addendum 1: when does the textbook induction circuit form? (preregistered control)

**Question.** Does our architecture fail to form the textbook previous-token → induction circuit on the grammar because
of the data, or because our metrics or pipeline cannot detect a trained textbook circuit? Registered as
[preregistration-addendum-1.md](../../preregistration-addendum-1.md) (git tag `prereg-addendum-1`) before any of these
runs was trained. The outcome and an erratum to its motivation are in
[preregistration-addendum-1-outcome.md](../../preregistration-addendum-1-outcome.md).

**Runs** ({{runs_addendum1}} in total; training as in the main runs):

| family | architecture | data | seeds |
|---|---|---|---|
| `ind_spans` (A1) | main | repeated random spans | 0–4 |
| `ind_spans_attnonly_sf` (A2) | attention-only, shortformer positions | repeated random spans | 0–4 |
| `gram_attnonly_sf` | attention-only, shortformer positions | grammar | 0–2 |
| `gram_wide` | d_model 64, 2 heads × d_head 32, MLP 128 | grammar | 0–2 |

**Evaluation.** `src/tfviz/induction_check.py` on 2,000 held-out random-span sequences. A seed shows the textbook
circuit if its best layer-0 previous-token score is ≥ 0.4, its best layer-1 head puts ≥ 0.4 of its attention on
induction targets at copy positions, and removing that previous-token head's write from that head's keys lowers the
induction attention by ≥ 50%. Supported if ≥ 4/5 seeds pass, falsified if ≤ 2/5.

**Decisions.**
- **A1 {{A1_status}}** ({{a1_textbook_k}}/5 seeds). Split-half check (heads selected on sequences 0–999, scored on
  1000–1999): {{a1_split_half_k}}/5, {{A1_split_half}}.
- **A2 {{A2_status}}** ({{a2_textbook_k}}/5 seeds). Split-half check: {{a2_split_half_k}}/5, {{A2_split_half}}.

**Per-seed measurements** (seeds 0–4; post-hoc columns marked †):

| | A1 `ind_spans` | A2 `ind_spans_attnonly_sf` |
|---|---|---|
| best layer-0 previous-token score | {{a1_prev_score_seeds}} | {{a2_prev_score_seeds}} |
| induction attention of the selected layer-1 head | {{a1_induction_seeds}} | {{a2_induction_seeds}} |
| single-head key cut (relative drop) | {{a1_single_head_k_cut_drop_seeds}} | {{a2_single_head_k_cut_drop_seeds}} |
| single-head query cut † | {{a1_single_head_q_cut_drop_seeds}} | {{a2_single_head_q_cut_drop_seeds}} |
| all layer-0 writes (+ MLP0 in A1) removed from keys | {{a1_all_layer0_k_cut_drop_seeds}} | {{a2_all_layer0_k_cut_drop_seeds}} |
| all layer-0 writes (+ MLP0 in A1) removed from queries † | {{a1_all_layer0_q_cut_drop_seeds}} | {{a2_all_layer0_q_cut_drop_seeds}} |
| best layer-0 duplicate-token score | {{x4_a1_dup_max_seeds}} | {{x4_a2_dup_max_seeds}} |
| copy-position loss (nats) | {{a1_copy_loss_seeds}} | {{a2_copy_loss_seeds}} |
| copy-position top-1 accuracy | {{a1_copy_top1_seeds}} | {{a2_copy_top1_seeds}} |
| partial Spearman ρ(induction mass, distance \| position) † | {{x4_a1_rho_seeds}} | {{x4_a2_rho_seeds}} |
| induction mass at distances 3–9 † | {{x4_a1_mass_mid_seeds}} | {{x4_a2_mass_mid_seeds}} |
| induction mass at distances ≥ 12 † | {{x4_a1_mass_far_seeds}} | {{x4_a2_mass_far_seeds}} |

Grammar-trained families (test split, usual pipeline): `gram_wide` G = {{gram_wide_G_ci}}, textbook circuit in
{{x5_gram_wide_textbook_on_grammar}}/{{x5_gram_wide_n}} seeds; `gram_attnonly_sf` G = {{gram_attnonly_sf_G_ci}},
textbook circuit in {{x5_gram_attnonly_sf_textbook_on_grammar}}/{{x5_gram_attnonly_sf_n}}. On random spans the
grammar-trained main models put only {{ic_main_induction}} of their attention on induction targets.

**What it shows.**
- By the frozen interpretation rule, A1 supported means that the pipeline detects a trained textbook circuit and that
  the grammar result is attributed to the data: the same architecture, with positions in the residual stream, MLPs,
  a 24-token context and 8-dimensional heads, forms the circuit when trained on random spans.
- A2 falsified is not a failure to copy: the A2 models still find the target ({{a2_induction}} mean induction mass),
  although less accurately than A1 (copy top-1 {{a2_copy_top1}} vs {{a1_copy_top1}}). They do it with no
  previous-token head. Cutting the selected layer-0 head from the induction head's queries lowers its induction mass
  more than cutting it from its keys, in every seed; with all layer-0 writes removed the picture is mixed across seeds
  (table above), so "reads layer 0 through its queries" holds only for the single selected head. In seeds 0 and 4 the
  induction mass is high only within a band of distances, which looks like the positional shortcut that
  [Kawata et al. 2025](https://arxiv.org/abs/2512.18634) describe. These readings are post hoc.
- A1 seed 1 reaches induction attention {{a1_s1_induction}} without a previous-token head (best score
  {{a1_s1_prev_score}}). Removing all layer-0 writes from its queries lowers that attention by
  {{a1_s1_all_layer0_q_cut_drop}}, from its keys by {{a1_s1_all_layer0_k_cut_drop}}. This fits the Q-composition ("pointer arithmetic") route that, in GPT-2, is described by
  [Olsson et al. 2022](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html);
  whether positions are what is copied was not tested.
- The design changes "attention-only" and "shortformer" together, so it cannot say which of the two prevents the
  textbook circuit in A2. A1/A2 heads are selected on the same held-out sequences that are scored; the split-half check
  gives the same verdicts.
- No Bayes floor exists for random spans (span boundaries are unmarked), so G is not defined there.

Figure: [../../paper/figures/spans_distance_check.png](../../paper/figures/spans_distance_check.png). Paper: Section
"Addendum 1" and Appendix F.

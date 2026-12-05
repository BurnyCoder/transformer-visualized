<!-- Generated from docs/templates/exp05-addendum1.template.md by `uv run tfviz numbers`. Edit the template. -->
# 05 · Addendum 1: when does the textbook induction circuit form? (preregistered control)

**Question.** Does our architecture fail to form the textbook previous-token → induction circuit on the grammar because
of the data, or because our metrics or pipeline cannot detect a trained textbook circuit? Registered as
[preregistration-addendum-1.md](../../preregistration-addendum-1.md) (git tag `prereg-addendum-1`) before any of these
runs was trained. The outcome and an erratum to its motivation are in
[preregistration-addendum-1-outcome.md](../../preregistration-addendum-1-outcome.md).

**Runs** (16 in total; training as in the main runs):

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
- **A1 supported** (4/5 seeds). Split-half check (heads selected on sequences 0–999, scored on
  1000–1999): 4/5, supported.
- **A2 falsified** (0/5 seeds). Split-half check: 0/5, falsified.

**Per-seed measurements** (seeds 0–4; post-hoc columns marked †):

| | A1 `ind_spans` | A2 `ind_spans_attnonly_sf` |
|---|---|---|
| best layer-0 previous-token score | 0.93, 0.00, 0.80, 0.93, 0.94 | 0.05, 0.04, 0.04, 0.04, 0.04 |
| induction attention of the selected layer-1 head | 0.77, 0.96, 0.64, 0.81, 0.80 | 0.56, 0.69, 0.60, 0.63, 0.51 |
| single-head key cut (relative drop) | 0.99, 0.01, 0.65, 0.99, 1.00 | 0.03, 0.05, 0.41, 0.05, 0.01 |
| single-head query cut † | 0.59, 0.03, -0.02, 0.57, 0.69 | 0.64, 0.77, 0.70, 0.70, 0.68 |
| all layer-0 writes (+ MLP0 in A1) removed from keys | 0.83, 0.43, 0.84, 0.92, 0.88 | 0.05, 0.06, 0.64, 0.72, 0.02 |
| all layer-0 writes (+ MLP0 in A1) removed from queries † | 0.13, 0.87, -0.04, 0.10, 0.55 | 0.63, 0.76, 0.42, 0.20, 0.70 |
| best layer-0 duplicate-token score | 0.01, 0.44, 0.01, 0.01, 0.01 | 0.09, 0.09, 0.05, 0.06, 0.12 |
| copy-position loss (nats) | 0.22, 0.36, 0.41, 0.21, 0.22 | 1.17, 0.88, 1.36, 1.29, 1.17 |
| copy-position top-1 accuracy | 0.97, 0.95, 0.96, 0.97, 0.97 | 0.71, 0.81, 0.75, 0.77, 0.73 |
| partial Spearman ρ(induction mass, distance \| position) † | -0.14, 0.14, -0.13, -0.19, -0.14 | -0.05, 0.08, -0.02, -0.02, 0.02 |
| induction mass at distances 3–9 † | 0.78, 0.96, 0.66, 0.82, 0.81 | 0.62, 0.72, 0.61, 0.64, 0.56 |
| induction mass at distances ≥ 12 † | 0.67, 0.97, 0.49, 0.71, 0.69 | 0.01, 0.41, 0.61, 0.63, 0.01 |

Grammar-trained families (test split, usual pipeline): `gram_wide` G = 0.998 [0.995, 1.002], textbook circuit in
0/3 seeds; `gram_attnonly_sf` G = 0.879 [0.834, 0.925],
textbook circuit in 0/3. On random spans the
grammar-trained main models put only 0.09 of their attention on induction targets.

**What it shows.**
- By the frozen interpretation rule, A1 supported means that the pipeline detects a trained textbook circuit and that
  the grammar result is attributed to the data: the same architecture, with positions in the residual stream, MLPs,
  a 24-token context and 8-dimensional heads, forms the circuit when trained on random spans.
- A2 falsified is not a failure to copy: the A2 models still find the target (0.60 mean induction mass),
  although less accurately than A1 (copy top-1 0.76 vs 0.97). They do it with no
  previous-token head. Cutting the selected layer-0 head from the induction head's queries lowers its induction mass
  more than cutting it from its keys, in every seed; with all layer-0 writes removed the picture is mixed across seeds
  (table above), so "reads layer 0 through its queries" holds only for the single selected head. In seeds 0 and 4 the
  induction mass is high only within a band of distances, which looks like the positional shortcut that
  [Kawata et al. 2025](https://arxiv.org/abs/2512.18634) describe. These readings are post hoc.
- A1 seed 1 reaches induction attention 0.96 without a previous-token head (best score
  0.00). Removing all layer-0 writes from its queries lowers that attention by
  0.87, from its keys by 0.43. This fits the Q-composition ("pointer arithmetic") route that, in GPT-2, is described by
  [Olsson et al. 2022](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html);
  whether positions are what is copied was not tested.
- The design changes "attention-only" and "shortformer" together, so it cannot say which of the two prevents the
  textbook circuit in A2. A1/A2 heads are selected on the same held-out sequences that are scored; the split-half check
  gives the same verdicts.
- No Bayes floor exists for random spans (span boundaries are unmarked), so G is not defined there.

Figure: [../../paper/figures/spans_distance_check.png](../../paper/figures/spans_distance_check.png). Paper: Section
"Addendum 1" and Appendix F.

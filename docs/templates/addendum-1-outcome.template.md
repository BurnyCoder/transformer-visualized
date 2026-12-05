<!-- Generated from docs/templates/addendum-1-outcome.template.md by `uv run tfviz numbers`. Edit the template. -->
# Outcome of preregistration addendum 1

**Written:** 2026-12-05, after all addendum runs were trained and evaluated. The registered addendum
([preregistration-addendum-1.md](preregistration-addendum-1.md), git tag `prereg-addendum-1`) is left unchanged; this
file records its outcome and corrects one statement in its motivation.

## Decisions (frozen rule: supported if ≥ 4/5 seeds pass, falsified if ≤ 2/5)

| | hypothesis | seeds passing | decision | split-half check (post hoc) |
|---|---|---|---|---|
| A1 | `ind_spans` (main architecture, random spans) shows the textbook circuit | {{a1_textbook_k}}/5 | **{{A1_status}}** | {{a1_split_half_k}}/5, {{A1_split_half}} |
| A2 | `ind_spans_attnonly_sf` (attention-only, shortformer, random spans) shows it | {{a2_textbook_k}}/5 | **{{A2_status}}** | {{a2_split_half_k}}/5, {{A2_split_half}} |

The independent recomputation from the saved weights gives the same decisions (A1 {{au_A1_status}}, A2
{{au_A2_status}}; [reviews/review-3.md](reviews/review-3.md)).

## Interpretation by the frozen rule

The rule says: "If A1 or A2 is supported, the pipeline detects trained textbook circuits, and the grammar result is
attributed to data and/or architecture. Comparing the four cells tells which factor matters."
- A1 is supported, so the pipeline detects a trained textbook circuit (explanation (M) is rejected).
- Comparing the cells with the main architecture, {grammar, random spans} × main, the circuit forms on random spans
  ({{a1_textbook_k}}/5) and not on the grammar (main seeds: {{x5_main_textbook_on_grammar}}/{{x5_main_n}}). The data
  explain the difference.
- In the attention-only + shortformer column, it forms neither on random spans ({{a2_textbook_k}}/5) nor on the grammar
  ({{x5_gram_attnonly_sf_textbook_on_grammar}}/{{x5_gram_attnonly_sf_n}}). Because that column changes two factors
  together (no MLPs, positions only in queries and keys), the design cannot say which of them prevents the circuit.
- Exploratory: `gram_wide` (d_model 64, d_head 32, d_mlp 128: model and head width both doubled or more) forms the
  circuit in {{x5_gram_wide_textbook_on_grammar}}/{{x5_gram_wide_n}} seeds, so narrow heads or a narrow model do not
  explain the grammar result. Its higher G is matched by `sens_d64` with 8-wide heads (paired difference
  {{a4_dG_gram_wide_minus_sens_d64}}, review 4), so it comes from model width rather than head width. The distributed-circuit verdict passes in
  {{ic_ind_spans_distributed}}/5 A1 seeds and {{ic_ind_spans_attnonly_sf_distributed}}/5 A2 seeds.

Per-seed numbers, the query-side cuts, duplicate-token scores and the post-hoc distance analysis are in
[experiments/05-addendum1/experiment.md](experiments/05-addendum1/experiment.md) and the paper (Appendix F).

## Erratum to the addendum's motivation

The addendum calls repeated random tokens "the standard synthetic task" on which the textbook circuit forms, and calls
attention-only + shortformer "the canonical Olsson/ARENA setting". This overstates the sources:
- In [Olsson et al. 2022](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) and
  [ARENA 1.2](https://learn.arena.education/chapter1_transformer_interp/02_intro_mech_interp/2-finding-induction-heads/),
  repeated random tokens are an *evaluation* probe for induction heads, not training data.
- Olsson et al.'s small models were trained on web text, books and code, with a positional mechanism "similar to
  Press et al." (the Shortformer) that does not enter the residual stream; ARENA
  analyses a pre-trained 2-layer attention-only model (d_model 768, shortformer positions). Our `ind_spans*` runs
  *train* on repeated random spans. That is a control we designed, built from the standard evaluation probe, and the
  closest published training setups are those reviewed in
  [literature-review.md](literature-review.md#addendum-conditions-for-induction-head-formation).

The erratum changes no decision: A1 and A2 were defined by their data and architecture, not by the sentence quoted.

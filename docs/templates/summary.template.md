<!-- Generated from docs/templates/summary.template.md by `uv run tfviz numbers`. Edit the template. -->
# Summary: an interactive, verified view of a two-layer transformer, and how trained models copy in context

**Author:** Libor "Burny" Burian (Hypercurious Lab) · **Date:** 2026-12-05 · Paper: [paper.pdf](paper.pdf) · Code and
site: [github.com/BurnyCoder/transformer-visualized](https://github.com/BurnyCoder/transformer-visualized)

## What was built

- A web page that shows every tensor of a 2-layer transformer (d_model 32, 2 heads × 8 per layer, ReLU MLP 64, no
  LayerNorm, 26 tokens) as it runs: the residual stream as an exact sum of component writes, QK/OV circuits,
  composition scores, autoregressive generation with a KV cache, and a path expansion. Every displayed tensor is checked
  against [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) 3.9.0.
- A toy task whose optimal predictor is known in closed form: an exact bigram grammar ({{n_words}} words,
  {{n_word_classes}} classes) in which each later sentence is, with probability 0.5, a copy of an earlier one.
- A hand-crafted model of identical shape that implements the textbook previous-token → induction circuit
  ([Elhage et al. 2021](https://transformer-circuits.pub/2021/framework/index.html);
  [Olsson et al. 2022](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)).

## What was tested

A preregistered study ([preregistration.md](preregistration.md), tag `prereg-v1`) trained the model with 5 seeds and
compared it with baselines, controls and an ablation. The metric is the gain fraction
G = (L_E[bigram] − L_E[model]) / (L_E[bigram] − L_E[Bayes]) on positions where copying pays (0 = grammar only,
1 = Bayes-optimal). A follow-up control ([addendum 1](preregistration-addendum-1.md), tag `prereg-addendum-1`) trained
the same architecture on repeated random spans. An independent audit ([reviews/review-3.md](reviews/review-3.md))
recomputed every decision and ran pre-specified checks ([audit/prespec.md](audit/prespec.md)).

## Results

| | result | evidence |
|---|---|---|
| H2: near-optimal in-context gain | **{{H2_status}}** | main G = {{main_G_ci}}; 1-word induction oracle {{test_G_ih}} (test) |
| H3: a layer-1 head is causally needed | **{{H3_status}}** | {{H3_summary}} |
| H7: the gain needs repeats in training | **{{H7_status}}** | no-repeat control G = {{ctrl_norep_G}} |
| H1: previous-token and induction heads emerge | **{{H1_status}}** | {{H1_summary}} |
| H4: direct K-composition | **{{H4_status}}** | {{H4_summary}} |
| H5: copying OV circuit | **{{H5_status}}** | {{H5_summary}} |
| H6a: two layers needed | **{{H6a_status}}** | 1-layer G = {{base_1layer_G}} |
| H6b: attention needed | **{{H6b_status}}** | MLP-only G = {{base_mlponly_G}} (supported if ≤ 0.05, falsified if > 0.15); a position-only predictor gets {{posbigram_G}} (val) |
| A1: our architecture forms the textbook circuit on random spans | **{{A1_status}}** | {{a1_textbook_k}}/5 seeds |
| A2: attention-only + shortformer forms it on random spans | **{{A2_status}}** | {{a2_textbook_k}}/5 seeds |

**Positive results.**
- The trained models copy almost optimally (G = {{main_G}}), also where two or more grammatical candidates compete
  (G = {{x1_main_G_amb}} on that subset, vs {{x1_base_1layer_G_amb}} for 1-layer models).
- The same architecture forms the textbook circuit when trained on repeated random spans (A1).
- The audit's independent float64 recomputation agrees with every stored decision (largest difference
  {{au_max_point_diff}}).

**Negative results.**
- On the grammar, the textbook circuit mostly does not form (main seeds {{x5_main_textbook_on_grammar}}/{{x5_main_n}};
  sensitivity runs {{x5_all_sensitivity_textbook_on_grammar}}/{{x5_all_sensitivity_n}}).
- The preregistered induction score IS_gram cannot separate induction from attention to class-appropriate earlier
  words (1-layer models score {{base_1layer_isgram}}, main {{main_isgram}}), so layer-1 behaviour is described as
  *{{x1_wording}}*.
- Two layers (H6a) and attention (H6b) were less necessary than preregistered: a rigid grammar lets simple predictors
  recover much of the gain.
- No model copies ungrammatical continuations, although the Bayes-optimal reader copies shuffled sentences
  ({{x6_bayes_shuffled}} top-1 vs {{main_ood_shuffled_top1}} for the main models).

## Limitations

One toy grammar and one architecture family; composition scores near their random baseline at d_model 32; the pilot's
learning rate lies at the edge of its grid and the mechanism depends on it; the addendum confounds attention-only with
shortformer; no user study. The full list is in the paper's discussion.

<!-- Generated from docs/templates/summary.template.md by `uv run tfviz numbers`. Edit the template. -->
# Summary: an interactive, verified view of a two-layer transformer, and how trained models copy in context

**Author:** Libor "Burny" Burian (Hypercurious Lab) · **Date:** 2026-12-05 · Paper: [paper.pdf](paper.pdf) · Code and
site: [github.com/BurnyCoder/transformer-visualized](https://github.com/BurnyCoder/transformer-visualized)

## What was built

- A web page that shows every tensor of a 2-layer transformer (d_model 32, 2 heads × 8 per layer, ReLU MLP 64, no
  LayerNorm, 26 tokens) as it runs: the residual stream as an exact sum of component writes, QK/OV circuits,
  composition scores, autoregressive generation with a KV cache, and a path expansion. Every displayed tensor is checked
  against [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) 3.9.0.
- A toy task whose optimal predictor is known in closed form: an exact bigram grammar (24 words,
  7 classes) in which each later sentence is, with probability 0.5, a copy of an earlier one.
- A hand-crafted model of identical shape that implements the textbook previous-token → induction circuit
  ([Elhage et al. 2021](https://transformer-circuits.pub/2021/framework/index.html);
  [Olsson et al. 2022](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)).

## What was tested

A preregistered study ([preregistration.md](preregistration.md), tag `prereg-v1`) trained the model with 5 seeds and
compared it with baselines, controls and an ablation. The metric is the gain fraction
G = (L_E[bigram] − L_E[model]) / (L_E[bigram] − L_E[Bayes]) on positions where copying pays (0 = grammar only,
1 = Bayes-optimal). A follow-up control ([addendum 1](preregistration-addendum-1.md), tag `prereg-addendum-1`) trained
the same architecture on repeated random spans. Two independent audits recomputed every decision and ran
pre-specified checks: [reviews/review-3.md](reviews/review-3.md) ([audit/prespec.md](audit/prespec.md)) and
[reviews/review-4.md](reviews/review-4.md) ([audit/prespec-2.md](audit/prespec-2.md), CPU only).

## Results

| | result | evidence |
|---|---|---|
| H2: near-optimal in-context gain | **supported** | main G = 0.981 [0.971, 0.990]; 1-word induction oracle 0.869 (test) |
| H3: a layer-1 head is causally needed | **supported** | gain removed per seed: 0.64, 0.99, 0.81, 0.32, 0.68 |
| H7: the gain needs repeats in training | **supported** | no-repeat control G = 0.000 |
| H1: previous-token and induction heads emerge | **falsified** | 1/5 seeds: max L0 prev-token score >= 0.4 and max L1 IS_gram >= 0.4 |
| H4: direct K-composition | **falsified** | 0/5 seeds pass both (a) and (b) |
| H5: copying OV circuit | **falsified** | copying scores: 0.56, 0.72, 0.53, 0.51, 0.80 |
| H6a: two layers needed | **falsified** | 1-layer G = 0.857 |
| H6b: attention needed | **inconclusive** | MLP-only G = 0.070 (supported if ≤ 0.05, falsified if > 0.15); a (current word, position) lookup table fitted on training sequences gets 0.070 (test) |
| A1: our architecture forms the textbook circuit on random spans | **supported** | 4/5 seeds |
| A2: attention-only + shortformer forms it on random spans | **falsified** | 0/5 seeds |

**Positive results.**
- The trained models copy almost optimally (G = 0.981), also where two or more grammatical candidates compete
  (G = 0.956 on that subset, vs 0.731 for 1-layer models).
- The same architecture forms the textbook circuit when trained on repeated random spans (A1, 4/5
  seeds; vs 0/5 main seeds on the grammar, Fisher exact p = 0.048).
- Both audits' independent float64 recomputations agree with every stored decision (largest point difference
  8e-05 in audit 3 and 3.6e-06 in audit 4, over 58 grammar runs).

**Negative results.**
- On the grammar, the textbook circuit mostly does not form (main seeds 0/5;
  sensitivity runs 2/21).
- The preregistered induction score IS_gram cannot separate induction from attention to class-appropriate earlier
  words (1-layer models score 0.592, main 0.615), so layer-1 behaviour is described as
  *attention to class-appropriate earlier words*.
- Two layers (H6a) and attention (H6b) were less necessary than preregistered: a rigid grammar lets simple predictors
  recover much of the gain.
- No grammar-trained model copies ungrammatical continuations reliably (main models: top-1 0.177
  on copies of shuffled sentences). These inputs have probability 0 under the training distribution
  (97.6% of scored positions), so no Bayes-optimal prediction exists there; the closed-form predictor,
  extended to treat earlier sentences as given, copies them (0.997).

## Limitations

One toy grammar and one architecture family; composition scores near their random baseline at d_model 32; the pilot's
learning rate lies at the edge of its grid and G depends on it, while whether the mechanism does is unresolved
(textbook circuit in 1/3 runs at lr × 3 vs 0/5 main seeds, Fisher exact p =
0.375); 3–5 seeds per arm; the addendum confounds attention-only with shortformer; no user study. The full list is in the paper's discussion.

<!-- Generated from docs/templates/experiments.template.md by `uv run tfviz numbers`. Edit the template. -->
# Experiments

Summary of every experiment so far. Each experiment has a subfolder with an `experiment.md` (what and why, setup,
results) and a `learnings.md`. Cross-cutting learnings are in [learnings.md](learnings.md). All numbers below are
filled in from `results/` by `uv run tfviz numbers`; "pending" means the run has not been evaluated yet.

## Key terms

| term | plain meaning | precise meaning |
|---|---|---|
| residual stream | the running "notebook" of 32 numbers per word that every layer reads and adds to | x = embedding + position + Σ head writes + Σ MLP writes (exact, no LayerNorm) |
| attention head | a part that looks back at earlier words and copies information from them | softmax(q·k/√8) over earlier positions, then Σ A·v, then W_O |
| previous-token head | a head that looks exactly one word back | attention from t to t−1 near 1 (prev-token score) |
| induction head | a head that finds an earlier copy of the current word and looks at the word after it | attention mass on {s+1 : x_s = x_t} (IS_gram), copying OV circuit. On this grammar IS_gram cannot tell an induction head from a head that attends to earlier words of the class that comes next (audit check X1), so IS_gram ≥ 0.4 alone does not identify an induction head |
| K-composition | a later head's keys are built from what an earlier head wrote | ‖OV₀ QK₁ᵀ‖_F/(‖OV₀‖‖QK₁‖); causal test: the wire cut |
| bigram oracle | the best guess from grammar alone | P(next \| current word) of the exact chain |
| Bayes-optimal reader | the best possible guess for this data | exact posterior over "fresh sentence" vs "copy of sentence j" |
| IH oracle | grammar plus "copy a word that followed an earlier occurrence of this word" | λ_class · uniform over the followers of all earlier occurrences of x_t + (1 − λ_class) · bigram; λ fitted per class on val |
| class-successor oracle | grammar plus "copy an earlier word that may come next" | like the IH oracle, but copying from every earlier word the grammar allows after x_t; needs no previous-word information (audit check X1) |
| E_amb | copy positions where a class lookup is not enough | positions in E with ≥ 2 distinct earlier words that the grammar allows next (audit check X1) |
| mask E | positions where copying clearly pays | Bayes copy belief ≥ 0.9 and the grammar is not deterministic |
| gain fraction G | how much of the possible copying gain a model realises | (L_E[bigram] − L_E[model]) / (L_E[bigram] − L_E[Bayes]); 0 = grammar only, 1 = perfect |
| ablation | switching a part off to see what breaks | replace a head's z (or an MLP's output) by 0 or by its average |

## Networks and results (test set)

All trained networks use the same objective (next-token cross-entropy on every position), the same optimiser (AdamW,
β = (0.9, 0.98), weight decay 0.01, 500 warmup steps, then cosine decay to 10%, gradient clip 1.0, batch 256, 20,000 steps),
fresh synthetic data every step (no curriculum), no LayerNorm, and zero frozen biases. The learning rate 0.003 and
standard positions come from the preregistered pilot (experiment 00).

| network | layers | heads × d_head | d_model | MLP | training data (p_rep) | G (95% CI over seeds) | L_E | L_A | best layer-0 prev-token | best last-layer IS_gram | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 2 | 2 × 8 | 32 | 64 ReLU | 0.5 | 0.981 [0.971, 0.990] | 0.128 | 0.907 | 0.317 | 0.615 | 5 |
| wider: d_model 64, d_head 32 (addendum 1) | 2 | 2 × 32 | 64 | 128 ReLU | 0.5 | 0.998 [0.995, 1.002] | 0.107 | 0.898 | 0.232 | 0.667 | 3 |
| attention-only | 2 | 2 × 8 | 32 | none | 0.5 | 0.899 [0.875, 0.922] | 0.226 | 0.948 | 0.164 | 0.240 | 5 |
| attention-only + shortformer (addendum 1) | 2 | 2 × 8 | 32 | none | 0.5 | 0.879 [0.834, 0.925] | 0.249 | 0.954 | 0.122 | 0.168 | 3 |
| 1-layer | 1 | 2 × 8 | 32 | 64 ReLU | 0.5 | 0.857 [0.836, 0.878] | 0.276 | 0.970 | 0.070 | 0.592 | 5 |
| MLP-only | 2 | (W_O = 0) | 32 | 64 ReLU | 0.5 | 0.070 [0.069, 0.071] | 1.215 | 1.216 | – | – | 5 |
| no-repeat control | 2 | 2 × 8 | 32 | 64 ReLU | 0.0 | 0.000 [-0.001, 0.000] | 1.299 | 1.233 | 0.103 | 0.096 | 5 |
| untrained | 2 | 2 × 8 | 32 | 64 ReLU | – | -1.662 [-1.690, -1.634] | 3.282 | 3.286 | 0.121 | 0.100 | 5 |
| hand-crafted | 2 | 2 × 8 | 32 | 64 ReLU | – (dials tuned on val) | 0.853 [0.851, 0.855] | 0.281 | 0.988 | 0.983 | 0.700 | – |

Reference predictors, loss on E. Test: bigram 1.298, IH oracle 0.261 (G = 0.869), Bayes
0.105, class-successor oracle G = 0.545. Validation (frozen before training; the H2 yardstick):
bigram 1.297, IH oracle 0.258 (G = 0.871), Bayes 0.103. Same-seed runs of different
families share their data stream and initialisation seed, so comparisons between families are paired by seed.

Sensitivity runs (3 seeds each), G: lr ÷3 0.890 [0.812, 0.969]; lr ×3 0.993 [0.978, 1.007]; d_model 16 0.893 [0.828, 0.958];
d_model 64 0.996 [0.991, 1.000]; shortformer 0.980 [0.947, 1.013]; p_rep 0.25 0.954 [0.928, 0.981]; p_rep 0.75 0.969 [0.967, 0.972].
The textbook circuit appears in 2 of 21 sensitivity runs
(sens_lrhigh_s2, sens_shortformer_s1); details in [04-sensitivity](04-sensitivity/experiment.md).

Addendum 1 (random spans, held-out spans): A1 `ind_spans` supported (4/5 seeds with the textbook
circuit), A2 `ind_spans_attnonly_sf` falsified (0/5); details in [05-addendum1](05-addendum1/experiment.md).

## Main runs, per seed

| seed | G (bootstrap CI) | L_E | L0 prev-token (H0 / H1) | L1 IS_gram (H0 / H1) | heads selected on val | copying score | gain removed by mean-ablating the induction head | K-wire-cut drop |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.981 [0.980, 0.983] | 0.127 | 0.083 / 0.131 | 0.33 / 0.48 | prev L0H1, induction L1H1 | 0.56 | 0.641 [0.633, 0.649] | -0.02 |
| 1 | 0.987 [0.986, 0.989] | 0.120 | 0.127 / 0.559 | 0.93 / 0.13 | prev L0H1, induction L1H0 | 0.72 | 0.986 [0.984, 0.988] | 0.29 |
| 2 | 0.984 [0.982, 0.985] | 0.124 | 0.307 / 0.042 | 0.27 / 0.63 | prev L0H0, induction L1H1 | 0.53 | 0.812 [0.807, 0.817] | 0.10 |
| 3 | 0.968 [0.966, 0.970] | 0.143 | 0.051 / 0.190 | 0.14 / 0.26 | prev L0H1, induction L1H1 | 0.51 | 0.320 [0.316, 0.325] | 0.06 |
| 4 | 0.983 [0.982, 0.984] | 0.125 | 0.094 / 0.396 | 0.33 / 0.78 | prev L0H1, induction L1H1 | 0.80 | 0.680 [0.675, 0.686] | 0.10 |

## Preregistered hypotheses

| | result | evidence |
|---|---|---|
| H1 emergence | falsified | 1/5 seeds: max L0 prev-token score >= 0.4 and max L1 IS_gram >= 0.4 |
| H2 in-context gain | supported | mean G = 0.981 over 5 seeds (threshold 0.7 x 0.871 = 0.609) |
| H3 causal necessity | supported | gain removed per seed: 0.64, 0.99, 0.81, 0.32, 0.68 |
| H4 K-composition | falsified | 0/5 seeds pass both (a) and (b) |
| H5 copying OV | falsified | copying scores: 0.56, 0.72, 0.53, 0.51, 0.80 |
| H6a two layers | falsified | mean G 1-layer = 0.857 vs 2-layer 0.981 |
| H6b attention | inconclusive | mean G MLP-only = 0.070 |
| H7 data control | supported | 5/5 seeds: max L1 IS_gram <= 0.2 and G <= 0.1 |
| A1 random spans, main architecture | supported | 4/5 seeds (split-half 4/5) |
| A2 random spans, attention-only + shortformer | falsified | 0/5 seeds (split-half 0/5) |

## Experiment log

| # | experiment | status | folder |
|---|---|---|---|
| 00 | Pilot: chooses lr and positional type (val only) | done: standard, lr 0.003 | [00-pilot](00-pilot/experiment.md) |
| 01 | R0: models that need no training (hand-crafted, untrained) | done | [01-no-training](01-no-training/experiment.md) |
| 02 | Main model, 5 seeds | see table | [02-main](02-main/experiment.md) |
| 03 | Baselines (1-layer, MLP-only), controls (no repeats), ablation (attention-only) | see table | [03-baselines-controls-ablations](03-baselines-controls-ablations/experiment.md) |
| 04 | Sensitivity (lr, d_model, positions, p_rep) | done: textbook circuit in 2/21 runs | [04-sensitivity](04-sensitivity/experiment.md) |
| 05 | Addendum 1: random spans and a wider grammar model (preregistered control) | done: A1 supported, A2 falsified | [05-addendum1](05-addendum1/experiment.md) |
| – | Independent audit (CPU; recomputation and checks X1–X6) | done: decisions agree | [review 3](../reviews/review-3.md) |

## Why these hyperparameters

- **Size** (d_model 32, 2 heads × 8, MLP 64). Small enough that every vector fits on screen, and large enough for the
  hand-crafted construction, which uses all 32 dimensions. [Edelman et al. 2024](https://arxiv.org/abs/2402.11004) obtain
  statistical induction heads at hidden size 16; d_model 16 and 64 are tested as sensitivity runs.
- **No LayerNorm, zero biases.** The analytical simplifications of the
  [Framework paper](https://transformer-circuits.pub/2021/framework/index.html#model-simplifications) (its own trained
  models used LayerNorm). They make the residual decomposition and the path expansion exact, which the visualization
  relies on.
- **Optimiser and schedule.** AdamW ([Loshchilov & Hutter 2019](https://arxiv.org/abs/1711.05101)) with warmup and cosine
  decay, as in [nanoGPT](https://github.com/karpathy/nanoGPT). The learning rate was chosen by the preregistered pilot; it is
  the largest in the pilot's grid, and the mechanism depends on it (experiment 04). 20,000 steps × 256 sequences × 23 predicted tokens ≈ 118M training targets, all fresh, so there is no overfitting
  to a fixed training set.
- **p_rep = 0.5.** A symmetric prior with strong repetition. In-context repetition shortens the loss plateau before
  sparse, induction-like attention emerges ([Zucchet et al. 2025](https://arxiv.org/abs/2505.17863)), and bursty data
  favour in-context learning ([Chan et al. 2022](https://arxiv.org/abs/2205.05055)).
  0.25 and 0.75 are tested; 0 is the control.

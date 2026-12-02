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
| induction head | a head that finds an earlier copy of the current word and looks at the word after it | attention mass on {s+1 : x_s = x_t} (IS_gram), copying OV circuit |
| K-composition | a later head's keys are built from what an earlier head wrote | ‖OV₀ QK₁ᵀ‖_F/(‖OV₀‖‖QK₁‖); causal test: the wire cut |
| bigram oracle | the best guess from grammar alone | P(next \| current word) of the exact chain |
| Bayes-optimal reader | the best possible guess for this data | exact posterior over "fresh sentence" vs "copy of sentence j" |
| IH oracle | grammar plus "copy what followed the last occurrence of this word" | λ_class · uniform over followers + (1 − λ) · bigram |
| mask E | positions where copying clearly pays | Bayes copy belief ≥ 0.9 and the grammar is not deterministic |
| gain fraction G | how much of the possible copying gain a model realises | (L_E[bigram] − L_E[model]) / (L_E[bigram] − L_E[Bayes]); 0 = grammar only, 1 = perfect |
| ablation | switching a part off to see what breaks | replace a head's z (or an MLP's output) by 0 or by its average |

## Networks and results (test set)

All trained networks use the same objective (next-token cross-entropy on every position), the same optimiser (AdamW,
β = (0.9, 0.98), weight decay 0.01, 500 warmup steps, then cosine decay to 10%, gradient clip 1.0, batch 256, 20,000 steps),
fresh synthetic data every step (no curriculum), no LayerNorm, and zero frozen biases. The learning rate 0.003 and
standard positions come from the preregistered pilot (experiment 00).

| network | layers | heads × d_head | d_model | MLP | training data (p_rep) | G (95% CI over seeds) | L_E | L_A | best L0 prev-token | best L1 IS_gram | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 2 | 2 × 8 | 32 | 64 ReLU | 0.5 | 0.981 [0.971, 0.990] | 0.128 | 0.907 | 0.317 | 0.615 | 5 |
| attention-only | 2 | 2 × 8 | 32 | none | 0.5 | pending | pending | pending | pending | pending | pending |
| 1-layer | 1 | 2 × 8 | 32 | 64 ReLU | 0.5 | 0.857 [0.836, 0.878] | 0.276 | 0.970 | 0.070 | 0.592 | 5 |
| MLP-only | 2 | (W_O = 0) | 32 | 64 ReLU | 0.5 | 0.070 [0.069, 0.071] | 1.215 | 1.216 | – | – | 5 |
| no-repeat control | 2 | 2 × 8 | 32 | 64 ReLU | 0.0 | -0.000 [-0.001, 0.000] | 1.299 | 1.233 | 0.103 | 0.096 | 5 |
| untrained | 2 | 2 × 8 | 32 | 64 ReLU | – | -1.662 [-1.690, -1.634] | 3.282 | 3.286 | 0.121 | 0.100 | 5 |
| hand-crafted | 2 | 2 × 8 | 32 | 64 ReLU | – (dials tuned on val) | 0.853 [0.851, 0.855] | 0.281 | 0.988 | 0.983 | 0.700 | – |

Reference predictors on validation data, loss on E: bigram 1.297, IH oracle 0.258 (G = 0.871),
Bayes 0.103.

Sensitivity runs (3 seeds each), G: lr ÷3 pending; lr ×3 pending; d_model 16 pending;
d_model 64 pending; shortformer pending; p_rep 0.25 pending; p_rep 0.75 pending.

## Main runs, per seed

| seed | G (bootstrap CI) | L_E | L0 prev-token (H0 / H1) | L1 IS_gram (H0 / H1) | heads selected on val | copying score | gain removed by mean-ablating the induction head | K-wire-cut drop |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.981 [0.980, 0.983] | 0.127 | 0.08 / 0.13 | 0.33 / 0.48 | prev L0H1, induction L1H1 | 0.56 | 0.641 [0.633, 0.649] | -0.02 |
| 1 | 0.987 [0.986, 0.989] | 0.120 | 0.13 / 0.56 | 0.93 / 0.13 | prev L0H1, induction L1H0 | 0.72 | 0.986 [0.984, 0.988] | 0.29 |
| 2 | 0.984 [0.982, 0.985] | 0.124 | 0.31 / 0.04 | 0.27 / 0.63 | prev L0H0, induction L1H1 | 0.53 | 0.812 [0.807, 0.817] | 0.10 |
| 3 | 0.968 [0.966, 0.970] | 0.143 | 0.05 / 0.19 | 0.14 / 0.26 | prev L0H1, induction L1H1 | 0.51 | 0.320 [0.316, 0.325] | 0.06 |
| 4 | 0.983 [0.982, 0.984] | 0.125 | 0.09 / 0.40 | 0.33 / 0.78 | prev L0H1, induction L1H1 | 0.80 | 0.680 [0.675, 0.686] | 0.10 |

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

## Experiment log

| # | experiment | status | folder |
|---|---|---|---|
| 00 | Pilot: chooses lr and positional type (val only) | done: standard, lr 0.003 | [00-pilot](00-pilot/experiment.md) |
| 01 | R0: models that need no training (hand-crafted, untrained) | done | [01-no-training](01-no-training/experiment.md) |
| 02 | Main model, 5 seeds | see table | [02-main](02-main/experiment.md) |
| 03 | Baselines (1-layer, MLP-only), controls (no repeats), ablation (attention-only) | see table | [03-baselines-controls-ablations](03-baselines-controls-ablations/experiment.md) |
| 04 | Sensitivity (lr, d_model, positions, p_rep) | see table | [04-sensitivity](04-sensitivity/experiment.md) |

## Why these hyperparameters

- **Size** (d_model 32, 2 heads × 8, MLP 64). Small enough that every vector fits on screen, and large enough for the
  hand-crafted construction, which uses all 32 dimensions. The smallest documented induction setting is hidden size 16
  (Edelman et al. 2024); d_model 16 and 64 are tested as sensitivity runs.
- **No LayerNorm, zero biases.** The Framework paper's simplifications. They make the residual decomposition and the path
  expansion exact, which the visualization relies on.
- **Optimiser and schedule.** Standard AdamW with warmup and cosine decay, as in nanoGPT. The learning rate was chosen by
  the preregistered pilot. 20,000 steps × 256 sequences, about 118M training tokens, all fresh, so there is no overfitting
  to a fixed training set.
- **p_rep = 0.5.** A symmetric prior with strong repetition, which speeds up the emergence of induction (Zucchet et al. 2025).
  0.25 and 0.75 are tested; 0 is the control.

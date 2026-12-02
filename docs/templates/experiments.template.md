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
fresh synthetic data every step (no curriculum), no LayerNorm, and zero frozen biases. The learning rate {{pilot_lr}} and
{{pilot_pos}} positions come from the preregistered pilot (experiment 00).

| network | layers | heads × d_head | d_model | MLP | training data (p_rep) | G (95% CI over seeds) | L_E | L_A | best L0 prev-token | best L1 IS_gram | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 2 | 2 × 8 | 32 | 64 ReLU | 0.5 | {{main_G_ci}} | {{main_loss_E}} | {{main_loss_A}} | {{main_prev}} | {{main_isgram}} | {{main_n}} |
| attention-only | 2 | 2 × 8 | 32 | none | 0.5 | {{abl_attnonly_G_ci}} | {{abl_attnonly_loss_E}} | {{abl_attnonly_loss_A}} | {{abl_attnonly_prev}} | {{abl_attnonly_isgram}} | {{abl_attnonly_n}} |
| 1-layer | 1 | 2 × 8 | 32 | 64 ReLU | 0.5 | {{base_1layer_G_ci}} | {{base_1layer_loss_E}} | {{base_1layer_loss_A}} | {{base_1layer_prev}} | {{base_1layer_isgram}} | {{base_1layer_n}} |
| MLP-only | 2 | (W_O = 0) | 32 | 64 ReLU | 0.5 | {{base_mlponly_G_ci}} | {{base_mlponly_loss_E}} | {{base_mlponly_loss_A}} | – | – | {{base_mlponly_n}} |
| no-repeat control | 2 | 2 × 8 | 32 | 64 ReLU | 0.0 | {{ctrl_norep_G_ci}} | {{ctrl_norep_loss_E}} | {{ctrl_norep_loss_A}} | {{ctrl_norep_prev}} | {{ctrl_norep_isgram}} | {{ctrl_norep_n}} |
| untrained | 2 | 2 × 8 | 32 | 64 ReLU | – | {{random_G_ci}} | {{random_loss_E}} | {{random_loss_A}} | {{random_prev}} | {{random_isgram}} | {{random_n}} |
| hand-crafted | 2 | 2 × 8 | 32 | 64 ReLU | – (dials tuned on val) | {{handcrafted_G}} | {{handcrafted_loss_E}} | {{handcrafted_loss_A}} | {{handcrafted_prev}} | {{handcrafted_isgram}} | – |

Reference predictors on validation data, loss on E: bigram {{val_bigram_E}}, IH oracle {{val_ih_E}} (G = {{G_ih_val}}),
Bayes {{val_bayes_E}}.

Sensitivity runs (3 seeds each), G: lr ÷3 {{sens_lrlow_G_ci}}; lr ×3 {{sens_lrhigh_G_ci}}; d_model 16 {{sens_d16_G_ci}};
d_model 64 {{sens_d64_G_ci}}; shortformer {{sens_shortformer_G_ci}}; p_rep 0.25 {{sens_prep025_G_ci}}; p_rep 0.75 {{sens_prep075_G_ci}}.

## Main runs, per seed

| seed | G (bootstrap CI) | L_E | L0 prev-token (H0 / H1) | L1 IS_gram (H0 / H1) | heads selected on val | copying score | gain removed by mean-ablating the induction head | K-wire-cut drop |
|---|---|---|---|---|---|---|---|---|
| 0 | {{run_main_s0_G}} | {{run_main_s0_loss_E}} | {{run_main_s0_prev}} | {{run_main_s0_isgram}} | {{run_main_s0_heads}} | {{run_main_s0_copy}} | {{run_main_s0_H3}} | {{run_main_s0_kwire}} |
| 1 | {{run_main_s1_G}} | {{run_main_s1_loss_E}} | {{run_main_s1_prev}} | {{run_main_s1_isgram}} | {{run_main_s1_heads}} | {{run_main_s1_copy}} | {{run_main_s1_H3}} | {{run_main_s1_kwire}} |
| 2 | {{run_main_s2_G}} | {{run_main_s2_loss_E}} | {{run_main_s2_prev}} | {{run_main_s2_isgram}} | {{run_main_s2_heads}} | {{run_main_s2_copy}} | {{run_main_s2_H3}} | {{run_main_s2_kwire}} |
| 3 | {{run_main_s3_G}} | {{run_main_s3_loss_E}} | {{run_main_s3_prev}} | {{run_main_s3_isgram}} | {{run_main_s3_heads}} | {{run_main_s3_copy}} | {{run_main_s3_H3}} | {{run_main_s3_kwire}} |
| 4 | {{run_main_s4_G}} | {{run_main_s4_loss_E}} | {{run_main_s4_prev}} | {{run_main_s4_isgram}} | {{run_main_s4_heads}} | {{run_main_s4_copy}} | {{run_main_s4_H3}} | {{run_main_s4_kwire}} |

## Preregistered hypotheses

| | result | evidence |
|---|---|---|
| H1 emergence | {{H1_status}} | {{H1_summary}} |
| H2 in-context gain | {{H2_status}} | {{H2_summary}} |
| H3 causal necessity | {{H3_status}} | {{H3_summary}} |
| H4 K-composition | {{H4_status}} | {{H4_summary}} |
| H5 copying OV | {{H5_status}} | {{H5_summary}} |
| H6a two layers | {{H6a_status}} | {{H6a_summary}} |
| H6b attention | {{H6b_status}} | {{H6b_summary}} |
| H7 data control | {{H7_status}} | {{H7_summary}} |

## Experiment log

| # | experiment | status | folder |
|---|---|---|---|
| 00 | Pilot: chooses lr and positional type (val only) | done: {{pilot_pos}}, lr {{pilot_lr}} | [00-pilot](00-pilot/experiment.md) |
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

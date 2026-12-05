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
fresh synthetic data every step (no curriculum), no LayerNorm, and zero frozen biases. The learning rate {{pilot_lr}} and
{{pilot_pos}} positions come from the preregistered pilot (experiment 00).

| network | layers | heads × d_head | d_model | MLP | training data (p_rep) | G (95% CI over seeds) | L_E | L_A | best layer-0 prev-token | best last-layer IS_gram | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 2 | 2 × 8 | 32 | 64 ReLU | 0.5 | {{main_G_ci}} | {{main_loss_E}} | {{main_loss_A}} | {{main_prev}} | {{main_isgram}} | {{main_n}} |
| wider: d_model 64, d_head 32 (addendum 1) | 2 | 2 × 32 | 64 | 128 ReLU | 0.5 | {{gram_wide_G_ci}} | {{gram_wide_loss_E}} | {{gram_wide_loss_A}} | {{gram_wide_prev}} | {{gram_wide_isgram}} | {{gram_wide_n}} |
| attention-only | 2 | 2 × 8 | 32 | none | 0.5 | {{abl_attnonly_G_ci}} | {{abl_attnonly_loss_E}} | {{abl_attnonly_loss_A}} | {{abl_attnonly_prev}} | {{abl_attnonly_isgram}} | {{abl_attnonly_n}} |
| attention-only + shortformer (addendum 1) | 2 | 2 × 8 | 32 | none | 0.5 | {{gram_attnonly_sf_G_ci}} | {{gram_attnonly_sf_loss_E}} | {{gram_attnonly_sf_loss_A}} | {{gram_attnonly_sf_prev}} | {{gram_attnonly_sf_isgram}} | {{gram_attnonly_sf_n}} |
| 1-layer | 1 | 2 × 8 | 32 | 64 ReLU | 0.5 | {{base_1layer_G_ci}} | {{base_1layer_loss_E}} | {{base_1layer_loss_A}} | {{base_1layer_prev}} | {{base_1layer_isgram}} | {{base_1layer_n}} |
| MLP-only | 2 | (W_O = 0) | 32 | 64 ReLU | 0.5 | {{base_mlponly_G_ci}} | {{base_mlponly_loss_E}} | {{base_mlponly_loss_A}} | – | – | {{base_mlponly_n}} |
| no-repeat control | 2 | 2 × 8 | 32 | 64 ReLU | 0.0 | {{ctrl_norep_G_ci}} | {{ctrl_norep_loss_E}} | {{ctrl_norep_loss_A}} | {{ctrl_norep_prev}} | {{ctrl_norep_isgram}} | {{ctrl_norep_n}} |
| untrained | 2 | 2 × 8 | 32 | 64 ReLU | – | {{random_G_ci}} | {{random_loss_E}} | {{random_loss_A}} | {{random_prev}} | {{random_isgram}} | {{random_n}} |
| hand-crafted | 2 | 2 × 8 | 32 | 64 ReLU | – (dials tuned on val) | {{handcrafted_G}} | {{handcrafted_loss_E}} | {{handcrafted_loss_A}} | {{handcrafted_prev}} | {{handcrafted_isgram}} | – |

Reference predictors, loss on E. Test: bigram {{test_bigram_E}}, IH oracle {{test_ih_E}} (G = {{test_G_ih}}), Bayes
{{test_bayes_E}}, class-successor oracle G = {{x1_class_G_E}}. Validation (frozen before training; the H2 yardstick):
bigram {{val_bigram_E}}, IH oracle {{val_ih_E}} (G = {{G_ih_val}}), Bayes {{val_bayes_E}}. Same-seed runs of different
families share their data stream and initialisation seed, so comparisons between families are paired by seed.

Sensitivity runs (3 seeds each), G: lr ÷3 {{sens_lrlow_G_ci}}; lr ×3 {{sens_lrhigh_G_ci}}; d_model 16 {{sens_d16_G_ci}};
d_model 64 {{sens_d64_G_ci}}; shortformer {{sens_shortformer_G_ci}}; p_rep 0.25 {{sens_prep025_G_ci}}; p_rep 0.75 {{sens_prep075_G_ci}}.
The textbook circuit appears in {{x5_all_sensitivity_textbook_on_grammar}} of {{x5_all_sensitivity_n}} sensitivity runs
({{x5_textbook_runs}}); details in [04-sensitivity](04-sensitivity/experiment.md).

Addendum 1 (random spans, held-out spans): A1 `ind_spans` {{A1_status}} ({{a1_textbook_k}}/5 seeds with the textbook
circuit), A2 `ind_spans_attnonly_sf` {{A2_status}} ({{a2_textbook_k}}/5); details in [05-addendum1](05-addendum1/experiment.md).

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
| A1 random spans, main architecture | {{A1_status}} | {{a1_textbook_k}}/5 seeds (split-half {{a1_split_half_k}}/5) |
| A2 random spans, attention-only + shortformer | {{A2_status}} | {{a2_textbook_k}}/5 seeds (split-half {{a2_split_half_k}}/5) |

## Experiment log

| # | experiment | status | folder |
|---|---|---|---|
| 00 | Pilot: chooses lr and positional type (val only) | done: {{pilot_pos}}, lr {{pilot_lr}} | [00-pilot](00-pilot/experiment.md) |
| 01 | R0: models that need no training (hand-crafted, untrained) | done | [01-no-training](01-no-training/experiment.md) |
| 02 | Main model, 5 seeds | see table | [02-main](02-main/experiment.md) |
| 03 | Baselines (1-layer, MLP-only), controls (no repeats), ablation (attention-only) | see table | [03-baselines-controls-ablations](03-baselines-controls-ablations/experiment.md) |
| 04 | Sensitivity (lr, d_model, positions, p_rep) | done: textbook circuit in {{x5_all_sensitivity_textbook_on_grammar}}/{{x5_all_sensitivity_n}} runs | [04-sensitivity](04-sensitivity/experiment.md) |
| 05 | Addendum 1: random spans and a wider grammar model (preregistered control) | done: A1 {{A1_status}}, A2 {{A2_status}} | [05-addendum1](05-addendum1/experiment.md) |
| – | Independent audit (CPU; recomputation and checks X1–X6) | done: decisions {{au_hyp_agree}} | [review 3](../reviews/review-3.md) |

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

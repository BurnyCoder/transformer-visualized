<!-- README.md is generated from docs/README.template.md by `uv run tfviz numbers` (double-brace keys -> results/numbers.json). Edit the template, not README.md. -->
# transformer-visualized

**An animated, interactive look inside a tiny two-layer transformer, where every number on screen is real.**

**[Open the live visualization](https://burnycoder.github.io/transformer-visualized/)** · paper: [reports/paper.pdf](reports/paper.pdf) ·
summary: [reports/summary.md](reports/summary.md) · [models](https://huggingface.co/BurnyCoder/transformer-visualized-models) and [data](https://huggingface.co/datasets/BurnyCoder/transformer-visualized-data) on Hugging Face ·
protocol: [preregistration](reports/preregistration.md) (git tag `prereg-v1`) and [addendum 1](reports/preregistration-addendum-1.md) (tag `prereg-addendum-1`)

You type a short sentence, and the page shows step by step:
- how each word becomes a vector;
- how that vector travels up the *residual stream*;
- how attention heads read from it and write back into it;
- how the MLP looks words up;
- how the result becomes next-word probabilities;
- how generation repeats this one token at a time, reusing cached keys and values.

The design follows Anthropic's [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
(Elhage, Nanda et al., 2021).

![The forward-pass view: metro-map residual stream, animated stage and explanation card](docs/media/forward.png)

## In plain words

- **The model.** A language model reads text one word at a time and guesses the next word. Ours is deliberately tiny: it
  knows 26 tokens ("the big cat sat on my rug ."), each token is a list of 32 numbers, and it has two layers, so every number
  inside it fits on screen.
- **Two ways to guess.** The model can learn two kinds of skill:
  - **Grammar:** after "the", an adjective or an animal comes next.
  - **Copying from context:** if "the big cat sat" appeared earlier and the text now says "the big cat", the next word is
    probably "sat". The textbook account of how transformers do this is a two-step trick called an **induction head**
    ([Elhage et al. 2021](https://transformer-circuits.pub/2021/framework/index.html#induction-heads);
    [Olsson et al. 2022](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)).
    A head in layer 0 notes "the word before me was X". A head in layer 1 then finds an earlier X and copies the word that
    came after it.
- **Three models to compare.** The page lets you switch between:
  - a model **trained** by gradient descent;
  - a model whose weights we **set by hand**, so that every part has one labelled job;
  - an **untrained** model with random weights.

## Key findings

1. **The trained model nearly matches a perfect reader of this data.**
   - Plain words: on positions where copying an earlier sentence pays, the 2-layer model realises {{main_G}} of the
     achievable gain (mean over {{main_n}} seeds; 1 = Bayes-optimal).
   - Detail: this is above a "grammar + copy a word that followed an earlier occurrence of the current word" oracle
     ({{test_G_ih}} on test; {{G_ih_val}} on validation, the frozen yardstick). The no-repeat control gets
     G = {{ctrl_norep_G}}, so the gain is learned in-context copying, not memorised sentences.
2. **The textbook induction circuit mostly does not form on the grammar, and the preregistered induction score alone
   cannot tell an induction head from a grammar lookup there.**
   - Plain words: the classic circuit needs a layer-0 head that notes the previous word and passes it straight to a
     layer-1 head's keys. A previous-token head (score ≥ 0.4) appears in only {{main_n_prev_ge}} of {{main_n_seeds}}
     seeds, and in none of them does cutting the selected layer-0 head from the selected layer-1 head's keys halve that
     head's attention (H4(b): {{x5_main_H4b}} of {{main_n_seeds}}). The hand-crafted model has the circuit by
     construction, and the full criterion (previous-token head plus key cut) detects it there and in 4 of 5 random-span
     models (finding 3).
   - In {{main_n_isgram_ge}} of {{main_n_seeds}} seeds a layer-1 head puts ≥ 0.4 of its attention on "the word after an
     earlier copy of the current word". In this grammar that word is always also an earlier word of the class that comes
     next, so this score cannot tell an induction head from a head that looks up a grammatically fitting earlier word:
     1-layer models, which cannot build an induction head the textbook way, score {{base_1layer_isgram}}
     (main {{main_isgram}}). We therefore call it *{{x1_wording}}* ([audit check X1](reports/audit/prespec.md)).
   - Where two or more grammatical candidates compete ({{x1_frac_amb}} of copy positions), the 2-layer models keep
     G = {{x1_main_G_amb}} while 1-layer models fall to {{x1_base_1layer_G_amb}} and a pure class lookup gets
     {{x1_class_G_amb}}. So the 2-layer network as a whole uses information that tells the candidates apart (which
     earlier sentence is being copied), but its single selected head does not show this consistently. Paired over
     seeds, the 2-layer minus 1-layer difference in G is {{a4_dG_main_minus_base_1layer_on_E_amb}} on these positions and
     {{a4_dG_main_minus_base_1layer}} on all copy positions (mean [95% t-interval], 5 seeds;
     [audit 4](reports/reviews/review-4.md)).
   - Detail: preregistered H1 (previous-token head *and* induction head), H4 (direct K-composition) and H5 (copying
     OV ≥ 0.7) are {{H1_status}}, {{H4_status}} and {{H5_status}}, while H2 (gain) and H3 (a layer-1 head is causally
     necessary) are {{H2_status}} and {{H3_status}}.
3. **The same architecture does form the textbook circuit on random words (preregistered addendum 1).**
   - Trained on repeated spans of random words, our architecture forms it in {{a1_textbook_k}} of 5 seeds
     (A1 {{A1_status}}). An attention-only model with shortformer positions forms it in {{a2_textbook_k}} of 5
     (A2 {{A2_status}}): it has no previous-token head. Cutting one layer-0 head from its queries removes
     {{a2_single_head_q_cut_drop_seeds}} of its induction attention, more than the same cut on its keys
     ({{a2_single_head_k_cut_drop_seeds}}) in every seed; removing *all* of layer 0 removes more from the keys than from
     the queries in two seeds (keys {{a2_all_layer0_k_cut_drop_seeds}}, queries {{a2_all_layer0_q_cut_drop_seeds}}).
   - Same architecture, same held-out random spans: {{a4_count_spans}} seeds form the circuit when trained on random spans
     vs on the grammar (Fisher exact p = {{a4_p_spans}}; 5 seeds per arm, so the evidence is modest). This points to the
     data, which can be fitted without the textbook circuit, rather than to an inability of the architecture.
     Repeated random tokens are the standard *evaluation* probe for induction heads
     ([Olsson et al. 2022](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#head-activation-evaluators);
     [ARENA 1.2](https://learn.arena.education/chapter1_transformer_interp/02_intro_mech_interp/2-finding-induction-heads/));
     here we train on them.
4. **The textbook circuit can form on the grammar in a few other configurations (sensitivity runs).**
   - It appears in {{x5_all_sensitivity_textbook_on_grammar}} of {{x5_all_sensitivity_n}} sensitivity runs
     ({{x5_textbook_runs}}) vs 0 of 5 main runs. These counts are too small to show that the mechanism depends on the
     configuration (Fisher exact p = {{a4_p_sens}} for all sensitivity runs vs main; p = {{a4_p_lrhigh}} for lr × 3).
   - G does change with the learning rate: the preregistered pilot picked the largest learning rate in its grid;
     lr × 3 gives G = {{sens_lrhigh_G}} and lr ÷ 3 gives {{sens_lrlow_G}} (main {{main_G}}).
5. **The MLPs do much of the work (exploratory).**
   - Mean-ablating MLP0 or MLP1 raises the loss on copy positions more than ablating any single head, in every seed.
     These ablations also remove the MLPs' grammar lookup, so this is not evidence of a copying-specific role.
   - Removing layer-0 attention alone from the layer-1 keys changes their attention little in most seeds (relative drops
     {{x3_k_attn0_zero_seeds}}). Also removing MLP0's output removes more ({{x3_k_all0_zero_seeds}} per seed), but
     not "most of it in every seed". Whether keys or queries matter more depends on how the cut is done
     ([paper, Appendix C](reports/paper.pdf)). Path patching would be the confirming test.
6. **Simple baselines are stronger than preregistered.**
   - A 1-layer model reaches G = {{base_1layer_G}}: a rigid grammar lets one-layer "skip-trigram" copying recover much
     of the gain.
   - A predictor that knows only the current word and its position, estimated by counting on 500,000 fresh training
     sequences, reaches G = {{posbigram_G_test}} on test ({{posbigram_G}} on validation), the same as the MLP-only
     baseline ({{base_mlponly_G}}). This is consistent with the MLP-only model using position, which the preregistered
     bound for H6b did not allow for.
7. **Grammar-trained models do not copy arbitrary token sequences.**
   - Copy accuracy on repeated random words is {{main_ood_rand_top1}} (main) and {{run_handcrafted_ood_rand}}
     (hand-crafted). Models trained on random spans do copy held-out spans (top-1 {{a1_copy_top1}}, A1).
     These inputs have probability 0 under the grammar-training distribution (all scored positions; audit 4), so no
     Bayes-optimal answer exists there; the closed-form predictor falls back to the grammar and gets {{a4_cf_top1_rand}}.
   - On copies of shuffled sentences the models reach {{main_ood_shuffled_top1}}. Here too the shuffled first sentence
     already has probability 0 ({{a4_zero_shuf}} of scored positions). The closed form, which takes earlier sentences
     as given and keeps its copy hypotheses, copies them almost perfectly ({{x6_bayes_shuffled}}). The models copy
     only grammatical continuations reliably.
8. **Two independent audits reproduce every decision** ([review 3](reports/reviews/review-3.md),
   [review 4](reports/reviews/review-4.md)).
   - A separate float64 numpy forward pass recomputes G, head scores, cuts and copying scores from the saved weights
     for {{au_n_runs}} decision runs: the largest difference is {{au_max_point_diff}}, the same heads are selected in
     {{au_heads_equal}} runs, and the H1–H7 and A1/A2 decisions {{au_hyp_agree}}. It ran on the CPU; CPU and GPU
     evaluations differ by at most {{au_cpu_drift_max}}.
   - Audit 4 wrote the grammar, the Bayes predictor and the forward pass again from the preregistration text
     and recomputed all {{a4_n_runs}} evaluated grammar runs and {{a4_span_runs}} random-span verdicts: largest
     difference {{a4_max_point}}, same heads in {{a4_heads_equal}} runs, decisions {{a4_decisions}}. Its pre-specified
     checks also confirm that the data generator matches the Bayes reference ({{a4_y4}}) and that no decision flips
     when every threshold moves by ±0.05.

## Results at a glance (test set, preregistered)

The **gain fraction G** is the share of the possible improvement from copying that a model realises on positions where
copying pays. 0 = what the grammar alone gives; 1 = what a perfect, Bayes-optimal reader of this data achieves.

| model | G (95% CI) | loss on copy positions (nats) | loss, all positions | seeds |
|---|---|---|---|---|
| Bayes-optimal reader (reference) | 1 | {{test_bayes_E}} | {{test_bayes_A}} | – |
| grammar + 1-word copying (IH oracle, reference) | {{test_G_ih}} | {{test_ih_E}} | {{test_ih_A}} | – |
| **2-layer transformer (main)** | **{{main_G_ci}}** | {{main_loss_E}} | {{main_loss_A}} | {{main_n}} |
| 2-layer, wider: d_model 64, d_head 32, MLP 128 (addendum 1) | {{gram_wide_G_ci}} | {{gram_wide_loss_E}} | {{gram_wide_loss_A}} | {{gram_wide_n}} |
| 2-layer, d_model 64, d_head 8, MLP 128 (sensitivity) | {{sens_d64_G_ci}} | {{sens_d64_loss_E}} | {{sens_d64_loss_A}} | {{sens_d64_n}} |
| attention-only 2-layer (ablation) | {{abl_attnonly_G_ci}} | {{abl_attnonly_loss_E}} | {{abl_attnonly_loss_A}} | {{abl_attnonly_n}} |
| attention-only + shortformer positions (addendum 1) | {{gram_attnonly_sf_G_ci}} | {{gram_attnonly_sf_loss_E}} | {{gram_attnonly_sf_loss_A}} | {{gram_attnonly_sf_n}} |
| 1-layer (baseline) | {{base_1layer_G_ci}} | {{base_1layer_loss_E}} | {{base_1layer_loss_A}} | {{base_1layer_n}} |
| MLP-only, attention switched off (baseline) | {{base_mlponly_G_ci}} | {{base_mlponly_loss_E}} | {{base_mlponly_loss_A}} | {{base_mlponly_n}} |
| trained without repeated sentences (control) | {{ctrl_norep_G_ci}} | {{ctrl_norep_loss_E}} | {{ctrl_norep_loss_A}} | {{ctrl_norep_n}} |
| hand-crafted weights | {{handcrafted_G}} | {{handcrafted_loss_E}} | {{handcrafted_loss_A}} | – |
| untrained (control) | {{random_G_ci}} | {{random_loss_E}} | {{random_loss_A}} | {{random_n}} |
| grammar only (bigram oracle, reference) | 0 | {{test_bigram_E}} | {{test_bigram_A}} | – |

How to read it: CIs over seeds are 95% t-intervals; with 3 seeds they are wide and can extend past G = 1 (seed ranges:
wider {{gram_wide_G_range}}, d_model 64 {{sens_d64_G_range}}). The hand-crafted row uses a cluster bootstrap over test
sequences.
Oracle rows are computed on the test split; the validation values frozen before training (bigram {{val_bigram_E}},
IH {{val_ih_E}}, Bayes {{val_bayes_E}} on copy positions) are what H2 uses. All numbers are generated from `results/` by
`uv run tfviz numbers`.

**Preregistered hypotheses** (thresholds frozen before training). Per-seed hypotheses (H1, H3, H4, H5, H7, A1, A2) are
supported if ≥ 4/5 seeds pass and falsified if ≤ 2/5; H2, H6a and H6b compare seed means with thresholds.

| | hypothesis | result | evidence |
|---|---|---|---|
| H1 | a previous-token head and an induction head emerge | **{{H1_status}}** | {{H1_summary}} |
| H2 | in-context gain G ≥ 0.7 × G_IH | **{{H2_status}}** | {{H2_summary}} |
| H3 | mean-ablating the induction head removes ≥ 50% of the gain | **{{H3_status}}** | {{H3_summary}} |
| H4 | the induction head reads the previous-token head through its keys (K-composition) | **{{H4_status}}** | {{H4_summary}} |
| H5 | the induction head's OV circuit copies | **{{H5_status}}** | {{H5_summary}} |
| H6a | two layers are needed | **{{H6a_status}}** | {{H6a_summary}} |
| H6b | attention is needed | **{{H6b_status}}** | {{H6b_summary}} |
| H7 | no induction without repeats in training | **{{H7_status}}** | {{H7_summary}} |
| A1 | our architecture forms the textbook circuit on random spans | **{{A1_status}}** | {{a1_textbook_k}}/5 seeds (split-half check: {{a1_split_half_k}}/5) |
| A2 | attention-only + shortformer forms it on random spans | **{{A2_status}}** | {{a2_textbook_k}}/5 seeds (split-half check: {{a2_split_half_k}}/5) |

![Gain fraction G by model family](reports/paper/figures/gain_by_group.png)
![Training curves: G and the layer-1 IS_gram rise together; the previous-token score rises later and only in some seeds](reports/paper/figures/training_curves.png)
![Audit check X1: on ambiguous copy positions 2-layer models keep their gain, 1-layer models and the class-lookup oracle do not](reports/paper/figures/class_lookup_check.png)
![Addendum 1: induction attention vs distance on random spans; two attention-only shortformer seeds attend only at intermediate distances](reports/paper/figures/spans_distance_check.png)
![Sensitivity runs: G for each variant](reports/paper/figures/sensitivity.png)
![Attention patterns on a repeated sentence: trained, hand-crafted, untrained](reports/paper/figures/attention_patterns.png)

## For experts

| | |
|---|---|
| **Architecture** | 2 layers × (2 heads, `d_head = 8` + ReLU MLP, `d_mlp = 64`); `d_model = 32`; `n_ctx = 24`; vocab 26; learned positions |
| **Simplifications** | No LayerNorm and all biases frozen at zero, following the Framework paper's analytical simplifications (its own trained models used LayerNorm). So $W_{QK}=W_Q^\top W_K$, $W_{OV}=W_O W_V$, direct logit attribution and path expansion are exact. |
| **Data** | An exact word-level bigram grammar. Each later sentence is, with $p=0.5$, a copy of an earlier one; inspired by the global-bigram + in-context-trigger data of [Bietti et al. 2023](https://arxiv.org/abs/2306.00802). |
| **References** | Exact bigram oracle, closed-form Bayes-optimal predictor (checked against brute force), 1-token induction oracle (uniform over all earlier occurrences of the current token) |
| **Metric** | $G = (L_E[\text{bigram}] - L_E[\text{model}]) / (L_E[\text{bigram}] - L_E[\text{Bayes}])$ on mask E. E depends only on the visible prefix, so no predictor beats the Bayes predictor on it in expectation (Gibbs' inequality, [Cover & Thomas 2006](https://doi.org/10.1002/047174882X), Thm 2.6.3); G ≤ 1 in expectation |
| **Training** | AdamW, lr {{pilot_lr}} (preregistered pilot, {{pilot_pos}} positions), 20k steps of fresh data, seeds 0–4 |
| **Library** | [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) 3.9.0 (`HookedTransformer`; 4.0 removed it, [PR #1759](https://github.com/TransformerLensOrg/TransformerLens/pull/1759)) |
| **Analyses** | Full QK/OV circuits, OV-eigenvalue copying score, Q/K/V composition scores against a random baseline, zero/mean ablations, a K-composition wire cut, query/key input cuts, and a 36-term path expansion with frozen attention patterns and ReLU gates |
| **Audit** | Two independent audits, each with checks pre-specified before they were computed: X1–X6 ([prespec.md](reports/audit/prespec.md), `uv run tfviz audit`) and Y0–Y8 ([prespec-2.md](reports/audit/prespec-2.md), `uv run tfviz audit4`), each with an independent float64 recomputation of every decision (CPU) |

## What is new

The [state-of-the-art review](reports/state-of-the-art-review.md) assessed 21 visualizers on five axes:
1. residual stream as an additive channel;
2. per-head QK/OV;
3. real numbers;
4. autoregression with a KV cache;
5. composition between layers.

None covers all five; the best cover three ([Unfolded](https://github.com/isaacbitran/unfolded) and
[Zack Proser's essay](https://zackproser.com/blog/the-attention-head)). This project covers all five on one model, at a scale
where each full QK/OV circuit is a 26×26 matrix. It pairs a **trained** model with a **hand-crafted ground-truth** model of
identical shape, which we found in no reviewed tool. The TypeScript forward pass (logits and every hooked activation) is
unit-tested against TransformerLens fixtures to 1e-8; composition scores are tested against the Python analysis to 1e-6,
and the path expansion is checked to sum to the logits.

## Architecture

The dotted edge is the textbook K-composition route. It holds by construction in the hand-crafted model; in the trained
models it is mostly absent (H4 {{H4_status}}).

```mermaid
flowchart BT
    T["tokens: &lt;bos&gt; the big cat sat ."] --> E["W_E (word) + W_pos (position)"]
    E --> R0(("x₀ residual stream"))
    R0 --> H00["L0 head 0"] & H01["L0 head 1"]
    H00 --> A0(("+"))
    H01 --> A0
    R0 --> A0
    A0 --> M0["MLP 0"] --> A1(("+"))
    A0 --> A1
    A1 --> H10["L1 head 0"] & H11["L1 head 1"]
    H10 --> A2(("+"))
    H11 --> A2
    A1 --> A2
    A2 --> M1["MLP 1"] --> A3(("+"))
    A2 --> A3
    A3 --> U["W_U → logits → softmax → next word"]
    H00 -. "hand-crafted model: K-composition,\nwrites 'previous word' read by L1 keys" .-> H10
```

## Features of the web app

- **Forward pass:** a 22-step animation. Each step has an explanation (intuition, equation, and the Framework section it
  illustrates). The metro-map residual stream shows heads and MLPs as stations that read from the trunk and add back.
- **Generation with a KV cache:** each new token computes one row of keys and values per head and reuses the rest. The page
  checks this against full recomputation.
- **Residual stream:** the exact sum of component writes, direct logit attribution, a logit lens, live ablations, and a
  K-composition wire cut.
- **Circuits:** full QK/OV circuits, OV eigenvalues and copying scores, composition scores against a random baseline, the
  K-composition circuit, and a path-expansion explorer.
- **Evidence:** reference predictors, results with confidence intervals, training curves, preregistered hypotheses.
- **Model switch and training replay:** hand-crafted / trained / untrained, plus 16 training checkpoints.
- **Glossary** of every term ([docs/glossary.md](docs/glossary.md)), a **"What you see"** caption for each step, a legend, and an explanation of every residual dimension of the hand-crafted model.
- **Guided tour:** 16 cards. The app works in light and dark mode and from phone to desktop widths.

More in [docs/ui-guide.md](docs/ui-guide.md).

## What happens when you run it

`uv run tfviz all` runs these phases in order. Each reads from and writes to `results/`, and each is cached, so it can be
resumed:

1. **env:** records versions and hardware.
2. **data:** seeded val/test/OOD splits; their SHA-256 hashes are verified against the preregistration.
3. **oracles:** bigram, Bayes-optimal and 1-token-induction references, and the evaluation masks.
4. **handcraft:** builds the hand-set model and tunes its 10 dials on validation data only.
5. **train:** the {{runs_prereg_trained}}-run preregistered matrix and the {{runs_addendum1}} addendum-1 runs on fresh
   synthetic data, 2 runs at a time on one GPU, with live metrics in `uv run tensorboard --logdir logs/tb`.
6. **evaluate:** for every grammar-trained model on val and test:
   - losses per mask and G with bootstrap CIs;
   - head scores, circuits, ablations, wire cuts and path terms.
7. **induction-check:** the addendum-1 circuit verdicts on held-out random spans.
8. **analyze:** group tables, and preregistered hypothesis decisions applied mechanically.
9. **audit:** the independent recomputation and checks X1–X6 (CPU).
10. **explore:** exploratory analyses (attention offsets, input cuts, emergence order).
11. **figures:** every figure from the results files.
12. **numbers:** writes `results/numbers.json` and renders this README and the experiment log.
13. **export-meta** and **export-web:** the glossary and model metadata, the web bundle and the float64 test fixtures.
14. **paper:** builds `reports/paper.pdf`.

Phases that run only when named:
- `uv run tfviz pilot`: once, before training (its result, `results/pilot.json`, is committed).
- `uv run tfviz publish-hf`: uploads to Hugging Face.
- `uv run tfviz audit4`: independent audit 4 (CPU): a second from-the-text recomputation of every decision and the
  pre-specified checks Y0–Y8 ([prespec-2.md](reports/audit/prespec-2.md); results in `results/audit/audit4/`).

## Install and use

Requirements: [uv](https://docs.astral.sh/uv/), Node 22.12+ (web app; Vite 8 and Vitest 5 need it; CI uses Node 24), optionally an NVIDIA GPU. CPU also works: the model has
about 15k parameters.

```bash
git clone https://github.com/BurnyCoder/transformer-visualized && cd transformer-visualized
uv sync                      # Python 3.12 venv in .venv (CUDA torch wheels on Windows, CPU wheels on Linux)
uv run pytest                # unit tests
uv run tfviz all             # whole pipeline (resumable); `uv run tfviz pilot` first on a fresh clone
uv run tfviz paper           # reports/paper.pdf
cd web && npm ci && npm test && npm run dev   # web app at http://localhost:5173
```

Configuration lives in `.env` (copy `.env.example`): `TFVIZ_DEVICE`, `HF_TOKEN`, `HF_NAMESPACE`.

## Planned and executed runs

Preregistered run matrix: {{runs_prereg_trained}} trained runs, plus the hand-crafted model and 5 untrained controls.
Addendum 1 added {{runs_addendum1}} runs and the pilot {{runs_pilot}}, so {{runs_trained_with_pilot}} models were trained
in total. Full table: [reports/planned-runs.md](reports/planned-runs.md). Experiment log:
[reports/experiments/experiments.md](reports/experiments/experiments.md).

| group | what | seeds |
|---|---|---|
| main | 2-layer attention + MLP (the UI shows seed 0, fixed in advance) | 5 |
| baselines | 1-layer; MLP-only (attention output frozen at zero) | 5 each |
| ablation | attention-only 2-layer; per-head zero/mean ablations; K-composition wire cut; path terms | 5 |
| controls | trained without repeated sentences; untrained random init | 5 each |
| sensitivity | lr ×1/3 and ×3, d_model 16 and 64, shortformer positions, p_rep 0.25 and 0.75 | 3 each |
| addendum 1 | random spans × {main, attention-only + shortformer}; grammar × attention-only + shortformer; grammar × wider model (d_model 64, d_head 32, MLP 128) | 5, 5, 3, 3 |

## Repository layout

| path | contents |
|---|---|
| `src/tfviz/` | Python package |
| `src/tfviz/grammar.py`, `data.py`, `oracles.py`, `metrics.py` | data, reference predictors, statistics |
| `src/tfviz/model.py`, `handcrafted.py`, `train.py`, `runner.py` | models, training, orchestration |
| `src/tfviz/circuits.py`, `ablations.py`, `evaluate.py`, `analyze.py`, `explore.py`, `induction_check.py` | analyses and hypothesis decisions |
| `src/tfviz/audit.py`, `audit_forward.py`, `audit_checks.py` | independent audit 3: numpy forward pass, recomputation, checks X1–X6 |
| `src/tfviz/audit_indep.py`, `audit4_checks.py` | independent audit 4: grammar, Bayes predictor and float64 forward pass written again from the preregistration, recomputation, checks Y0–Y8 |
| `src/tfviz/figures.py`, `numbers.py`, `export_web.py`, `hf.py`, `cli.py` | outputs, publishing, CLI |
| `tests/` | pytest suite |
| `web/` | Svelte 5 web app (`web/src/lib/model/` is the TypeScript transformer) with vitest and Playwright tests |
| `results/` | raw results: data hashes, oracle values, per-run metrics and evaluations, audit outputs, `numbers.json` |
| `reports/` | literature and SoTA reviews, preregistration and addendum, planned runs, plan, progress, experiments, reviews, audit pre-specification, summary, paper |
| `docs/` | [model math](docs/model-math.md), [web app guide](docs/ui-guide.md), this README's template |

## Technologies

Python 3.12, uv, PyTorch (2.14 with CUDA 13.0 on Windows, where all models were trained; 2.15 CPU wheels on Linux CI), TransformerLens 3.9.0, NumPy, SciPy, safetensors, TensorBoard, Matplotlib,
Typst; Svelte 5, Vite 8, TypeScript 6, D3 modules (scale, shape, interpolate, scale-chromatic), KaTeX, Vitest, Playwright; GitHub Actions and Pages; Hugging Face Hub.

## To do

- [x] Literature and state-of-the-art reviews, preregistration (`prereg-v1`)
- [x] Data, oracles, models, hand-crafted model, training, analyses (tests)
- [x] Web app with verified TypeScript forward pass, KV cache, circuits, tour; GitHub Pages
- [x] Pilot and the main seed-0 run
- [x] Seeds 1–4, baselines, controls, ablations, sensitivity runs, preregistration addendum 1
- [x] Two independent audits (CPU) with pre-specified checks; reviews 1–4
- Next:
  - path patching of layer-0 attention → MLP0 → layer-1 keys in the trained models;
  - separate attention-only from shortformer positions on random spans (the addendum changes both together);
  - a grammar whose class successors do not reveal the copy target, so that an attention score can separate induction
    from class lookup;
  - a larger hand-crafted variant without code leakage (d_model 40);
  - a controlled user study of the explainer;
  - clamping experiments during training ([Singh et al. 2024](https://arxiv.org/abs/2404.07129)).

## License

MIT for code.

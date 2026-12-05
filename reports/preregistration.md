# Preregistration: how a tiny 2-layer transformer learns to copy in context

**Author:** Libor "Burny" Burian · **Date:** 2026-12-02 · **Status:** written before any confirmatory or pilot model was
trained. It is frozen at git tag `prereg-v1`, and the machine-readable copy is [`preregistration.yaml`](preregistration.yaml).
Deviations will be listed at the end of this file, each with a date and a reason. The original text will not be edited.

## 1. Domain and questions

**Domain.** The mechanistic interpretability of small transformers. The project's main output is an interactive visualization
of a 2-layer transformer, built around the residual stream, QK/OV circuits, composition, and autoregressive decoding with a KV
cache, following [Elhage et al. 2021](https://transformer-circuits.pub/2021/framework/index.html). For the visualization to
show real mechanisms rather than assumed ones, the trained model it displays must be characterised with confirmatory tests.

**Questions.**
1. Does a tiny 2-layer transformer, with attention and MLP blocks, no LayerNorm, zero biases and `d_model = 32`, trained on a
   toy grammar with repeated sentences, learn the classic induction circuit? The circuit is a layer-0 previous-token head that
   feeds a layer-1 induction head through K-composition, with a copying OV circuit.
2. How much of the achievable in-context gain does the model realise?
3. Is the circuit causally necessary? Are two layers and attention necessary? Does it disappear when the data contain no
   repeats?

The literature and the gap are covered in [literature-review.md](literature-review.md) and
[state-of-the-art-review.md](state-of-the-art-review.md).

## 2. Data (fixed; implemented in `src/tfviz/grammar.py`, `src/tfviz/data.py`)

**Grammar.** 24 words, plus "." and BOS (26 tokens). Each word class has exactly one grammatical role, so the next-token
distribution inside a fresh sentence is an exact word-level bigram chain:

| class | words | next class |
|---|---|---|
| BOS / "." | — | DET_S 1.0 |
| DET_S | the, a | ADJ 0.4 / ANIMAL 0.6 |
| ADJ | big, small, happy | ANIMAL 1.0 |
| ANIMAL | cat, dog, fox, pig, hen | VERB 1.0 |
| VERB | sat, ran, hid, slept | "." 0.4 / PREP 0.6 |
| PREP | on, under, near | DET_O 1.0 |
| DET_O | my, your | PLACE 1.0 |
| PLACE | bed, box, rug, log, mat | "." 1.0 |

The word is uniform within its class. There are 4,960 possible sentences, 4–8 tokens long (mean 6.2).

**Generative process.**
- `[BOS]` comes first.
- Every sentence after the first is, with probability `p_rep = 0.5`, an exact copy of a uniformly chosen earlier sentence.
  Otherwise it is a fresh draw from the grammar.
- Sentences are never rejected, and the sequence is truncated to `n_ctx = 24` tokens.
- Training data are sampled fresh at every step and never reused.

**Splits.**
- Splits come from `np.random.SeedSequence(20261202, spawn_key=...)`. Training streams use the keys (0, seed). The held-out
  sets use (1,) val, (2,) test, (3,) ood_rand, (4,) ood_shuffled and (5,) examples.
- So no training stream can regenerate a held-out sequence. All 4,960 sentences do occur in training by design, so to show
  that models copy from context rather than recall memorised sentences, two OOD probes are registered:
  - **ood_rand:** BOS + 11 distinct random words, repeated (the classic repeated-random-token probe).
  - **ood_shuffled:** the same process as the main data, but the words of each fresh sentence are shuffled (ungrammatical), and
    copies reproduce the shuffled sentence exactly.
- Every phase verifies the split hashes before reading a split.

| split | sequences | SHA-256 of tokens |
|---|---|---|
| val | 10,000 | `0a72ea1fc00d0f17cd59a284791e087d9d2f251a44bc983c47130dd54770355b` |
| test | 10,000 | `556266fff605c7f19679df7d2960b5438f9e0f8abd484858fb13924a653eecf7` |
| ood_rand | 2,000 | `dd483d15fcb2678b43b43fb25c2ebe84e7ae036940ba9931aa7e2590f561292e` |
| ood_shuffled | 2,000 | `5c49fd00a537d28704eb90eca5fdb00696b01164ecbadc13737b90fe1d11b8c5` |
| examples (UI only) | 64 | `0d22e74a5e8d36aebf0ccb447183720d50e10b35ca4da94a03a120c6980fa4a0` |

## 3. Reference predictors and metrics (`src/tfviz/oracles.py`, `src/tfviz/metrics.py`)

**Reference predictors.**
- **uniform:** ln 25 = 3.219 nats. BOS is never a target.
- **bigram oracle:** the grammar's P(x_{t+1} | x_t).
- **Bayes-optimal predictor:** the exact posterior over "fresh" vs "copy of earlier sentence j" given the visible prefix (closed
  form). Tests check it against brute-force enumeration and Monte Carlo.
- **1-token induction (IH) oracle:**
  - Definition: λ_c · Unif{x_{s+1} : x_s = x_t, s < t} + (1 − λ_c) · bigram, with λ fitted per class on val.
  - It approximates what one induction head plus bigram statistics can achieve.

**Masks.** These are prediction positions. Every mask depends only on the visible prefix, so no predictor can beat Bayes on
them in expectation (Gibbs' inequality):
- **E (primary):** posterior copy belief π_t ≥ 0.9 and grammar entropy H_t > 0. These are positions where copying pays.
- **F:** at least one completed sentence, π_t ≤ 0.1 and H_t > 0. Copying here would be a false positive.
- **S1:** inside the first sentence, with H_t > 0. Grammar only.
- **A:** all 23 positions.

**Primary metric.**
- **G = (L_E[bigram] − L_E[model]) / (L_E[bigram] − L_E[Bayes])** on the test split. It is the share of the achievable
  in-context gain that the model realises.
- 95% CIs come from a cluster bootstrap over sequences (B = 10,000, percentile). Across seeds, means and 95% t-intervals are
  reported.

**Frozen reference values.** These are computed from data only, on val, before any model existed (`results/oracles/val.json`):

| | L_E | L_A | L_F |
|---|---|---|---|
| bigram oracle | 1.2970 | 1.2344 | 1.4045 |
| Bayes-optimal | 0.1031 | 0.9018 | 1.4045 |
| IH oracle | 0.2576 | 0.9757 | 1.5640 |

- **G_IH = 0.8705** (95% CI [0.8685, 0.8726]). This is the yardstick for H2.
- On average there are 4.20 E-positions per sequence.

**Secondary metrics.**
- **Previous-token score:** mean attention from t to t−1 (ARENA ch. 1.2).
- **IS_gram (in-distribution induction score):** attention mass on {s+1 : x_s = x_t, s < t}, averaged over the E positions.
- **IS_rand:** the classic diagonal score on ood_rand.
- **OV copying score:** Σλ/Σ|λ| over the full OV circuit's eigenvalues, computed on the d_head × d_head product. BOS is excluded.
- **Q/K/V composition scores:** ‖AB‖_F/(‖A‖_F‖B‖_F), reported with an empirical random baseline and z-scores. They are
  descriptive only: at `d_model = 32` the baseline is about 0.175 and the scores depend on scale.
- **OOD top-1 copy accuracy.**
- **Term importance by path order.** This uses frozen attention patterns and frozen ReLU gates. It is our extension of the
  Framework's attention-only path expansion.

## 4. Models and training (`src/tfviz/model.py`, `src/tfviz/train.py`)

**Architecture.**
- TransformerLens 3.9.0 `HookedTransformer`.
- `n_layers = 2`, `d_model = 32`, `n_heads = 2`, `d_head = 8`, `d_mlp = 64`, ReLU, `n_ctx = 24`, vocabulary 26.
- Learned positional embeddings ("standard"). Shortformer is used only if the pilot rule selects it.
- No LayerNorm. All biases are zero and frozen. TL's default initialisation.

**Training.**
- AdamW (β = 0.9, 0.98), weight decay 0.01.
- 500 warmup steps, then cosine decay to 10% of the learning rate.
- Gradient clipping at 1.0, batch 256, **20,000 steps** for every run.
- Live monitoring on val[:1000]. Checkpoints are about 40 log-spaced steps.

**Pilot rule (preregistered).**
- The pilot chooses the learning rate and the positional type only, using the full val split.
- Grid: lr ∈ {3e-4, 1e-3, 3e-3}, with pilot seeds 100–102.
1. Run with standard positions first. Take lr* = argmax of the mean val G; ties go to the smaller lr.
2. If the best mean G ≥ 0.5 · G_IH, choose standard.
3. Otherwise run shortformer pilots, and choose shortformer if its best mean G ≥ 0.5 · G_IH.
4. Otherwise choose whichever (type, lr*) has the higher mean G, and flag the result as weak induction.
- Pilot results are reported in full. Pilot seeds are never used for confirmatory claims.

**Hand-crafted model (`src/tfviz/handcrafted.py`).**
- Same shapes, every weight set by hand:
  - word barcodes;
  - a positional previous-token head (L0H0);
  - an induction head with a BOS sink that reads L0H0's output through its keys (L1H0);
  - a ReLU grammar-lookup MLP (MLP0);
  - resting heads (L0H1, L1H1) and a zero MLP1.
- Ten dials (λ, σ and 8 copy strengths) are tuned by Nelder–Mead on the mean loss over val[:2000].
- It is a constructive reference, not a hypothesis test. Its default-dial and tuned numbers on val were seen during development
  (disclosed in [experiments/learnings.md](experiments/learnings.md)).

**Untrained controls.** Random-initialised models with the main architecture, seeds 0–4.

## 5. Confirmatory hypotheses (main runs: seeds 0–4; evaluated on test)

**Head selection.** The "previous-token head" and "induction head" analysed in H3–H5 are chosen on val[:2000], before test
evaluation:
- previous-token head: argmax of the prev-token score in layer 0;
- induction head: argmax of IS_gram in the last layer.

**Decision rule.** For hypotheses judged per seed: **supported** if at least 4 of 5 seeds pass, **falsified** if 2 or fewer
pass, **inconclusive** at 3. A run with non-finite loss counts as not passing, and no replacement seeds are drawn.

| id | hypothesis | pass / support | falsified if |
|---|---|---|---|
| H1 | Emergence (Olsson et al. 2022) | per seed: some L0 head has prev-token score ≥ 0.4 **and** some L1 head has IS_gram ≥ 0.4 | ≤ 2/5 seeds pass |
| H2 | In-context gain | mean G over seeds ≥ 0.7 · G_IH (= 0.609) **and** every seed's G CI lower bound > 0 | mean G < 0.3 · G_IH (= 0.261) |
| H3 | Causal necessity | per seed: mean-ablating the induction head removes ≥ 50% of the model's E-gain, i.e. (L_E,abl − L_E)/(L_E,bigram − L_E) ≥ 0.5 | ≤ 2/5 seeds pass (values < 0.2 also reported as strong falsification) |
| H4 | K-composition (Framework §"How Induction Heads Work") | per seed: (a) the largest of the four L0→L1 K-composition scores is (prev head → induction head), **and** (b) removing the prev head's output from the induction head's key input lowers its IS_gram by ≥ 50% | ≤ 2/5 seeds pass |
| H5 | Copying OV circuit | per seed: the induction head's copying score ≥ 0.7 | ≤ 2/5 seeds pass (values < 0.4 reported as strong falsification) |
| H6a | Two layers needed (Olsson; Sanford et al. 2024) | mean G(1-layer) ≤ 0.5 · mean G(2-layer), with non-overlapping seed t-intervals | mean G(1-layer) > 0.8 · mean G(2-layer) |
| H6b | Attention needed | \|mean G(MLP-only, W_O frozen at 0)\| ≤ 0.05 | \|mean G\| > 0.15 |
| H7 | Data control | per seed (trained with p_rep = 0): max L1 IS_gram ≤ 0.2 **and** G ≤ 0.1 | ≤ 2/5 seeds pass |

Outcomes between "supported" and "falsified" are reported as inconclusive. Every hypothesis is reported whatever its outcome.

## 6. Exploratory analyses (labelled as exploratory wherever reported)

- **Learning order.** Musat et al. 2025, Bietti et al. 2023 and Edelman et al. 2024 predict a top-down order. In weight-only
  progress measures (for the val-selected heads): the copy trace tr(W_E W_V W_O W_U) of the induction head reaches 50% of its
  final value before the match trace (diagonal of the K-composition circuit), which in turn comes before the positional
  previous-token alignment of the prev head.
- **Bigram before induction:** S1 loss comes within 0.05 nats of the bigram oracle before G reaches half its final value.
- **Phase change:** abrupt rises in G and IS_gram over training (Olsson et al. 2022).
- **Attention-only** G vs full-model G (a prediction of ≥ 0.8×).
- **Trained vs hand-crafted** models on every mask, and the false-positive penalty on F compared with the IH oracle's +0.16 nats.
- **OOD** copy accuracy, and shortformer vs standard time-to-induction.
- **Term importance** by path order, and single-path drops.
- **Sensitivity** of G and head scores to lr (×1/3, ×3), d_model (16, 64), positional type and p_rep (0.25, 0.75).

## 7. Run matrix

46 trained runs, plus the hand-crafted model and 5 untrained controls. Full table: [planned-runs.md](planned-runs.md).

| group | runs | seeds |
|---|---|---|
| main | 2L attention + MLP | 0–4 |
| baseline | 1-layer; MLP-only (W_O frozen at 0) | 0–4 each |
| ablation | attention-only 2L (trained); per-head zero/mean ablations; K-wire cuts; path terms (inference) | 0–4 |
| control | trained on p_rep = 0 data; untrained random init | 0–4 each |
| sensitivity | lr ×1/3, lr ×3, d_model 16, d_model 64, other positional type, p_rep 0.25, p_rep 0.75 | 0–2 each |

## 8. Analysis plan, leakage and reproducibility

**Fixed choices.** Everything is decided on val: the pilot, the hand-crafted dials and the head selection. Test is evaluated
once per model, and no decision depends on test.

**Statistics.**
- Uncertainty: bootstrap CIs within a model, t-intervals across seeds.
- Hypotheses are decided by the preregistered thresholds and seed counts above, not by p-values, so no multiplicity correction
  is applied. All hypotheses and all runs are reported, including failures.
- The UI and paper show **seed 0** (`main_s0`), fixed here to prevent cherry-picking.

**Reproducibility.**
- `uv run tfviz all` regenerates every result. Data hashes are verified on load, and each run is cached by a hash of its spec.
- Environment: Python 3.12, torch 2.14.1+cu130, TransformerLens 3.9.0, NVIDIA RTX 5070 Laptop GPU. It is recorded in
  `results/env.json`.

**Engineering checks before registration (disclosed).**
- A 20-step CPU unit test of the training loop.
- A 300-step timing check (seed 999, discarded). Its log line also printed val-subset G = 0.07 at step 300; nothing
  else was inspected, and no decision used it.
- Development evaluation of the hand-crafted model on val.
- No trained model's metrics on test were computed before this registration.

## 9. Deviations

Appended after registration; nothing above this section was changed. No deviation changes a hypothesis, threshold,
data split, metric or decision rule.

- **2026-12-02, pilot relaunch.** The first pilot launch crashed (CUDA out of memory with 4 parallel workers) before any
  run finished. It was relaunched with the same specification and 2 workers.
- **2026-12-02, bootstrap implementation.** Changed from multinomial draws to index draws with `bincount`, for speed.
  Both implement the same nonparametric cluster bootstrap, but with different random draws, so intervals are not
  identical; the largest endpoint difference on the IH oracle's validation G is in
  `results/audit/bootstrap_check.json` and [reviews/review-3.md](reviews/review-3.md). H2 uses the frozen point value, which the change does not affect.
- **2026-12-02, exploratory input cuts.** The query/key input-cut analysis was added after the main results were seen
  and is reported as exploratory.
- **2026-12-02, addendum 1.** A control experiment was registered before training
  ([preregistration-addendum-1.md](preregistration-addendum-1.md), tag `prereg-addendum-1`); its outcome is in
  [preregistration-addendum-1-outcome.md](preregistration-addendum-1-outcome.md).
- **2026-12-04, CPU evaluation.** The background evaluation chain stopped after training. Ten sensitivity runs
  (`sens_lrlow_s2`, `sens_prep025_s0–2`, `sens_prep075_s0–2`, `sens_shortformer_s0–2`) were evaluated on the CPU
  instead of the GPU. A CPU re-evaluation of `main_s0` stayed within the tolerance pre-set for it
  (`results/audit/cpu_drift.json`; the difference is reported in [reviews/review-3.md](reviews/review-3.md)).
- **2026-12-04, post-hoc audit checks.** Checks X1–X6 were pre-specified in [audit/prespec.md](audit/prespec.md) before
  they were computed. They change only the wording of claims (results in [reviews/review-3.md](reviews/review-3.md)).
- **2026-12-05, reproducibility statement.** §8 says `uv run tfviz all` regenerates every result; at registration the
  `paper` phase was not part of `all`. It now is.
- **2026-12-05, second independent audit (CPU only).** Checks Y0–Y8 and an independent recomputation were
  pre-specified in [audit/prespec-2.md](audit/prespec-2.md) before they were computed. Every stored number behind a
  decision was reproduced within the pre-set tolerances and no decision changed. Three implementation changes:
  `analyze.decide` now applies §5's rule that a run with non-finite loss counts as not passing (no run is affected:
  every run is finite); the (current word, position) reference predictor was regenerated with the committed code and is
  also reported on test; several claims were reworded (results in [reviews/review-4.md](reviews/review-4.md)).

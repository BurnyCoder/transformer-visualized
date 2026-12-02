# Progress

Newest entry first. Each entry covers status, what is done, what is in progress, what comes next, and what remains.

## 2026-12-02 09:55 — all preregistered hypotheses decided; control experiment registered

**Status.**
- All 8 preregistered hypotheses are decided:
  - supported: H2, H3, H7;
  - falsified: H1, H4, H5, H6a;
  - inconclusive: H6b.
- In plain words: the trained models copy almost optimally and rely on a layer-1 head. Induction-style attention
  exists in 4/5 seeds, but the textbook previous-token wiring mostly does not.
- Grammar shortcuts let a 1-layer model get most of the gain.
- Following the user's suggestion, a literature check on standard induction-head training setups led to
  preregistration addendum 1 (tag `prereg-addendum-1`, pushed before any of its runs): a 2×2 control
  {grammar, random spans} × {main, attention-only + shortformer}, plus a wide-head variant.
- The web app explains every dimension, control and term (Glossary tab).

**Running now (background chain).**
1. Ablation group (attention-only on the grammar).
2. The 16 addendum runs.
3. Evaluations and the induction circuit check.
4. The 21 sensitivity runs and their evaluation.

**Next.**
1. Analyse the control (A1/A2) and sensitivity runs.
2. Review 2 and review 3.
3. Final figures, paper, README, site and Hugging Face upload.

**Estimate.** About 2 h of training and evaluation remain. About 75% of the plan is done.

## 2026-12-02 09:10 — main results in; controls training

**Status.** The preregistration is frozen (`prereg-v1`). Done so far:
- the pilot;
- R0: hand-crafted model plus 5 untrained controls, evaluated;
- main seeds 0–4, trained and evaluated;
- web app v1, deployed to GitHub Pages: https://burnycoder.github.io/transformer-visualized/ ;
- models and data uploaded to the Hugging Face collection "transformer-visualized".

The no-repeat control group is training now: 2 of 5 runs done.

**Results so far** (numbers in [experiments/experiments.md](experiments/experiments.md), generated from results/):
- H2 is supported: the trained models are close to the Bayes-optimal reader.
- H3 is supported: a layer-1 head is causally needed.
- H1, H4 and H5 are falsified: the textbook previous-token → induction circuit is mostly absent in the trained models,
  while the hand-crafted model implements it exactly.
- MLPs carry much of the copying computation.
- The first control runs show G ≈ 0 without repeats in training.

**Next.**
1. Controls: finish training, then evaluate.
2. Baselines (1-layer, MLP-only): 10 runs.
3. Ablation (attention-only): 5 runs.
4. Sensitivity: 21 runs.
5. Exploratory input cuts on all seeds.
6. Reviews 2–3, final paper, README, site and HF update.

**Time estimate.** About 1 h of baseline and ablation training (2 runs at a time, ~6 min each), about 1 h of
sensitivity training, and ~1.5 min of evaluation per model. About 60% of the plan is done.

## 2026-12-02 — preregistration stage

**Status.** Infrastructure, data and model code are done and tested (74 tests). The preregistration is written and is about
to be pushed and tagged `prereg-v1`. No model has been trained for any confirmatory or pilot purpose yet.

**Done.**
- Repo, uv environment (Python 3.12, torch 2.14.1+cu130, TransformerLens 3.9.0), public GitHub repo.
- Literature review and state-of-the-art review, both fact-checked, with every link checked
  ([literature-review.md](literature-review.md), [state-of-the-art-review.md](state-of-the-art-review.md)).
- Toy grammar, sequence generator, seeded splits with SHA-256 manifest.
- Exact oracles (bigram; closed-form Bayes, verified against brute force and Monte Carlo; IH oracle) and the evaluation masks.
- Frozen data-only reference values on val: G_IH = 0.871.
- Model core: TL builder, hand-crafted model, training loop, circuits, ablations, evaluation, preregistered pilot rule,
  parallel GPU training.
- Bugs caught by tests before any result was used are logged in [experiments/learnings.md](experiments/learnings.md).

**Next.**
1. Push and tag the preregistration.
2. Hand-crafted dials (val only), then the pilot (9 runs, about 5 min on the GPU with 4 parallel workers).
3. Web app (Svelte 5): TS forward pass verified against PyTorch fixtures, KV cache, the four tabs, the guided tour.
4. Main seed 0, then seeds 1–4, baselines, controls, ablations, sensitivity runs (46 runs; about 4 min each, 4 in parallel;
   roughly 1 hour of training in total).
5. Paper, README, figures, HF upload, GitHub Pages.

**Estimated remaining.**
- About 10% of the plan is done (infrastructure + reviews + preregistration).
- The web app is the largest remaining piece. Training is about 1 hour of wall-clock time.

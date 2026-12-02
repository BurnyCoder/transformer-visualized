# Progress

Newest entry first. Each entry covers status, what is done, what is in progress, what comes next, and what remains.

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

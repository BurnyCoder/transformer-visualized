# Learnings · baselines, controls, ablation

- **The no-repeat control matches the bigram oracle on copy positions** (G ≈ 0). In-context copying is learned only when
  the data reward it. This also answers the memorisation objection: models trained on the same 4,960 sentences without
  repeats get no in-context gain.
- **The "context-free" ceiling is not zero when the model knows positions.** The MLP-only baseline cannot move
  information between positions, yet its G is slightly above 0. Counting P(next | current word, position) over 500k
  fresh sequences gives a position-aware bigram reference with almost the same G (`results/exploratory_position_bigram.json`).
  Position carries a little information because copies repeat the lengths of earlier sentences, and position
  correlates with those lengths. The preregistered H6b threshold (|G| ≤ 0.05) implicitly assumed a position-blind
  ceiling of 0, which was a calibration mistake in the preregistration. We keep the frozen decision rule and report this
  explanation next to it.
- **A 1-layer model gets most of the gain** (test G far above the H6a threshold). The one-layer lower bound for
  induction of [Sanford et al. 2024](https://arxiv.org/abs/2408.14332) is a worst-case statement about solving the task
  exactly, h·m·p = Ω(n) with an unspecified constant; our 1-layer models have h·m·p = 2·32·32 bits at n = 24, so the
  bound does not restrict them, and it says nothing about average loss. In a rigid grammar with a few completed
  sentences per context (paper, Section 2), "attend to an earlier word of the class that comes next and copy it"
  (a skip-trigram, which one layer can implement; [Elhage et al. 2021](https://transformer-circuits.pub/2021/framework/index.html#interpretation-as-skip-trigrams))
  recovers much of the copying. Where two or more such words compete, 1-layer models fall well behind 2-layer models
  (audit check X1, [review 3](../../reviews/review-3.md)).
- **An attention-only 2-layer model reaches most of the full model's gain** and meets the exploratory prediction
  "G ≥ 0.8 × full model" ([experiments.md](../experiments.md)). Its layer-1 heads do not show the textbook circuit
  either.

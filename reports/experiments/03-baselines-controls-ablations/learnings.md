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
- **A 1-layer model gets most of the gain** (validation G well above the H6a threshold in the first seeds). The
  formal one-layer lower bound for induction (Sanford et al. 2024) is asymptotic. In a rigid grammar with at most ~3
  sentences per context, "copy the earlier word of the class that comes next" (a skip-trigram, which one layer can
  implement) recovers much of the copying. See the exploratory head profiles of the 1-layer model.

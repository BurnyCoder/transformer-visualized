# Learnings · baselines, controls, ablation

- **The no-repeat control matches the bigram oracle on copy positions** (G ≈ 0). In-context copying is learned only when
  the data reward it. This also answers the memorisation objection: models trained on the same 4,960 sentences without
  repeats get no in-context gain.

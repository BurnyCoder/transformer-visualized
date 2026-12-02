# 00 · Pilot (preregistered): choose the learning rate and positional type

**Question.** Which learning rate in {3e-4, 1e-3, 3e-3} should the confirmatory runs use? Is "standard" positional
embedding enough, or is "shortformer" needed for induction to form?

**Protocol.** Fixed in [../../preregistration.md](../../preregistration.md) §4 before the pilot ran.
- Pilot seeds 100–102, 20,000 steps each.
- Criterion: G on the full validation split.
- Rule: lr* = argmax of mean G (ties go to the smaller lr). Choose standard positions if the best mean G ≥ 0.5 · G_IH;
  otherwise run shortformer pilots.
- Test data were not used.

**Setup.** Main architecture (2 layers, 2 heads × 8, MLP 64, d_model 32, no LayerNorm, zero biases); AdamW with the
preregistered schedule; 2 runs at a time on one RTX 5070 Laptop GPU.

**Result.** Raw values are in [`results/pilot.json`](../../../results/pilot.json); the choice is listed in
[../experiments.md](../experiments.md). Standard positions passed the criterion, so no shortformer pilot was needed.
G increased monotonically with lr over the grid, so the chosen lr is at the **edge** of the grid.

**Consequence.** The preregistered sensitivity runs at lr × 3 and lr ÷ 3 (experiment 04) show whether an even larger
learning rate would have helped.

# 02 · Main model, 5 seeds (confirmatory)

**Question (preregistered H1–H5).**
- Does the 2-layer model form the textbook induction circuit: a layer-0 previous-token head feeding a layer-1 induction
  head by K-composition, with a copying OV circuit?
- How much of the achievable in-context gain does it realise?

**Setup.**
- Architecture: 2 layers, 2 heads × 8, ReLU MLP 64, d_model 32, learned positions, no LayerNorm, zero frozen biases.
- Training: AdamW at the pilot-chosen lr, 20,000 steps × 256 fresh sequences, seeds 0–4.
- Evaluation on test. The "previous-token head" and "induction head" for H3–H5 are selected on val[:2000].

**Results.** Per-seed and aggregate numbers are in [../experiments.md](../experiments.md); hypothesis decisions are in
`results/hypotheses.json`. In short:
- **Near-optimal in-context prediction (H2 supported).** Mean G is far above the preregistered threshold and above the
  1-word-copying oracle, approaching the Bayes-optimal reader.
- **A layer-1 head is causally important (H3 supported).** Mean-ablating the val-selected layer-1 head removes at least
  half of the in-context gain in 4 of 5 seeds.
- **The textbook circuit is mostly absent (H1, H4, H5 falsified).**
  - Only one seed has a layer-0 head with a previous-token score ≥ 0.4.
  - In no seed is the largest K-composition pair the prev → induction pair together with a ≥ 50% wire-cut effect.
  - Removing a single layer-0 head from the induction head's keys has almost no effect.
  - The induction head's copying score reaches 0.7 in only 2 of 5 seeds.
- **MLPs are essential.** Mean-ablating MLP0 or MLP1 raises the loss on copy positions far more than ablating any single
  head. In the path expansion, paths through MLP0 and MLP1 carry most of the logits.

**Exploratory (post hoc; `results/exploratory.json`).**
- Layer-0 heads mostly attend to the current token and to sentence-initial determiners.
- Layer-1 heads put a varying share of attention on "the word after an earlier copy of the current word".
- Grammar is learned in the first ~200 steps. In-context gain reaches half its final value by step 500, before any
  previous-token head (when one forms at all).
- An extended wire-cut test (all layer-0 writes and MLP0 removed from the layer-1 query or key input) distinguishes
  Q-composition from distributed K-composition. See [learnings.md](learnings.md).

**Interpretation.** The task was solved, but not by the circuit the visualization's textbook story describes. The
hand-crafted model shows that circuit exactly; the trained model shows that gradient descent at this scale, with MLPs and
learned positions, prefers a more distributed solution. The web app presents both and labels which is which.

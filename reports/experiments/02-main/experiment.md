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
  - Removing a single layer-0 head from the induction head's keys has a small effect (relative drop of IS_gram below
    0.3 in every seed and about 0.1 or less in four; H4(b) margins in review 4, Y2).
  - The induction head's copying score reaches 0.7 in only 2 of 5 seeds.
- **MLPs are essential.** Mean-ablating MLP0 or MLP1 raises the loss on copy positions more than ablating any single
  head, in every seed. In the path expansion, truncating to paths of order ≤ 2 leaves much of the loss unexplained, so
  longer paths (for example MLP0 → layer-1 head → MLP1) carry much of the computation; truncation is not monotone in path
  order for three seeds (paper, Appendix C). Mean-ablating MLP0 also removes the grammar lookup, so this does not isolate
  a copying role.

**Exploratory (post hoc; `results/exploratory.json`).**
- Layer-0 heads mostly attend to the current token and to sentence-initial determiners.
- Layer-1 heads put a varying share of attention on "the word after an earlier copy of the current word" (IS_gram). The
  independent audit showed that this score cannot separate induction from attention to earlier words of the class that
  comes next ([review 3](../../reviews/review-3.md), check X1).
- Grammar is learned in the first ~200 steps. In-context gain reaches half its final value by step 500, before any
  previous-token head (when one forms at all).
- An extended input-cut test removes all layer-0 writes, with or without MLP0's output, from the layer-1 query or key
  input. Its results vary by seed and by ablation baseline (zero vs mean replacement), so it does not settle Q- vs
  K-composition; a total-effect key cut points to previous-word information reaching the keys through MLP0 (paper,
  Appendix C; audit check X3).

**Interpretation.** The task was solved, but mostly not by the circuit the visualization's textbook story describes. The
hand-crafted model shows that circuit exactly. Trained on this grammar at the pilot's learning rate, the same
architecture mostly finds another solution, which we have not identified; trained on repeated random spans it forms the
textbook circuit ([05-addendum1](../05-addendum1/experiment.md)), and at a higher learning rate or with shortformer
positions it sometimes forms it on the grammar ([04-sensitivity](../04-sensitivity/experiment.md)). The web app presents
the hand-crafted and trained models side by side and labels which is which.

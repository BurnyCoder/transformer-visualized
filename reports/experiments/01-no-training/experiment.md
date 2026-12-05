# 01 · R0: models that need no training (hand-crafted, untrained controls)

**Question.**
- Does the hand-crafted construction behave as designed on held-out data?
- What does an untrained network of the same shape score, as a floor for every metric?

**Setup.**
- *Hand-crafted:* weights set by `src/tfviz/handcrafted.py`. Ten dials (match strength, BOS sink strength, 8 copy
  strengths) were tuned by Nelder–Mead on the mean loss over val[:2000].
- *Untrained:* `random_s0`–`random_s4` are TransformerLens default initialisations of the main architecture.
- *Evaluation:* `src/tfviz/evaluate.py` on val and test. Heads are selected on val.

**Results.** See [../experiments.md](../experiments.md) (rows "hand-crafted" and "untrained") and
`results/runs/{handcrafted,random_s*}/eval_test.json`.
- The hand-crafted model gets most of the gain of the 1-word-copying oracle it implements.
- Its previous-token head is almost exact.
- Mean-ablating its induction head removes nearly all of its gain.
- Cutting the K-composition wire removes its induction attention.
- Its induction head's copying score is maximal.
- The untrained models are far below the bigram oracle (negative G) and show no structure.

**Why it matters.** The hand-crafted model is a ground truth for the analysis tools. Every score
(prev-token, IS_gram, copying, composition, wire cut, ablation, path terms) gives the intended answer on a model whose
mechanism is known by construction, so the tools detect that mechanism when it is present. This is a positive
control only: it does not show that a score is specific to the mechanism (IS_gram also rises for attention to
class-appropriate earlier words; review 3, F1).

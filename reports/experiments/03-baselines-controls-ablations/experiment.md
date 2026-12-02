# 03 · Baselines, controls and the architectural ablation

**Questions (preregistered).**
- H6a: are two layers needed?
- H6b: is attention needed?
- H7: does the in-context gain disappear without repeats in the training data?
- Exploratory: can an attention-only 2-layer model match the full model?

**Runs** (5 seeds each, same training recipe as the main model):

| run family | difference from main | tests |
|---|---|---|
| `base_1layer` | 1 layer | H6a |
| `base_mlponly` | W_O of every head frozen at 0: no information moves between positions | H6b |
| `ctrl_norep` | trained with p_rep = 0 (no repeated sentences) | H7 |
| `abl_attnonly` | no MLP blocks | exploratory |

**Results.** Generated tables are in [../experiments.md](../experiments.md); decisions are in `results/hypotheses.json`.

**Interpretation.** Written after all runs are evaluated; see the paper's results and discussion sections.
